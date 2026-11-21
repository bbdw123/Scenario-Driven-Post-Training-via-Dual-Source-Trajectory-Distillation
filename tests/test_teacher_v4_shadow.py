"""Regression tests for the actual-control v4 shadow rollout contract."""
from __future__ import annotations

import math
import sys
from enum import IntEnum
from types import SimpleNamespace

import numpy as np
import pytest

from src.onsite_common.teacher.v4.control_backend.shadow import (
    STATIC_OBSTACLE_ADAPTER_VERSION,
    _apply_static_obstacle_adaptation,
    _shift_static_obstacle_route,
)


@pytest.fixture(autouse=True)
def road_options(monkeypatch):
    class Command(IntEnum):
        LANEFOLLOW = 4
        CHANGELANELEFT = 5
        CHANGELANERIGHT = 6
    monkeypatch.setitem(sys.modules, "agents.navigation.local_planner",
                        SimpleNamespace(RoadOption=Command))


class _PinnedModel:
    time_step = 0.05

    @staticmethod
    def forecast_ego_vehicle(location, heading, speed, action):
        steer, throttle, brake = action
        speed_value = float(np.asarray(speed).reshape(-1)[0])
        next_speed = max(0.0, speed_value + (float(throttle) - float(brake)) * 0.05)
        heading_value = float(np.asarray(heading).reshape(-1)[0])
        next_heading = np.asarray([heading_value + float(steer) * 0.05])
        next_location = np.asarray([
            float(location[0]) + speed_value * math.cos(heading_value) * 0.05,
            float(location[1]) + speed_value * math.sin(heading_value) * 0.05,
            float(location[2]),
        ])
        return next_location, next_heading, next_speed


class _Vector:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def length(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z


class _Location:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z

    def __sub__(self, other):
        return _Vector(self.x - other.x, self.y - other.y, self.z - other.z)

    def distance(self, other):
        return (self - other).length()


class _Waypoint:
    def __init__(self, location, lane_id, lane_type="Driving"):
        self.road_id = 7
        self.lane_id = lane_id
        self.lane_type = type("LaneType", (), {"name": lane_type})()
        self.lane_width = 3.5
        self.lane_change = type("LaneChange", (), {"name": "None"})()
        self.transform = SimpleNamespace(location=location, rotation=SimpleNamespace(yaw=0.))
        self._left = None
        self._right = None

    def get_left_lane(self):
        return self._left

    def get_right_lane(self):
        return self._right

    def next(self, _distance):
        return []

    def previous(self, _distance):
        return []


class _Actor:
    def __init__(
        self, actor_id, location, *, hand_brake=False, velocity=None,
        simulate_physics=True, role_name="",
    ):
        self.id = actor_id
        self._location = location
        self._hand_brake = hand_brake
        self._velocity = velocity or _Vector()
        self._simulate_physics = simulate_physics
        self.bounding_box = type(
            "BoundingBox", (), {
                "extent": type("Extent", (), {"x": 2.0, "y": 1.0})()
            }
        )()
        self.bounding_box.location = _Location(0.0, 0.0)
        self.bounding_box.rotation = SimpleNamespace(yaw=0.0)
        self.attributes = {"role_name": role_name}

    def get_transform(self):
        return SimpleNamespace(rotation=SimpleNamespace(yaw=0.0),
                               get_forward_vector=lambda: _Vector(1.0, 0.0))

    def get_location(self):
        return self._location

    def get_velocity(self):
        return self._velocity

    def get_control(self):
        return type("Control", (), {"hand_brake": self._hand_brake})()

    def is_simulating_physics(self):
        return self._simulate_physics


def _static_obstacle_agent(obstacle, left_lane, right_lane):
    obstacle_waypoint = _Waypoint(obstacle.get_location(), lane_id=1)
    obstacle_waypoint._left = left_lane
    obstacle_waypoint._right = right_lane
    class Command(IntEnum):
        LANEFOLLOW = 4
        CHANGELANELEFT = 5
        CHANGELANERIGHT = 6

    base = np.column_stack((np.arange(-10.0, 100.01, 0.1), np.zeros((1101, 2))))
    planner = SimpleNamespace(
        route_index=100, points_per_meter=10, _onsite_route_signals=(), next_traffic_lights=[None] * len(base),
        route_waypoints=[obstacle_waypoint] * len(base),
        original_route_points=base.copy(), route_points=base.copy(),
        commands=np.array([Command.LANEFOLLOW] * len(base), dtype=object),
        get_closest_route_index=lambda _start, loc: int(np.argmin(abs(base[:, 0] - loc.x))),
        compute_rotation_angles=lambda points: np.rad2deg(np.arctan2(
            np.gradient(points[:, 1]), np.gradient(points[:, 0]))),
    )
    ego = _Actor(1, _Location(0.0, 0.0))

    def get_waypoint(_self, location, project_to_road=True):
        lane_y = 3.5 if location.y > 1.75 else 0.0
        if not project_to_road and abs(location.y - lane_y) > 1.75:
            return None
        wp = _Waypoint(_Location(location.x, lane_y, location.z), -1 if lane_y else 1)
        if lane_y == 0.0:
            wp._left, wp._right = left_lane, right_lane
        return wp

    world_map = type("Map", (), {"get_waypoint": get_waypoint})()

    agent = type(
        "Agent", (), {
            "_vehicle": ego,
            "_waypoint_planner": planner,
            "world_map": world_map,
            "config": type("Config", (), {
                "transition_smoothness_distance": 80.0,
                "default_max_distance_to_process_scenario": 50.0,
            })(),
        }
    )()
    return agent, ego


def test_static_obstacle_adaptation_shifts_to_clear_driving_lane() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, _ = _static_obstacle_agent(obstacle, left_lane, right_lane)
    assert _apply_static_obstacle_adaptation(agent, [], [agent._vehicle, obstacle])
    points = agent._waypoint_planner.route_points
    # Full lateral clearance at the obstacle, continuous sampling and return.
    assert points[np.argmin(abs(points[:, 0] - 30)), 1] == pytest.approx(3.5)
    assert np.max(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)) < 0.12
    assert points[-1, 1] == 0.0
    assert STATIC_OBSTACLE_ADAPTER_VERSION.endswith("_v5")


def test_static_obstacle_adaptation_handles_nearest_before_actor_order() -> None:
    near = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    far = _Actor(3, _Location(45.0, 0.0), hand_brake=True)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, ego = _static_obstacle_agent(near, left_lane, right_lane)
    assert _apply_static_obstacle_adaptation(agent, [], [ego, far, near])
    assert near.id in agent._onsite_static_obstacle_ids
    assert far.id not in agent._onsite_static_obstacle_ids


def test_static_obstacle_adaptation_waits_when_clear_lane_is_occupied() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, _ = _static_obstacle_agent(obstacle, left_lane, right_lane)
    oncoming = _Actor(3, _Location(30.0, 3.5))
    assert not _apply_static_obstacle_adaptation(
        agent, [], [agent._vehicle, obstacle, oncoming])


def test_static_obstacle_wait_preserves_detour_entry_space() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, ego = _static_obstacle_agent(obstacle, left_lane, right_lane)
    oncoming = _Actor(3, _Location(30.0, 3.5))
    ego._location = _Location(15.0, 0.0)
    agent._waypoint_planner.route_index = 250
    assert not _apply_static_obstacle_adaptation(agent, [], [ego, obstacle, oncoming])
    hold = agent._onsite_static_recovery_hold
    assert hold["obstacle_id"] == obstacle.id
    assert hold["forward_distance_m"] == pytest.approx(15.0)
    assert hold["recovery_reserve_m"] > hold["forward_distance_m"]
    assert _apply_static_obstacle_adaptation(agent, [], [ego, obstacle])
    assert agent._onsite_static_recovery_hold["obstacle_id"] == obstacle.id
    assert not agent._onsite_static_recovery_brake


def test_detour_covers_stopped_queue_and_tracks_actual_ego_clearance() -> None:
    anchor = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    queue = _Actor(3, _Location(20.0, 0.0))
    agent, ego = _static_obstacle_agent(
        anchor, _Waypoint(_Location(30.0, 3.5), -1), None)
    assert _apply_static_obstacle_adaptation(agent, [], [ego, anchor, queue])
    points = agent._waypoint_planner.route_points
    assert points[np.argmin(abs(points[:, 0] - 20.0)), 1] == pytest.approx(3.5)
    assert agent._onsite_static_detour_actor_ids[anchor.id] == {anchor.id, queue.id}
    ego._location = _Location(15.0, 0.0)
    agent._waypoint_planner.route_index = 250
    assert not _apply_static_obstacle_adaptation(agent, [], [ego, anchor, queue])
    assert agent._onsite_static_recovery_hold["obstacle_id"] == queue.id
    assert not agent._onsite_static_recovery_brake
    ego._location = _Location(15.0, 3.5)
    assert not _apply_static_obstacle_adaptation(agent, [], [ego, anchor, queue])
    assert agent._onsite_static_recovery_hold is None


def test_new_stopped_queue_requires_replanning_after_anchor_was_handled() -> None:
    anchor = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    queue = _Actor(3, _Location(20.0, 0.0))
    agent, ego = _static_obstacle_agent(
        anchor, _Waypoint(_Location(30.0, 3.5), -1), None)
    assert _apply_static_obstacle_adaptation(agent, [], [ego, anchor])
    assert agent._onsite_static_detour_actor_ids[anchor.id] == {anchor.id}
    assert _apply_static_obstacle_adaptation(agent, [], [ego, anchor, queue])
    assert agent._onsite_static_detour_actor_ids[anchor.id] == {anchor.id, queue.id}


def test_too_late_for_queued_detour_brakes_before_body_overlap() -> None:
    anchor = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    queue = _Actor(3, _Location(20.0, 0.0))
    agent, ego = _static_obstacle_agent(
        anchor, _Waypoint(_Location(30.0, 3.5), -1), None)
    ego._location = _Location(15.0, 0.0)
    agent._waypoint_planner.route_index = 250
    assert not _apply_static_obstacle_adaptation(agent, [], [ego, anchor, queue])
    assert agent._onsite_static_recovery_hold["obstacle_id"] == queue.id
    assert agent._onsite_static_recovery_brake


def test_moving_vehicle_does_not_become_static_queue_member() -> None:
    anchor = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    traffic = _Actor(3, _Location(20.0, 0.0), velocity=_Vector(0.3))
    agent, ego = _static_obstacle_agent(
        anchor, _Waypoint(_Location(30.0, 3.5), -1), None)
    assert _apply_static_obstacle_adaptation(agent, [], [ego, anchor, traffic])
    assert agent._onsite_static_detour_actor_ids[anchor.id] == {anchor.id}


def test_static_obstacle_adaptation_allows_distant_candidate_lane_vehicle() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, _ = _static_obstacle_agent(obstacle, left_lane, right_lane)
    distant = _Actor(3, _Location(50.0, 3.5))
    assert _apply_static_obstacle_adaptation(
        agent, [], [agent._vehicle, obstacle, distant]
    )


def test_static_obstacle_adaptation_blocks_future_oncoming_vehicle() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, _ = _static_obstacle_agent(obstacle, left_lane, right_lane)
    oncoming = _Actor(
        3, _Location(40.0, 3.5), velocity=_Vector(-5.0, 0.0, 0.0)
    )
    assert not _apply_static_obstacle_adaptation(
        agent, [], [agent._vehicle, obstacle, oncoming]
    )


def test_static_obstacle_adaptation_accepts_frozen_physics_obstacle() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), simulate_physics=False)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, _ = _static_obstacle_agent(obstacle, left_lane, right_lane)
    assert _apply_static_obstacle_adaptation(
        agent, [], [agent._vehicle, obstacle]
    )


def test_static_obstacle_adaptation_ignores_non_handbraked_traffic() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=False)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, _ = _static_obstacle_agent(obstacle, left_lane, right_lane)
    assert not _apply_static_obstacle_adaptation(
        agent, [], [agent._vehicle, obstacle])


def test_detour_keeps_clearance_across_missing_adjacent_waypoints() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    agent, ego = _static_obstacle_agent(
        obstacle, _Waypoint(_Location(30.0, 3.5), -1), None)
    planner = agent._waypoint_planner
    # Emulate a junction: lane adjacency ends immediately after the obstacle.
    planner.route_waypoints = [
        _Waypoint(_Location(float(x), 0), 1 if x < 32 else 3)
        for x in planner.original_route_points[:, 0]]
    view = planner.route_points[planner.route_index:]
    assert _shift_static_obstacle_route(agent, obstacle, 400, "left", 25.0)
    points = planner.route_points
    for x in (28, 30, 32, 34):
        assert points[np.argmin(abs(points[:, 0] - x)), 1] == pytest.approx(3.5)
    assert np.max(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)) < 0.12
    assert np.shares_memory(view, planner.route_points)
    assert view[:, 1].max() == pytest.approx(3.5)
    assert planner.rotation_angles.shape == (len(points),)


def test_detour_checks_whole_body_against_road_before_mutation() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    agent, ego = _static_obstacle_agent(
        obstacle, _Waypoint(_Location(30.0, 3.5), -1), None)
    original = agent.world_map.get_waypoint
    agent.world_map.get_waypoint = lambda location, project_to_road=True: (
        None if location.y > 4.0
        else original(location, project_to_road))
    before = agent._waypoint_planner.route_points.copy()
    assert not _apply_static_obstacle_adaptation(agent, [], [ego, obstacle])
    np.testing.assert_array_equal(agent._waypoint_planner.route_points, before)
    assert obstacle.id not in agent._onsite_static_obstacle_ids


def test_detour_rejects_lane_too_narrow_for_both_bodies() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    agent, ego = _static_obstacle_agent(
        obstacle, _Waypoint(_Location(30.0, 1.5), -1), None)
    assert not _apply_static_obstacle_adaptation(agent, [], [ego, obstacle])


def test_detour_rejects_insufficient_entry_and_route_end() -> None:
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    agent, ego = _static_obstacle_agent(
        obstacle, _Waypoint(_Location(30.0, 3.5), -1), None)
    original = agent._waypoint_planner.original_route_points
    agent._waypoint_planner.original_route_points = original[:420]
    assert not _shift_static_obstacle_route(agent, obstacle, 400, "left", 25.0)
    agent._waypoint_planner.original_route_points = original
    agent._waypoint_planner.route_index = 390
    assert not _shift_static_obstacle_route(agent, obstacle, 400, "left", 25.0)


@pytest.mark.parametrize("angle", [0.0, math.pi / 2, math.pi])
@pytest.mark.parametrize("side, offset", [("left", 3.5), ("right", -3.5)])
def test_detour_is_equivariant_to_world_heading_and_side(angle, side, offset):
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    obstacle = _Actor(2, _Location(*(rotation @ [30.0, 0.0])), hand_brake=True)
    lane = _Waypoint(_Location(*(rotation @ [30.0, offset])), -1)
    agent, ego = _static_obstacle_agent(obstacle, lane if side == "left" else None,
                                       lane if side == "right" else None)
    planner = agent._waypoint_planner
    planner.original_route_points[:, :2] = planner.original_route_points[:, :2] @ rotation.T
    planner.route_points[:] = planner.original_route_points
    for actor in (ego, obstacle):
        actor.get_transform = lambda: SimpleNamespace(
            rotation=SimpleNamespace(yaw=math.degrees(angle)))

    def waypoint(location, project_to_road=True):
        x, y = rotation.T @ [location.x, location.y]
        lane_y = offset if abs(y - offset) < abs(y) else 0.0
        point = rotation @ [x, lane_y]
        wp = _Waypoint(_Location(*point), 1)
        wp._left = lane if side == "left" else None
        wp._right = lane if side == "right" else None
        return wp

    agent.world_map.get_waypoint = waypoint
    assert _shift_static_obstacle_route(agent, obstacle, 400, side, 25.0)
    local = planner.route_points[:, :2] @ rotation
    assert local[400, 1] == pytest.approx(offset)
    assert np.max(np.linalg.norm(np.diff(local, axis=0), axis=1)) < 0.12


def test_oncoming_projection_from_connecting_road_is_not_filtered_by_road_id():
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    left_lane = _Waypoint(_Location(30.0, 3.5), lane_id=-1)
    right_lane = _Waypoint(_Location(30.0, -3.5), lane_id=2, lane_type="Parking")
    agent, _ = _static_obstacle_agent(obstacle, left_lane, right_lane)
    oncoming = _Actor(3, _Location(40.0, 3.5), velocity=_Vector(-5.0, 0.0))
    original = agent.world_map.get_waypoint

    def connected_road(location, project_to_road=True):
        wp = original(location, project_to_road=project_to_road)
        if location is oncoming.get_location():
            wp.road_id = 99
            wp.lane_id = -4
        return wp

    agent.world_map.get_waypoint = connected_road
    base = agent._waypoint_planner.route_points.copy()
    assert not _apply_static_obstacle_adaptation(
        agent, [], [agent._vehicle, obstacle, oncoming])
    np.testing.assert_array_equal(agent._waypoint_planner.route_points, base)


def _bound_signal(light, point=(30., 0.), yaw=0., lower=-1.75, upper=5.25):
    from src.onsite_common.teacher.takeover import SignalStopLine
    return SignalStopLine(light, tuple(point), (math.cos(yaw), math.sin(yaw)), lower, upper)


def _signal_detour_agent():
    obstacle = _Actor(2, _Location(30, 0), hand_brake=True)
    agent, ego = _static_obstacle_agent(
        obstacle, _Waypoint(_Location(30, 3.5), -1), None)
    ego.get_transform = lambda: SimpleNamespace(
        location=ego.get_location(), rotation=SimpleNamespace(yaw=0.0))
    agent.config.max_speed_in_junction = 8
    agent.config.ratio_target_speed_limit = .6
    planner = agent._waypoint_planner
    planner.speed_limits = np.full(len(planner.route_points), 15.0)
    light = SimpleNamespace(
        id=9, get_state=lambda: SimpleNamespace(name="Green"),
        is_frozen=lambda: False, get_green_time=lambda: 10.0,
        get_elapsed_time=lambda: 1.0)
    agent._onsite_detour_signal = (_bound_signal(light), 400)
    return agent, ego, light


def test_signal_entry_does_not_strand_an_already_borrowing_vehicle():
    from src.onsite_common.teacher.v4.control_backend.shadow import _detour_entry_signal
    agent, ego, light = _signal_detour_agent()
    light.get_state = lambda: SimpleNamespace(name="Red")
    ego._location.y = 1.0
    assert _detour_entry_signal(agent) is None
    ego._location.y = 0.0
    agent._waypoint_planner.route_index = 401
    assert _detour_entry_signal(agent) is None


def test_detour_only_binds_a_stop_line_inside_opposing_lane_maneuver(monkeypatch):
    from src.onsite_common.teacher.v4.control_backend.shadow import _detour_signal
    import src.onsite_common.teacher.takeover as takeover
    agent, _, light = _signal_detour_agent()
    planner = agent._waypoint_planner
    planner.next_traffic_lights = [light] * len(planner.route_points)
    waypoint = planner.route_waypoints[400]
    stop = _Waypoint(_Location(30, 0), 1)
    monkeypatch.setattr(takeover, "_signal_stop_waypoints", lambda light: [stop])
    borrowed = _Waypoint(_Location(30, 3.5), -1)
    borrowed.transform.rotation.yaw = 180.
    stop._left = borrowed
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_signals
    initialize_route_signals(planner, SimpleNamespace(get_traffic_lights_from_waypoint=lambda *_: [light]))
    gate, index = _detour_signal(agent, 100, 500, waypoint, borrowed, "left")
    assert gate.light is light and index == 400
    assert gate.point_xy == (30., 0.)
    assert gate.forward_xy == (1., 0.)
    assert (gate.lateral_min, gate.lateral_max) == pytest.approx((-2.1, 5.25))
    assert _detour_signal(agent, 100, 300, waypoint, borrowed, "left") is None
    assert _detour_signal(agent, 100, 500, waypoint, _Waypoint(_Location(30, 3.5), 2), "left") is None
    stop._left = None
    with pytest.raises(ValueError, match="verified opposing driving lane"):
        _detour_signal(agent, 100, 500, waypoint, borrowed, "left")


def test_safe_execution_reduces_speed_without_changing_native_pid(monkeypatch):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame
    from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
    route = np.array([[0., 0.], [100., 0.]])
    controller = UniADControllerFrame(PIDController(), 1., [0., 100.])
    agent = SimpleNamespace(ego_model=_PinnedModel(), target_speed=4.,
                            _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.))
    before = controller.record()
    inspected = []

    def obstacle(_agent, poses):
        inspected.append(poses[-1, 0])
        return "collision" if poses[-1, 0] > 5.5 else None

    monkeypatch.setattr(module, "execution_blocker", obstacle)
    trajectory, speed, blocker = module._select_safe_execution(
        agent, controller, route, 4.)
    assert len(inspected) > 1 and inspected[0] > 5.5 >= inspected[-1]
    assert 0 < speed < 4 and blocker is None
    control, _ = controller.preview(trajectory)
    assert control["throttle"] > 0 and control["brake"] == 0
    assert controller.record() == before


@pytest.mark.parametrize("signal_wait", [False, True])
def test_safe_execution_stops_when_remaining_candidates_fail(monkeypatch, signal_wait):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    calls = []
    controller = SimpleNamespace(forecast=lambda route, speed, model, **kw:
                                 calls.append(speed) or np.zeros((kw.get("steps", 60) // 2 + 1, 3)))
    light = SimpleNamespace(get_state=lambda: SimpleNamespace(name="Red"),
                            get_green_time=lambda: 10., get_elapsed_time=lambda: 0.)
    monkeypatch.setattr(module, "_detour_entry_signal", lambda agent: light if signal_wait else None)
    monkeypatch.setattr(module, "_signal_approach_blocker", lambda agent, poses: "collision")
    monkeypatch.setattr(module, "execution_blocker", lambda agent, poses: "collision")
    trajectory, speed, blocker = module._select_safe_execution(
        SimpleNamespace(ego_model=object(), target_speed=4.,
                        _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.)), controller,
        np.array([[0., 0.], [100., 0.]]), 4.)
    assert speed == 0 and not trajectory.any() and blocker == "collision"
    assert len(calls) == 8 and all(0 < candidate <= 4 for candidate in calls)


@pytest.mark.parametrize("state,frozen", [("Red", False), ("Green", True)])
def test_red_or_unknown_deadline_only_allows_verified_stopping_approach(monkeypatch, state, frozen):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    calls = []
    controller = SimpleNamespace(forecast=lambda route, speed, model, **kw:
                                 calls.append(kw) or np.zeros((61, 3)))
    light = SimpleNamespace(get_state=lambda: SimpleNamespace(name=state),
                            get_green_time=lambda: 10., get_elapsed_time=lambda: 0.,
                            is_frozen=lambda: frozen)
    monkeypatch.setattr(module, "_detour_entry_signal", lambda agent: light)
    monkeypatch.setattr(module, "_signal_approach_blocker",
                        lambda agent, poses: "signal_approach_lane_boundary")
    trajectory, speed, blocker = module._select_safe_execution(
        SimpleNamespace(ego_model=object(), target_speed=4.), controller,
        np.array([[0., 0.], [100., 0.]]), 4.)
    assert len(calls) == 8 and speed == 0 and not trajectory.any()
    assert all(call["stop_after_steps"] == 60 and call["steps"] == 120
               and "initial_command_speed" not in call for call in calls)
    assert blocker == "signal_approach_lane_boundary"


def test_safe_execution_zero_is_checked_once_without_dividing_or_searching(monkeypatch):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    calls = []
    controller = SimpleNamespace(forecast=lambda route, speed, model, **kw:
                                 calls.append(speed) or np.zeros((31, 3)))
    monkeypatch.setattr(module, "execution_blocker", lambda agent, poses: "offroad")
    trajectory, speed, blocker = module._select_safe_execution(
        SimpleNamespace(ego_model=object(), target_speed=0.,
                        _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.)), controller,
        np.array([[0., 0.], [100., 0.]]), 0.)
    assert calls == [0.] and speed == 0 and blocker == "offroad"
    assert not trajectory.any()


def _approach_geometry(monkeypatch):
    import src.onsite_common.teacher.takeover as takeover
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    agent, ego, light = _signal_detour_agent()
    stop = _Waypoint(_Location(30., 0.), 1)
    stop.transform.rotation = SimpleNamespace(yaw=0.)
    monkeypatch.setattr(takeover, "_signal_stop_waypoints", lambda light: [stop])
    monkeypatch.setattr(module, "execution_blocker", lambda agent, poses: None)
    poses = np.zeros((61, 3))
    poses[:, 0] = np.minimum(np.arange(61) * .1, 3.)
    return agent, ego, light, stop, poses


def test_signal_approach_accepts_full_body_stopped_inside_original_lane(monkeypatch):
    from src.onsite_common.teacher.v4.control_backend.shadow import _signal_approach_blocker
    agent, _, _, _, poses = _approach_geometry(monkeypatch)
    assert _signal_approach_blocker(agent, poses) is None


@pytest.mark.parametrize("change,reason", [
    ("moving", "not_stopped"), ("lane", "lane_boundary"),
    ("offset", "lane_boundary"), ("rotation", "lane_boundary"),
    ("front", "stop_line"), ("tail", "lane_boundary"),
])
def test_signal_approach_rejects_unsafe_body_or_stopping_tail(monkeypatch, change, reason):
    from src.onsite_common.teacher.v4.control_backend.shadow import _signal_approach_blocker
    agent, ego, _, _, poses = _approach_geometry(monkeypatch)
    if change == "moving":
        poses[:, 0] = np.arange(61) * .1
    elif change == "lane":
        poses[:, 1] = .6
    elif change == "offset":
        ego.bounding_box.location.y = .6
    elif change == "rotation":
        ego.bounding_box.rotation.yaw = 90.
    elif change == "front":
        poses[:, 0] = np.minimum(np.arange(61), 28.)
    elif change == "tail":
        poses[31:, 1] = .6
    assert _signal_approach_blocker(agent, poses) == "signal_approach_" + reason


@pytest.mark.parametrize("angle,translation", [(0., (40., -20.)), (1.2, (-100., 70.)), (-2., (7., 9.))])
def test_signal_approach_world_rotation_and_translation_preserve_body_bounds(monkeypatch, angle, translation):
    from src.onsite_common.teacher.v4.control_backend.shadow import _signal_approach_blocker
    agent, ego, _, stop, poses = _approach_geometry(monkeypatch)
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    translation = np.array(translation)
    planner = agent._waypoint_planner
    planner.original_route_points[:, :2] = planner.original_route_points[:, :2] @ rotation.T + translation
    ego._location = _Location(*translation)
    ego.get_transform = lambda: SimpleNamespace(
        location=ego.get_location(), rotation=SimpleNamespace(yaw=math.degrees(angle)))
    point = rotation @ [30., 0.] + translation
    stop.transform.location = _Location(*point)
    stop.transform.rotation.yaw = math.degrees(angle)
    light, stop_index = agent._onsite_detour_signal[0].light, agent._onsite_detour_signal[1]
    agent._onsite_detour_signal = (_bound_signal(light, point, angle), stop_index)
    assert _signal_approach_blocker(agent, poses) is None
    poses[31:, 1] = .6
    assert _signal_approach_blocker(agent, poses) == "signal_approach_lane_boundary"


def test_signal_approach_samples_edges_inside_curved_corridor(monkeypatch):
    from src.onsite_common.teacher.v4.control_backend.shadow import _signal_approach_blocker
    agent, _, light, stop, poses = _approach_geometry(monkeypatch)
    # Center and all four body corners lie on this winding centerline, but
    # the middle of each long body edge cuts through the bend.
    xy = np.array([[-3., -1.], [-2., -1.], [-2., 1.], [0., 0.],
                   [2., 1.], [2., -1.], [4., -1.], [30., 0.]])
    planner = agent._waypoint_planner
    planner.original_route_points = np.column_stack((xy, np.zeros(len(xy))))
    planner.route_index, planner.points_per_meter = 1, 1
    planner.route_waypoints = [_Waypoint(_Location(*point), 1) for point in xy]
    for wp in planner.route_waypoints:
        wp.lane_width = .5
    agent._onsite_detour_signal = (_bound_signal(light), len(xy) - 1)
    poses[:] = 0
    assert _signal_approach_blocker(agent, poses) == "signal_approach_lane_boundary"


@pytest.mark.parametrize("angle,offset,box_yaw", [(0., 0., 0.), (1.2, .4, 30.), (-2., -.4, -25.)])
def test_signal_clearance_requires_entire_body_under_rigid_motion(monkeypatch, angle, offset, box_yaw):
    from src.onsite_common.teacher.v4.control_backend.shadow import _signal_clearance_blocker
    agent, ego, _, stop, _ = _approach_geometry(monkeypatch)
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    translation = np.array([43., -27.])
    planner = agent._waypoint_planner
    planner.original_route_points[:, :2] = planner.original_route_points[:, :2] @ rotation.T + translation
    ego._location = _Location(*translation)
    ego.get_transform = lambda: SimpleNamespace(
        location=ego.get_location(), rotation=SimpleNamespace(yaw=math.degrees(angle)))
    ego.bounding_box.location.x = offset
    ego.bounding_box.rotation.yaw = box_yaw
    stop.transform.location = _Location(*(rotation @ [30., 0.] + translation))
    stop.transform.rotation.yaw = math.degrees(angle)
    gate, stop_index = agent._onsite_detour_signal
    agent._onsite_detour_signal = (_bound_signal(gate.light, (rotation @ [30., 0.] + translation), angle), stop_index)
    poses = np.zeros((91, 3))
    poses[:, 0] = np.linspace(0., 31., 91)
    assert _signal_clearance_blocker(agent, poses) == "signal_not_cleared"
    # Physical corners can clear while the official actor-origin rear probe
    # still reaches the line; clearance must include both geometries.
    poses[:, 0] = np.linspace(0., 33.2, 91)
    assert _signal_clearance_blocker(agent, poses) == "signal_not_cleared"
    poses[:, 0] = np.linspace(0., 34., 91)
    assert _signal_clearance_blocker(agent, poses) is None


def test_signal_clearance_checks_late_physical_risk_before_accepting(monkeypatch):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    agent, _, _, _, _ = _approach_geometry(monkeypatch)
    poses = np.zeros((91, 3))
    poses[:, 0] = np.linspace(0., 34., 91)
    inspected = []
    monkeypatch.setattr(module, "execution_blocker",
                        lambda agent, poses: inspected.append(len(poses)) or "collision at 8s")
    assert module._signal_clearance_blocker(agent, poses) == "collision at 8s"
    assert inspected == [91]


def test_green_clearance_uses_ramp_but_emits_exact_current_comfort_command(monkeypatch):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    calls = []
    light = SimpleNamespace(get_state=lambda: SimpleNamespace(name="Green"),
                            get_green_time=lambda: 10., get_elapsed_time=lambda: .75,
                            is_frozen=lambda: False)
    controller = SimpleNamespace(
        forecast=lambda route, speed, model, **kw:
        calls.append((speed, kw)) or np.zeros((kw["steps"] // 2 + 1, 3)),
        route_command=lambda plan: plan)
    monkeypatch.setattr(module, "_detour_entry_signal", lambda agent: light)
    monkeypatch.setattr(module, "_signal_clearance_blocker", lambda agent, poses: None)
    agent = SimpleNamespace(ego_model=object(), target_speed=5.,
                            _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.),
                            _onsite_detour_signal=(_bound_signal(light), 1),
                            _waypoint_planner=SimpleNamespace(route_index=0, speed_limits=np.array([10., 10.])),
                            config=SimpleNamespace(max_speed_in_junction=8., ratio_target_speed_limit=.6))
    plan, speed, blocker = module._select_safe_execution(
        agent, controller, np.array([[0., 0.], [100., 0.]]), .513)
    assert blocker is None and speed == pytest.approx(.513)
    np.testing.assert_allclose(plan[:, 0], np.arange(1, 7) * .5 * .513)
    assert calls == [(5., dict(steps=184, replan_every=2,
                               initial_command_speed=.513, acceleration=2.5, deceleration=5.))]


def test_nominal_deceleration_preserves_comfort_command_and_future_limit(monkeypatch):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    calls = []
    light = SimpleNamespace(get_state=lambda: SimpleNamespace(name="Green"),
                            get_green_time=lambda: 10., get_elapsed_time=lambda: 0.,
                            is_frozen=lambda: False)
    agent = SimpleNamespace(ego_model=object(), target_speed=5.,
                            _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.),
                            _onsite_detour_signal=(_bound_signal(light), 2),
                            _waypoint_planner=SimpleNamespace(route_index=0, speed_limits=np.array([10., 10., 4.])),
                            config=SimpleNamespace(max_speed_in_junction=8., ratio_target_speed_limit=.5))
    controller = SimpleNamespace(
        forecast=lambda route, cap, model, **kw: calls.append((cap, kw)) or np.zeros((199, 3)),
        route_command=lambda plan: plan)
    monkeypatch.setattr(module, "_detour_entry_signal", lambda agent: light)
    monkeypatch.setattr(module, "_signal_clearance_blocker", lambda agent, poses: None)
    plan, selected, blocker = module._select_safe_execution(
        agent, controller, np.array([[0., 0.], [100., 0.]]), 4.75)
    assert blocker is None and selected == 4.75
    assert calls[0][0] == 2.
    assert calls[0][1]["initial_command_speed"] == 4.75
    assert calls[0][1]["deceleration"] == 5.
    np.testing.assert_allclose(plan[:, 0], np.arange(1, 7) * .5 * 4.75)


def test_adapter_keeps_signal_binding_after_borrowing_entry_check_is_finished():
    from src.onsite_common.teacher.v4.control_backend.shadow import TeacherV4ShadowAdapter, _detour_entry_signal
    agent, ego, light = _signal_detour_agent()
    adapter = object.__new__(TeacherV4ShadowAdapter)
    adapter._agent = agent
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_signals
    stop = _Waypoint(_Location(30., 0.), 1)
    stop.is_junction = True
    light.get_stop_waypoints = lambda: [stop]
    planner = agent._waypoint_planner
    planner.ego_vehicles_route_point_search_distance = 40
    initialize_route_signals(planner, SimpleNamespace(get_traffic_lights_from_waypoint=lambda *_: [light]))
    gate = adapter.signal_stop_line()
    ego._location.y = 1.
    assert _detour_entry_signal(agent) is None
    assert adapter.signal_stop_line() is gate and gate.light is light
    agent._waypoint_planner.route_index = 401
    assert _detour_entry_signal(agent) is None
    assert adapter.signal_stop_line() is gate


@pytest.mark.parametrize("angle", [0., 1.1, -2.4])
def test_detour_binding_uses_native_lane_widths_in_original_direction(monkeypatch, angle):
    from src.onsite_common.teacher.v4.control_backend.shadow import _detour_signal
    import src.onsite_common.teacher.takeover as takeover
    agent, _, light = _signal_detour_agent()
    c, sn = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -sn], [sn, c]])
    offset = np.array([17., -32.])
    planner = agent._waypoint_planner
    planner.original_route_points[:, :2] = planner.original_route_points[:, :2] @ rotation.T + offset
    planner.next_traffic_lights = [light] * len(planner.route_points)
    stop = _Waypoint(_Location(*(rotation @ [30., 0.] + offset)), 1)
    borrowed = _Waypoint(_Location(*(rotation @ [30., 3.5] + offset)), -1)
    stop.transform.rotation.yaw = math.degrees(angle)
    borrowed.transform.rotation.yaw = math.degrees(angle) + 180.
    stop._left = borrowed
    borrowed.lane_width = 3.
    monkeypatch.setattr(takeover, "_signal_stop_waypoints", lambda light: [stop])
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_signals
    initialize_route_signals(planner, SimpleNamespace(get_traffic_lights_from_waypoint=lambda *_: [light]))
    gate, index = _detour_signal(agent, 100, 500, stop, borrowed, "left")
    np.testing.assert_allclose(gate.point_xy, rotation @ [30., 0.] + offset)
    np.testing.assert_allclose(gate.forward_xy, rotation @ [1., 0.])
    assert (gate.lateral_min, gate.lateral_max) == pytest.approx((-2.1, 5.))
    assert index == 400


def test_later_unsignalled_detour_cannot_discard_earlier_signal_binding():
    obstacle = _Actor(2, _Location(30., 0.), hand_brake=True)
    agent, _ = _static_obstacle_agent(
        obstacle, _Waypoint(_Location(30., 3.5), -1), None)
    light = SimpleNamespace(id=9, get_state=lambda: SimpleNamespace(name="Red"))
    binding = (_bound_signal(light, point=(20., 0.)), 300)
    agent._onsite_detour_signal = binding
    assert _shift_static_obstacle_route(agent, obstacle, 400, "left", 30.)
    assert agent._onsite_detour_signal is binding
