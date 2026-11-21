"""Tests for the observation-only v3 to v4 live context bridge."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from src.onsite_common.teacher.v4 import TeacherV4Generator, TeacherV4Scorer
from src.onsite_common.teacher.v4.live_context import (
    COORDINATE_FRAME,
    build_teacher_v4_live_context,
)


class _Vector:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def length(self):
        return math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)

    def distance(self, other):
        return math.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2
                         + (self.z - other.z) ** 2)


class _Rotation:
    def __init__(self, yaw=0.0, roll=0.0, pitch=0.0):
        self.yaw, self.roll, self.pitch = float(yaw), float(roll), float(pitch)


class _Transform:
    def __init__(self, location, yaw=0.0):
        self.location = location
        self.rotation = _Rotation(yaw=yaw)


class _BoundingBox:
    def __init__(self, location, x=2.0, y=0.8, z=0.7):
        self.location = location
        self.extent = _Vector(x, y, z)
        self.rotation = _Rotation()


class _Actor:
    def __init__(self, actor_id, type_id, x, y=0.0, speed=0.0, yaw=0.0,
                 extent=(2.0, 0.8, 0.7)):
        self.id = actor_id
        self.type_id = type_id
        self._location = _Vector(x, y, 0.0)
        self._velocity = _Vector(speed, 0.0, 0.0)
        self._transform = _Transform(self._location, yaw)
        self._extent = extent

    @property
    def bounding_box(self):
        return _BoundingBox(self._location, *self._extent)

    def get_location(self):
        return self._location

    def get_velocity(self):
        return self._velocity

    def get_transform(self):
        return self._transform


class _ActorList(list):
    def filter(self, pattern):
        needle = pattern.strip("*")
        return _ActorList(actor for actor in self if needle in actor.type_id)


class _Waypoint:
    def __init__(self, lane_width):
        self.lane_width = lane_width
        self.is_junction = False


class _LightState:
    name = "Green"


class _Light:
    state = _LightState()

    def __init__(self, elapsed=1.0, green_time=8.0):
        self.elapsed = elapsed
        self.green_time = green_time

    def get_elapsed_time(self):
        return self.elapsed

    def get_green_time(self):
        return self.green_time

    def get_yellow_time(self):
        return 2.0

    def get_red_time(self):
        return 8.0

    def is_frozen(self):
        return False


class _Planner:
    def __init__(self, light):
        self.route_index = 0
        self.route_points = np.column_stack((np.arange(0.0, 81.0),
                                             np.zeros(81), np.zeros(81)))
        self.route_waypoints = [_Waypoint(3.8 if i < 20 else 4.0) for i in range(81)]
        self.next_traffic_lights = [light] + [None] * 80
        self.distances_to_next_traffic_lights = np.asarray([20.0] + [np.inf] * 80)
        self.speed_limits = np.full(81, 6.0)
        self.run_step_calls = 0

    def run_step(self, _position):
        self.run_step_calls += 1
        raise AssertionError("live context must not advance the PDM route planner")


class _Snapshot:
    frame = 1250


class _World:
    def __init__(self, actors):
        self.actors = _ActorList(actors)

    def get_actors(self):
        return self.actors

    def get_snapshot(self):
        return _Snapshot()


class _Config:
    tf_first_checkpoint_distance = 0
    points_per_meter = 1
    bicycle_frame_rate = 20
    detection_radius = 50.0
    ratio_target_speed_limit = 1.0
    max_lookahead_to_check_for_junction = 30
    max_speed_in_junction = 8.0


class _Agent:
    def __init__(self, light=None):
        self.initialized = True
        self.visualize = 0
        self.config = _Config()
        self._vehicle = _Actor(1, "vehicle.ego", 0.0, speed=5.0)
        self.other_vehicle = _Actor(2, "vehicle.other", 10.0, speed=1.0)
        self.walker = _Actor(3, "walker.pedestrian", 6.0, y=1.0, speed=0.5,
                             extent=(0.3, 0.3, 0.9))
        self.sensor = _Actor(4, "sensor.camera.rgb", 0.0,
                             extent=(float("nan"), float("nan"), float("nan")))
        self._world = _World([
            self._vehicle, self.other_vehicle, self.walker, self.sensor])
        self._waypoint_planner = _Planner(_Light() if light is None else light)
        self.remaining_route = self._waypoint_planner.route_points.copy()
        self.target_speed = 6.0
        self.vehicle_forecast_calls = 0
        self.walker_forecast_calls = 0

    def is_near_lane_change(self, _speed, _route):
        return False

    def predict_other_actors_bounding_boxes(self, plant, vehicles, ego_location,
                                            num_future_frames, near_lane_change):
        assert plant is False and near_lane_change is False
        self.vehicle_forecast_calls += 1
        result = {}
        for actor in vehicles:
            if actor.id == self._vehicle.id or actor.get_location().distance(ego_location) >= 50.0:
                continue
            result[actor.id] = [
                _BoundingBox(_Vector(actor.get_location().x + 0.05 * (index + 1),
                                     actor.get_location().y, 0.0))
                for index in range(num_future_frames)
            ]
        return result

    def forecast_walkers(self, actors, ego_location, num_future_frames):
        self.walker_forecast_calls += 1
        walkers = [actor for actor in actors.filter("*walker*")
                   if actor.get_location().distance(ego_location) < 50.0]
        boxes = [[
            _BoundingBox(_Vector(actor.get_location().x + 0.025 * (index + 1),
                                 actor.get_location().y, 0.0), x=0.5, y=0.5, z=0.9)
            for index in range(num_future_frames)
        ] for actor in walkers]
        return boxes, [actor.id for actor in walkers]


def test_builds_dense_same_frame_context_without_advancing_route_or_actors():
    agent = _Agent()
    route_before = agent._waypoint_planner.route_points.copy()
    actor_before = copy.deepcopy([
        (actor.get_location().x, actor.get_location().y)
        for actor in (agent.other_vehicle, agent.walker)
    ])

    result = build_teacher_v4_live_context(
        agent, world_frame=1250, timestamp=12.5, candidate_seed=73)

    assert result.privileged_state == {
        "timestamp": 12.5,
        "world_frame": 1250,
        "coordinate_frame": COORDINATE_FRAME,
        "ego_speed_mps": 5.0,
        "ego_half_length_m": 2.0,
        "ego_half_width_m": 0.8,
        "pdm_selected_target_speed_mps": 6.0,
    }
    assert result.generation_context["candidate_seed"] == 73
    assert result.route_context["centerline_xy"][0] == [0.0, 0.0]
    assert result.route_context["target_speed_mps"] == 6.0
    assert result.scoring_context["route"]["legal_half_width_m"] == 1.9
    assert result.scoring_context["route"]["expected_progress_m"] == 18.0
    assert result.scoring_context["traffic"] == {
        "relative_timestamps_s": [round(index * 0.1, 10) for index in range(31)],
        "signal_states": ["green"] * 31,
        "stop_line_progress_m": 20.0,
    }
    assert [actor["actor_id"] for actor in result.scoring_context["actors"]] == [2, 3]
    assert all(len(actor["positions_xy"]) == len(actor["relative_timestamps_s"]) == 31
               for actor in result.scoring_context["actors"])
    assert all(actor["relative_timestamps_s"][0] == 0.0
               and actor["relative_timestamps_s"][-1] == 3.0
               for actor in result.scoring_context["actors"])
    for actor in result.scoring_context["actors"]:
        assert len(actor["heading_rad"]) == 31
        assert len(actor["half_length_m"]) == 31
        assert len(actor["half_width_m"]) == 31
        assert all(value > 0 for value in actor["half_length_m"])
        assert all(value > 0 for value in actor["half_width_m"])
    walker = next(actor for actor in result.scoring_context["actors"]
                  if actor["semantic_class"] == "walker")
    assert walker["half_length_m"][0] == 0.3
    assert walker["half_length_m"][1] == 0.5
    assert result.scoring_context["ego_half_length_m"] == 2.0
    assert "ego_collision_radius_m" not in result.scoring_context
    assert agent.vehicle_forecast_calls == agent.walker_forecast_calls == 1
    proposals = TeacherV4Generator().propose(
        result.privileged_state, result.route_context, result.generation_context)
    scores = TeacherV4Scorer().score(
        proposals, result.privileged_state, result.scoring_context)
    assert len(scores.scores) == 9
    assert any(score.valid and score.total_score is not None for score in scores.scores)

    assert agent._waypoint_planner.run_step_calls == 0
    assert np.array_equal(agent._waypoint_planner.route_points, route_before)
    assert [(actor.get_location().x, actor.get_location().y)
            for actor in (agent.other_vehicle, agent.walker)] == actor_before


def test_builds_explicit_signal_timeline_across_phase_transition():
    agent = _Agent(light=_Light(elapsed=6.0, green_time=8.0))
    result = build_teacher_v4_live_context(
        agent, world_frame=1250, timestamp=12.5, candidate_seed=73)
    states = result.scoring_context["traffic"]["signal_states"]
    assert states[0] == "green"
    assert states[20] == "yellow"
    assert states[-1] == "yellow"
    assert agent._waypoint_planner.run_step_calls == 0
    assert agent.vehicle_forecast_calls == agent.walker_forecast_calls == 1


def test_rejects_incomplete_pdm_actor_forecast_without_fallback():
    agent = _Agent()
    agent.predict_other_actors_bounding_boxes = lambda *args: {}
    with pytest.raises(ValueError, match="every nearby vehicle"):
        build_teacher_v4_live_context(
            agent, world_frame=1250, timestamp=12.5, candidate_seed=73)


def test_rejects_frame_mismatch_and_nonregistered_candidate_seed():
    agent = _Agent()
    with pytest.raises(ValueError, match="world snapshot"):
        build_teacher_v4_live_context(
            agent, world_frame=1251, timestamp=12.5, candidate_seed=73)
    with pytest.raises(ValueError, match="candidate_seed"):
        build_teacher_v4_live_context(
            agent, world_frame=1250, timestamp=12.5, candidate_seed=-1)


def test_live_context_snapshot_keeps_dense_actor_and_signal_forecast():
    from src.onsite_common.teacher.context_snapshot import (
        canonical_score_context, score_context_sha256, verify_score_context)

    result = build_teacher_v4_live_context(
        _Agent(), world_frame=1250, timestamp=12.5, candidate_seed=73)
    snapshot = canonical_score_context(
        result.privileged_state, result.scoring_context,
        world_frame=1250, timestamp=12.5)
    digest = score_context_sha256(snapshot)
    assert len(snapshot["scenario_context"]["actors"]) == 2
    assert all(len(actor["positions_xy"]) == 31
               for actor in snapshot["scenario_context"]["actors"])
    assert len(snapshot["scenario_context"]["traffic"]["signal_states"]) == 31
    assert verify_score_context(snapshot, digest, world_frame=1250, timestamp=12.5)
    broken = copy.deepcopy(snapshot)
    broken["scenario_context"]["actors"][0]["positions_xy"][5][0] += 1.0
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_score_context(broken, digest)
    broken = copy.deepcopy(snapshot)
    broken["scenario_context"]["actors"][0]["relative_timestamps_s"][5] = 2.0
    with pytest.raises(ValueError, match="timeline|timelines"):
        verify_score_context(broken, digest)
