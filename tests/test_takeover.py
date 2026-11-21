from types import SimpleNamespace

import numpy as np
import pytest

from src.onsite_common.teacher.takeover import TakeoverStateMachine


class _Transform:
    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.location = SimpleNamespace(x=x, y=y)
        self.rotation = SimpleNamespace(yaw=yaw)

    def inverse_transform(self, location):
        return SimpleNamespace(y=float(location.y - self.location.y))


class _Waypoint:
    road_id = 42
    lane_id = 1
    lane_width = 4.0
    transform = _Transform()


class _Map:
    def get_waypoint(self, location, project_to_road=False):
        return _Waypoint()


class _World:
    def get_map(self):
        return _Map()


class _Actor:
    def __init__(self, *, x=0.0, y=0.0, speed=5.0, yaw=0.0, light=None):
        self._transform = _Transform(x=x, y=y, yaw=yaw)
        self._velocity = SimpleNamespace(x=speed, y=0.0)
        self.bounding_box = SimpleNamespace(extent=SimpleNamespace(x=1.0, y=0.9))
        self._world = _World()
        self._light = light

    def get_physics_control(self):
        wheels = [SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=0.0),
                                  max_steer_angle=70.0 if x > 0 else 0.0)
                  for x in (140.0, -140.0) for y in (-80.0, 80.0)]
        return SimpleNamespace(wheels=wheels)

    def get_transform(self):
        return self._transform

    def get_velocity(self):
        return self._velocity

    def get_world(self):
        return self._world

    def get_location(self):
        return self._transform.location

    def get_traffic_light(self):
        return self._light


def _plan():
    return [[0.0, float(value)] for value in (1, 2, 3, 4, 5, 6)]


def _teacher_control():
    return {"steer": 0.0, "throttle": 0.5, "brake": 0.0}


def test_collision_trigger_starts_teacher_takeover_for_two_seconds():
    actor = _Actor(speed=5.0)
    state = {"actors": [
        {"actor_id": 1, "is_ego": True, "semantic_class": "vehicle",
         "location": {"x": 0.0, "y": 0.0}, "velocity": {"x": 5.0, "y": 0.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 1.0}}},
        {"actor_id": 2, "is_ego": False, "semantic_class": "vehicle",
         "location": {"x": 4.0, "y": 0.0}, "velocity": {"x": 0.0, "y": 0.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 1.0}}},
    ]}
    machine = TakeoverStateMachine()
    decision = machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state=state)
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "predicted_collision"
    assert decision.active_until == 2.0
    assert machine.step(timestamp=1.9, ego_actor=actor, student_plan=_plan(),
                        teacher_control=_teacher_control(), actor_state=state).control_authority == "teacher"
    assert machine.step(timestamp=2.1, ego_actor=actor, student_plan=_plan(),
                        teacher_control=_teacher_control(), actor_state={"actors": []}).control_authority == "student"


def test_persistent_collision_returns_student_after_fixed_window():
    actor = _Actor(speed=5.0)
    state = {"actors": [
        {"actor_id": 1, "is_ego": True, "semantic_class": "vehicle",
         "location": {"x": 0.0, "y": 0.0}, "velocity": {"x": 5.0, "y": 0.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 1.0}}},
        {"actor_id": 2, "is_ego": False, "semantic_class": "vehicle",
         "location": {"x": 4.0, "y": 0.0}, "velocity": {"x": 0.0, "y": 0.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 1.0}}},
    ]}
    machine = TakeoverStateMachine()
    first = machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                         teacher_control=_teacher_control(), actor_state=state)
    released = machine.step(timestamp=2.0, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state=state)
    assert released.control_authority == "student"
    assert released.event_id is None
    assert released.active_until is None
    retriggered = machine.step(timestamp=2.1, ego_actor=actor, student_plan=_plan(),
                               teacher_control=_teacher_control(), actor_state=state)
    assert retriggered.control_authority == "teacher"
    assert retriggered.event_id == first.event_id + 1


def test_static_recovery_hold_intervenes_before_student_uses_detour_space():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    hold = {"obstacle_id": 7, "forward_distance_m": 14.0,
            "recovery_reserve_m": 17.0}
    stopped_teacher = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}
    first = machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                         teacher_control=stopped_teacher, actor_state={"actors": []},
                         static_recovery_hold=hold)
    assert first.trigger.trigger_type == "static_obstacle_recovery"
    assert first.control_authority == "teacher"
    assert machine.step(timestamp=2.0, ego_actor=actor, student_plan=_plan(),
                        teacher_control=stopped_teacher, actor_state={"actors": []},
                        static_recovery_hold=hold).control_authority == "student"
    again = machine.step(timestamp=2.05, ego_actor=actor, student_plan=_plan(),
                         teacher_control=stopped_teacher, actor_state={"actors": []},
                         static_recovery_hold=hold)
    assert again.trigger.trigger_type == "static_obstacle_recovery"
    assert again.event_id == first.event_id + 1


def test_static_recovery_hold_leaves_already_stopped_student_in_control():
    actor = _Actor(speed=0.0)
    decision = TakeoverStateMachine().step(
        timestamp=0.0, ego_actor=actor,
        student_plan=[[0.0, 0.0]] * 6,
        teacher_control={"steer": 0.0, "throttle": 0.0, "brake": 1.0},
        actor_state={"actors": []},
        static_recovery_hold={"obstacle_id": 7, "forward_distance_m": 14.0,
                              "recovery_reserve_m": 17.0})
    assert decision.control_authority == "student"


def test_static_recovery_reenters_when_student_stopped_and_teacher_can_move():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    hold = {"obstacle_id": 7, "forward_distance_m": 10.0,
            "recovery_reserve_m": 17.0}
    stopped_plan = [[0.0, 0.0]] * 6
    moving_teacher = {"steer": 0.0, "throttle": 0.75, "brake": 0.0}
    first = machine.step(
        timestamp=0.0, ego_actor=actor, student_plan=stopped_plan,
        teacher_control=moving_teacher, actor_state={"actors": []},
        static_recovery_hold=hold)
    assert first.control_authority == "teacher"
    assert first.trigger.trigger_type == "static_obstacle_recovery"
    assert machine.step(
        timestamp=2.0, ego_actor=actor, student_plan=stopped_plan,
        teacher_control=moving_teacher, actor_state={"actors": []},
        static_recovery_hold=hold).control_authority == "student"
    second = machine.step(
        timestamp=2.05, ego_actor=actor, student_plan=stopped_plan,
        teacher_control=moving_teacher, actor_state={"actors": []},
        static_recovery_hold=hold)
    assert second.control_authority == "teacher"
    assert second.event_id == first.event_id + 1


def test_stagnation_requires_two_seconds_and_teacher_propulsion():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    assert machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                        teacher_control=_teacher_control(), actor_state={"actors": []}).control_authority == "student"
    assert machine.step(timestamp=1.9, ego_actor=actor, student_plan=_plan(),
                        teacher_control=_teacher_control(), actor_state={"actors": []}).control_authority == "student"
    decision = machine.step(timestamp=2.1, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "stagnation"



def test_teacher_yielding_does_not_reset_student_stagnation():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    stopped_teacher = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}
    for stamp, teacher in ((0.0, stopped_teacher), (0.8, _teacher_control()),
                           (1.0, stopped_teacher), (2.0, stopped_teacher)):
        decision = machine.step(
            timestamp=stamp, ego_actor=actor, student_plan=_plan(),
            teacher_control=teacher, actor_state={"actors": []})
        assert decision.control_authority == "student"
    decision = machine.step(
        timestamp=2.05, ego_actor=actor, student_plan=_plan(),
        teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.trigger.trigger_type == "stagnation"
    assert decision.trigger.details["duration_seconds"] == pytest.approx(2.0)
    assert decision.active_until == pytest.approx(4.05)


def test_student_movement_leaves_the_rolling_stagnation_window():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    for stamp, x, teacher in ((0.0, 0.0, {"steer": 0.0, "throttle": 0.0, "brake": 1.0}),
                              (3.0, 0.0, {"steer": 0.0, "throttle": 0.0, "brake": 1.0}),
                              (3.1, 1.0, {"steer": 0.0, "throttle": 0.0, "brake": 1.0}),
                              (3.2, 1.0, _teacher_control()), (4.9, 1.0, _teacher_control())):
        actor._transform.location.x = x
        decision = machine.step(timestamp=stamp, ego_actor=actor, student_plan=_plan(),
                                teacher_control=teacher, actor_state={"actors": []})
        assert decision.control_authority == "student"
    decision = machine.step(timestamp=5.1, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.trigger.trigger_type == "stagnation"
    assert decision.trigger.details["duration_seconds"] == 2.0


def test_teacher_takeover_time_does_not_count_as_student_stagnation():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    for stamp in (0.0, 2.0):
        first = machine.step(
            timestamp=stamp, ego_actor=actor, student_plan=_plan(),
            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert first.trigger.trigger_type == "stagnation"
    assert first.active_until == 4.0
    # Teacher may itself wait for cross traffic during its fixed two seconds.
    held = machine.step(
        timestamp=3.9, ego_actor=actor, student_plan=_plan(),
        teacher_control={"steer": 0.0, "throttle": 0.0, "brake": 1.0}, actor_state={"actors": []})
    assert held.event_id == first.event_id
    assert held.active_until == first.active_until
    assert held.trigger is None
    for stamp in (4.0, 5.9):
        decision = machine.step(
            timestamp=stamp, ego_actor=actor, student_plan=_plan(),
            teacher_control=_teacher_control(), actor_state={"actors": []})
        assert decision.control_authority == "student"
    decision = machine.step(
        timestamp=8.1, ego_actor=actor, student_plan=_plan(),
        teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.trigger.trigger_type == "stagnation"
    assert decision.event_id == first.event_id + 1
    assert decision.trigger.details["duration_seconds"] == 2.0


def test_red_light_trigger_precedes_mature_stagnation():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                 teacher_control=_teacher_control(), actor_state={"actors": []})
    actor._light = _RedLight()
    decision = machine.step(
        timestamp=2.0, ego_actor=actor, student_plan=_plan(),
        teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.trigger.trigger_type == "red_light_violation"

def test_teacher_steering_difference_alone_does_not_trigger():
    actor = _Actor(speed=5.0)
    machine = TakeoverStateMachine()
    decision = machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.control_authority == "student"
    assert decision.trigger is None

class _RedState:
    name = "Red"


class _StopWaypoint:
    road_id = 42
    lane_id = 1
    lane_width = 4.0

    def __init__(self, s=0.0, yaw=0.0):
        import math
        self.s = s
        self.is_junction = s > 3.0
        self.transform = _Transform(x=s * math.cos(math.radians(yaw)),
                                    y=s * math.sin(math.radians(yaw)), yaw=yaw)

    def next(self, distance):
        return [_StopWaypoint(self.s + distance, self.transform.rotation.yaw)]


class _RedLight:
    id = 7

    def __init__(self, yaw=0.0):
        self.yaw = yaw

    def get_state(self):
        return _RedState()

    def get_stop_waypoints(self):
        return [_StopWaypoint(yaw=self.yaw)]


def test_red_light_crossing_triggers_takeover():
    actor = _Actor(speed=5.0, light=_RedLight())
    machine = TakeoverStateMachine()
    decision = machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "red_light_violation"


def test_lane_departure_triggers_takeover():
    actor = _Actor(speed=5.0)
    actor._transform.location.y = 1.0
    machine = TakeoverStateMachine()
    decision = machine.step(timestamp=0.0, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "lane_departure"


def _world_actor(*, actor_id=2, x=4.0, y=0.0, vx=0.0, vy=0.0,
                yaw=0.0, half_length=1.0, half_width=0.9):
    return {
        "actor_id": actor_id,
        "is_ego": False,
        "semantic_class": "vehicle",
        "location": {"x": x, "y": y},
        "velocity": {"x": vx, "y": vy},
        "rotation": {"yaw": yaw},
        "bounding_box": {"extent": {"x": half_length, "y": half_width}},
    }


def test_fixed_release_rechecks_same_obstacle_on_next_student_frame():
    actor = _Actor(speed=5.0)
    state = {"actors": [
        {"actor_id": 1, "is_ego": True, "semantic_class": "vehicle",
         "location": {"x": 0.0, "y": 0.0}, "velocity": {"x": 5.0, "y": 0.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 1.0}}},
        _world_actor(actor_id=2, x=4.0, y=0.0),
    ]}
    machine = TakeoverStateMachine()
    first = machine.step(
        timestamp=0.0, ego_actor=actor, student_plan=_plan(),
        teacher_control=_teacher_control(), actor_state=state)
    assert first.control_authority == "teacher"
    released = machine.step(
        timestamp=2.1, ego_actor=actor, student_plan=_plan(),
        teacher_control={"steer": 0.0, "throttle": 0.0, "brake": 1.0}, actor_state=state)
    assert released.control_authority == "student"
    assert released.trigger is None
    reentered = machine.step(
        timestamp=2.15, ego_actor=actor, student_plan=_plan(),
        teacher_control={"steer": 0.0, "throttle": 0.0, "brake": 1.0}, actor_state=state)
    assert reentered.control_authority == "teacher"
    assert reentered.trigger.trigger_type == "predicted_collision"
    assert reentered.event_id != first.event_id


def test_adjacent_lane_vehicle_does_not_trigger_from_circular_padding():
    actor = _Actor(speed=5.0)
    state = {"actors": [
        {"actor_id": 1, "is_ego": True, "semantic_class": "vehicle",
         "location": {"x": 0.0, "y": 0.0}, "velocity": {"x": 5.0, "y": 0.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 0.9}}},
        _world_actor(y=2.6),
    ]}
    decision = TakeoverStateMachine().step(
        timestamp=0.0, ego_actor=actor, student_plan=_plan(),
        teacher_control=_teacher_control(), actor_state=state)
    assert decision.control_authority == "student"
    assert decision.trigger is None


def test_rotated_ego_frame_detects_collision_in_world_coordinates():
    actor = _Actor(speed=5.0, yaw=90.0)
    state = {"actors": [
        {"actor_id": 1, "is_ego": True, "semantic_class": "vehicle",
         "location": {"x": 0.0, "y": 0.0}, "velocity": {"x": 0.0, "y": 5.0},
         "rotation": {"yaw": 90.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 0.9}}},
        _world_actor(x=0.0, y=4.0, yaw=90.0),
    ]}
    decision = TakeoverStateMachine().step(
        timestamp=0.0, ego_actor=actor, student_plan=_plan(),
        teacher_control=_teacher_control(), actor_state=state)
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "predicted_collision"


def test_crossing_actor_is_detected_by_time_aligned_boxes():
    actor = _Actor(speed=5.0)
    state = {"actors": [
        {"actor_id": 1, "is_ego": True, "semantic_class": "vehicle",
         "location": {"x": 0.0, "y": 0.0}, "velocity": {"x": 5.0, "y": 0.0},
         "bounding_box": {"extent": {"x": 1.0, "y": 0.9}}},
        _world_actor(x=4.0, y=4.0, vx=0.0, vy=-2.0, yaw=-90.0),
    ]}
    decision = TakeoverStateMachine().step(
        timestamp=0.0, ego_actor=actor, student_plan=_plan(),
        teacher_control=_teacher_control(), actor_state=state)
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "predicted_collision"


@pytest.mark.parametrize("yaw", [0.0, 90.0, 180.0, -90.0])
def test_takeover_axes_match_carla_forward_and_right(yaw):
    from math import cos, sin, radians
    from src.onsite_common.teacher.takeover import _local_to_world, _world_to_ego
    angle = radians(yaw)
    pose = (10.0, -20.0, angle)
    # CARLA Transform.get_right_vector: (-sin(yaw), cos(yaw)).
    right_world = (10.0 - 2.0 * sin(angle), -20.0 + 2.0 * cos(angle))
    assert _local_to_world((0.0, 2.0), pose) == pytest.approx(right_world)
    assert _world_to_ego(right_world, pose) == pytest.approx((0.0, 2.0))


@pytest.mark.parametrize("yaw", [0.0, 90.0, 180.0, -90.0])
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_turning_student_collision_is_on_actual_side(yaw, side):
    from math import cos, sin, radians
    from src.onsite_common.teacher.takeover import _collision_trigger, TakeoverConfig
    angle = radians(yaw)
    actor = _Actor(x=10.0, y=20.0, yaw=yaw)
    times = np.arange(0.5, 3.01, 0.5)
    plan = np.column_stack((side * 0.8 * times ** 2, times * 5.0))

    def obstacle(lateral):
        return _world_actor(x=10.0 + 15.0 * cos(angle) - lateral * sin(angle),
                            y=20.0 + 15.0 * sin(angle) + lateral * cos(angle), yaw=yaw)

    config = TakeoverConfig()
    assert _collision_trigger(plan, actor, {"actors": [obstacle(side * 7.2)]}, config, 1.0)
    assert _collision_trigger(plan, actor, {"actors": [obstacle(-side * 7.2)]}, config, 1.0) is None


def test_stationary_prediction_cannot_rotate_current_body():
    from src.onsite_common.teacher.takeover import _student_prediction_poses
    times = np.arange(0.5, 3.01, 0.5)
    points = np.column_stack((times * 0.002, times * 0.005))
    samples = _student_prediction_poses(points, times, (1.0, 2.0, 0.0), 3.0, 1.0)
    assert samples[0] == (0.0, (1.0, 2.0), 0.0)
    for previous, current in zip(samples, samples[1:]):
        distance = np.linalg.norm(np.asarray(current[1]) - previous[1])
        assert abs(current[2] - previous[2]) <= distance + 1e-12
    assert abs(samples[-1][2]) < 0.02


def test_recorded_stopped_vehicle_beside_obstacle_has_no_immediate_collision():
    from src.onsite_common.teacher.takeover import _collision_trigger, TakeoverConfig
    actor = _Actor(x=-60.58584, y=135.25005, yaw=179.178, speed=0.0)
    actor.bounding_box.extent = SimpleNamespace(x=2.45, y=1.08)
    obstacle = _world_actor(x=-59.3, y=131.8, yaw=178.7,
                            half_length=2.395889759, half_width=1.081725)
    # Actual six-point student plan at the erroneous zero-second trigger.
    plan = np.asarray([
        [-0.4050391614, 0.1914737374], [-0.0261666551, 0.2033729702],
        [-0.0202260371, 0.4451340437], [-0.0613874495, 0.6265198588],
        [-0.1128635556, 0.9491354823], [-0.1770880520, 1.3029900789],
    ])
    assert _collision_trigger(plan, actor, {"actors": [obstacle]}, TakeoverConfig(), 1.0) is None


def test_vehicle_curvature_uses_axle_distance_not_world_x_difference():
    from src.onsite_common.teacher.takeover import _vehicle_curvature_limit
    actor = _Actor()
    physical = actor.get_physics_control()
    expected = _vehicle_curvature_limit(actor)
    for wheel in physical.wheels:
        x, y = wheel.position.x, wheel.position.y
        wheel.position.x, wheel.position.y = 20000.0 - y, -10000.0 + x
    actor.get_physics_control = lambda: physical
    assert _vehicle_curvature_limit(actor) == pytest.approx(expected)


def test_collision_respects_bounding_box_center_offset():
    from src.onsite_common.teacher.takeover import _collision_trigger, TakeoverConfig
    actor = _Actor(speed=0.0)
    actor.bounding_box.location = SimpleNamespace(x=1.0, y=0.0)
    obstacle = _world_actor(x=2.5, y=0.0)
    decision = _collision_trigger(np.zeros((6, 2)), actor,
                                  {"actors": [obstacle]}, TakeoverConfig(), 1.0)
    assert decision is not None
    assert decision.details["ttc_seconds"] == 0.0


def test_invalid_vehicle_steering_geometry_is_not_silently_guessed():
    from src.onsite_common.teacher.takeover import _vehicle_curvature_limit
    actor = _Actor()
    actor.get_physics_control = lambda: SimpleNamespace(wheels=[])
    with pytest.raises(ValueError, match="front-steered"):
        _vehicle_curvature_limit(actor)


def test_red_light_trigger_uses_junction_boundary_not_trigger_area():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor = _Actor(speed=0.0, light=_RedLight())
    # Trigger area is at x=0; official stop boundary is at x=3.
    actor._transform.location.x = 0.5
    assert _red_light_trigger([[0.0, 0.1]] * 6, actor) is None
    decision = _red_light_trigger(_plan(), actor)
    assert decision.trigger_type == "red_light_violation"
    assert decision.details["stop_line_forward_m"] == pytest.approx(2.5)


def test_stationary_or_departed_stop_line_does_not_retrigger():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor = _Actor(x=3.1, speed=0.0, light=_RedLight())
    assert _red_light_trigger([[0.0, 0.0]] * 6, actor) is None
    assert _red_light_trigger(_plan(), actor).trigger_type == "red_light_violation"
    actor._transform.location.x = 5.1
    assert _red_light_trigger(_plan(), actor) is None


def test_stop_line_segment_intersection_between_plan_samples():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor = _Actor(light=_RedLight())
    # Both samples lie outside the lane laterally, but their segment crosses
    # the actual stop line inside the lane.
    plan = [[-3.0, 2.0], [3.0, 4.0]] + [[3.0, 5.0]] * 4
    assert _red_light_trigger(plan, actor).trigger_type == "red_light_violation"


def test_neighbor_lane_and_off_line_turn_do_not_trigger():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor = _Actor(light=_RedLight())
    actor._world = SimpleNamespace(get_map=lambda: SimpleNamespace(
        get_waypoint=lambda *a, **k: SimpleNamespace(road_id=42, lane_id=2)))
    assert _red_light_trigger(_plan(), actor) is None
    actor._world = _World()
    assert _red_light_trigger([[4.0, 1.0], [4.0, 4.0]] + [[4.0, 5.0]] * 4, actor) is None


def test_rotated_stop_line_keeps_world_coordinate_crossing():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor = _Actor(yaw=90.0, light=_RedLight(yaw=90.0))
    assert _red_light_trigger(_plan(), actor).trigger_type == "red_light_violation"
    assert _red_light_trigger([[0.0, 0.1]] * 6, actor) is None


def test_native_town03_signal_boundary_matches_evaluator():
    from pathlib import Path
    from src.onsite_common.teacher.takeover import _signal_stop_waypoints
    carla = pytest.importorskip("carla")
    root = Path(__file__).resolve().parents[1]
    xodr = root / "data/raw/posttraining_v1/maps/abf177bcd9b66cfefb7ac4919f6456815f1384f4229f1343c8a6a90bbb7713c9.xodr"
    if not xodr.is_file():
        pytest.skip("native Town03 map unavailable")
    world_map = carla.Map("Town03", xodr.read_text())
    # Native light 81 trigger waypoint and evaluator stop line, read independently
    # from the unchanged CARLA/RunningRedLightTest during the failed B run.
    trigger = world_map.get_waypoint(carla.Location(
        x=84.6467514038086, y=-118.29093170166016, z=8.0))
    light = SimpleNamespace(get_stop_waypoints=lambda: [trigger])
    stop = _signal_stop_waypoints(light)[0]
    assert (stop.road_id, stop.lane_id) == (42, 1)
    assert stop.transform.location.x == pytest.approx(84.77037048339844, abs=1e-3)
    assert stop.transform.location.y == pytest.approx(-121.78874969482422, abs=1e-3)


def test_stop_lane_cycle_or_missing_junction_fails_explicitly():
    from src.onsite_common.teacher.takeover import _signal_stop_waypoints
    waypoint = _StopWaypoint()
    light = SimpleNamespace(get_stop_waypoints=lambda: [waypoint])
    waypoint.next = lambda _: [waypoint]
    with pytest.raises(ValueError, match="does not reach a junction"):
        _signal_stop_waypoints(light)
    waypoint.next = lambda _: []
    with pytest.raises(ValueError, match="no unique junction approach"):
        _signal_stop_waypoints(light)


def _start_stagnation_takeover(machine, actor):
    for stamp in (0.0, 2.0):
        decision = machine.step(
            timestamp=stamp, ego_actor=actor, student_plan=_plan(),
            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "stagnation"
    return decision
def test_stagnation_uses_displacement_despite_short_velocity_pulses():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    for stamp, position, speed in ((0.0, 0.0, 0.0), (.5, .03, .3),
                                    (1.0, .04, 0.0), (1.5, .08, .4)):
        actor._transform.location.x = position
        actor._velocity.x = speed
        decision = machine.step(timestamp=stamp, ego_actor=actor, student_plan=_plan(),
                                teacher_control=_teacher_control(), actor_state={"actors": []})
        assert decision.control_authority == "student"
    actor._transform.location.x = .1
    actor._velocity.x = .3
    decision = machine.step(timestamp=2.0, ego_actor=actor, student_plan=_plan(),
                            teacher_control=_teacher_control(), actor_state={"actors": []})
    assert decision.trigger.trigger_type == "stagnation"
    assert decision.trigger.details["student_progress_mps"] == pytest.approx(.05)


def test_stationary_speed_sample_does_not_erase_real_student_motion():
    actor = _Actor(speed=0.0)
    machine = TakeoverStateMachine()
    for stamp in np.arange(0.0, 4.01, .1):
        actor._transform.location.x = float(stamp)
        decision = machine.step(timestamp=float(stamp), ego_actor=actor, student_plan=_plan(),
                                teacher_control=_teacher_control(), actor_state={"actors": []})
        assert decision.control_authority == "student"


@pytest.mark.parametrize("desired_speed, brake_speed", [(0.287, 0.4), (0.399, 0.4),
                                                         (0.4, 0.4), (0.6, 0.4),
                                                         (0.6, 0.9)])
def test_stagnation_uses_native_control_instead_of_planned_motion(desired_speed, brake_speed):
    from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
    from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame

    controller = UniADControllerFrame(PIDController(brake_speed=brake_speed), 0., [0., 10.])
    plan = np.column_stack((np.arange(1, 7) * .5 * desired_speed, np.zeros(6)))
    control = controller.select(plan)
    # All these plans pass the former 0.1 m/s proxy, even when PID commands a stop.
    assert np.linalg.norm(plan[0]) / .5 > .1
    before = controller.record()
    machine, actor = TakeoverStateMachine(), _Actor(speed=0.)
    for stamp in (0., 1., 2.05):
        decision = machine.step(timestamp=stamp, ego_actor=actor, student_plan=_plan(),
                                teacher_control=control, actor_state={"actors": []})
    if desired_speed < brake_speed:
        assert control["brake"] == 1. and control["throttle"] == 0.
        assert decision.control_authority == "student"
        assert decision.trigger is None
    else:
        assert control["throttle"] > 0. and control["brake"] == 0.
        assert decision.trigger.trigger_type == "stagnation"
        assert decision.trigger.details["teacher_throttle"] == control["throttle"]
        assert decision.trigger.details["teacher_brake"] == 0.
    assert controller.record() == before


@pytest.mark.parametrize("throttle, brake", [(0., 0.), (0., 1.), (.2, .1), (.8, 1.)])
def test_stagnation_does_not_take_over_for_coasting_or_braking(throttle, brake):
    machine, actor = TakeoverStateMachine(), _Actor(speed=0.)
    control = dict(steer=0., throttle=throttle, brake=brake)
    for stamp in (0., 2.1, 4.2):
        decision = machine.step(timestamp=stamp, ego_actor=actor, student_plan=_plan(),
                                teacher_control=control, actor_state={"actors": []})
        assert decision.control_authority == "student"
        assert decision.trigger is None


@pytest.mark.parametrize("field,value", [("throttle", float("nan")), ("brake", float("inf")),
                                         ("throttle", -.1), ("brake", 1.1)])
def test_stagnation_rejects_invalid_controller_output(field, value):
    control = dict(_teacher_control(), **{field: value})
    with pytest.raises(ValueError, match="Teacher"):
        TakeoverStateMachine().step(timestamp=0., ego_actor=_Actor(), student_plan=_plan(),
                                    teacher_control=control, actor_state={"actors": []})


def test_teacher_braking_does_not_suppress_collision_takeover(monkeypatch):
    from src.onsite_common.teacher import takeover
    trigger = takeover.TriggerDecision("predicted_collision", {"actor_id": 2})
    monkeypatch.setattr(takeover, "_collision_trigger", lambda *args, **kwargs: trigger)
    decision = TakeoverStateMachine().step(
        timestamp=0., ego_actor=_Actor(), student_plan=_plan(),
        teacher_control=dict(steer=0., throttle=0., brake=1.), actor_state={"actors": []})
    assert decision.control_authority == "teacher"
    assert decision.trigger is trigger


def test_no_red_light_keeps_warmup_plan_short_circuit():
    from types import SimpleNamespace
    from src.onsite_common.teacher.takeover import _red_light_trigger
    assert _red_light_trigger(None, SimpleNamespace()) is None
    assert _red_light_trigger(None, SimpleNamespace(get_traffic_light=lambda: None)) is None
    green = SimpleNamespace(get_state=lambda: SimpleNamespace(name="Green"))
    assert _red_light_trigger(None, SimpleNamespace(get_traffic_light=lambda: green)) is None


def _borrowed_signal_actor(*, x=0., y=3.5, yaw=0.):
    from src.onsite_common.teacher.takeover import SignalStopLine
    actor = _Actor(x=x, y=y, yaw=yaw, speed=0.)
    waypoint = SimpleNamespace(road_id=42, lane_id=-1, lane_width=4.,
                               transform=_Transform(y=y))
    actor._world = SimpleNamespace(get_map=lambda: SimpleNamespace(
        get_waypoint=lambda *args, **kwargs: waypoint))
    line = SignalStopLine(_RedLight(), (3., 0.), (1., 0.), -2., 5.5)
    return actor, line


def test_bound_red_signal_catches_vehicle_front_with_no_native_light():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor, signal = _borrowed_signal_actor()
    plan = [[0., 2.1]] * 6  # centre never reaches x=3, but the front crosses it
    assert _red_light_trigger(plan, actor) is None
    trigger = _red_light_trigger(plan, actor, bound_signal=signal)
    assert trigger.trigger_type == "red_light_violation"
    assert trigger.details["traffic_light_id"] == signal.light.id
    assert trigger.details["stop_line_forward_m"] == pytest.approx(3.)
    actor._light = SimpleNamespace(id=99, get_state=lambda: SimpleNamespace(name="Green"))
    assert _red_light_trigger(plan, actor, bound_signal=signal) is not None


def test_bound_red_signal_preserves_two_second_release_and_retrigger():
    actor, signal = _borrowed_signal_actor()
    machine = TakeoverStateMachine()
    arguments = dict(ego_actor=actor, student_plan=_plan(),
                     teacher_control=dict(steer=0., throttle=0., brake=1.),
                     actor_state={"actors": []}, bound_signal=signal)
    first = machine.step(timestamp=0., **arguments)
    assert first.trigger.trigger_type == "red_light_violation"
    assert first.control_authority == "teacher"
    assert machine.step(timestamp=1.95, **arguments).event_id == first.event_id
    assert machine.step(timestamp=2., **arguments).control_authority == "student"
    next_event = machine.step(timestamp=2.05, **arguments)
    assert next_event.trigger.trigger_type == "red_light_violation"
    assert next_event.event_id == first.event_id + 1


@pytest.mark.parametrize("x,y,yaw", [(0., 9., 0.), (7., 3.5, 180.), (5.1, 3.5, 0.)])
def test_bound_signal_does_not_cover_other_roads_opposite_motion_or_departed_vehicle(x, y, yaw):
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor, signal = _borrowed_signal_actor(x=x, y=y, yaw=yaw)
    assert _red_light_trigger(_plan(), actor, bound_signal=signal) is None


def test_bound_signal_stationary_is_quiet_but_red_restart_after_nose_entry_is_rejected():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor, signal = _borrowed_signal_actor()
    actor._transform.location.x = 1.8
    assert _red_light_trigger([[0., 0.]] * 6, actor, bound_signal=signal) is None
    signal.light.get_state = lambda: SimpleNamespace(name="Green")
    assert _red_light_trigger(None, actor, bound_signal=signal) is None
    actor._transform.location.x = 2.2  # only the front entered before stopping
    signal.light.get_state = lambda: SimpleNamespace(name="Red")
    assert _red_light_trigger([[0., 0.]] * 6, actor, bound_signal=signal) is None
    assert _red_light_trigger(_plan(), actor, bound_signal=signal) is not None
    actor._transform.location.x = 4.1  # physical rear clear, official tail still before
    assert _red_light_trigger(_plan(), actor, bound_signal=signal) is not None
    actor._transform.location.x = 5.1  # complete evaluator segment is now clear
    assert _red_light_trigger(_plan(), actor, bound_signal=signal) is None


def test_bound_signal_uses_rotated_and_offset_body_not_only_centre():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    actor, signal = _borrowed_signal_actor()
    plan = [[0., 1.51]] * 6
    assert _red_light_trigger(plan, actor, bound_signal=signal) is None
    actor.bounding_box.location = SimpleNamespace(x=.6, y=.2)
    actor.bounding_box.rotation = SimpleNamespace(yaw=90.)
    assert _red_light_trigger(plan, actor, bound_signal=signal) is not None


@pytest.mark.parametrize("angle", [0., 1.2, -2.])
def test_bound_signal_sweep_is_invariant_to_world_rotation_and_translation(angle):
    from src.onsite_common.teacher.takeover import SignalStopLine, red_light_sweep_trigger
    c, sn = np.cos(angle), np.sin(angle)
    rotation, translation = np.array([[c, -sn], [sn, c]]), np.array([-41., 29.])
    start = rotation @ [0., 3.5] + translation
    actor, _ = _borrowed_signal_actor(x=start[0], y=start[1], yaw=np.degrees(angle))
    line = SignalStopLine(_RedLight(), tuple(rotation @ [3., 0.] + translation),
                          (c, sn), -2., 5.5)
    xy = np.array([[0., 3.5], [2.1, 3.5]]) @ rotation.T + translation
    poses = np.column_stack([xy, np.full(2, angle)])
    trigger = red_light_sweep_trigger(poses, actor, bound_signal=line)
    assert trigger.trigger_type == "red_light_violation"
    assert trigger.details["stop_line_forward_m"] == pytest.approx(3.)


def test_swept_body_edge_crosses_finite_line_even_when_corners_are_outside_segment():
    from src.onsite_common.teacher.takeover import SignalStopLine, red_light_sweep_trigger
    actor = _Actor(speed=0.)
    actor.bounding_box.extent.y = 2.
    line = SignalStopLine(_RedLight(), (3., 0.), (1., 0.), -.1, .1)
    assert red_light_sweep_trigger([[0., 0., 0.], [2.1, 0., 0.]], actor,
                                  bound_signal=line) is not None


@pytest.mark.parametrize("kwargs", [dict(forward_xy=(2., 0.)), dict(point_xy=(float("nan"), 0.)),
                                     dict(lateral_min=2., lateral_max=2.)])
def test_bound_signal_rejects_invalid_geometry(kwargs):
    from src.onsite_common.teacher.takeover import SignalStopLine
    values = dict(light=_RedLight(), point_xy=(3., 0.), forward_xy=(1., 0.),
                  lateral_min=-2., lateral_max=5.5)
    values.update(kwargs)
    with pytest.raises(ValueError):
        SignalStopLine(**values)


@pytest.mark.parametrize("angle", [0., 1.2, -2.])
def test_signal_geometry_preserves_official_tail_in_actor_frame(angle):
    from src.onsite_common.teacher.takeover import signal_vehicle_points
    actor = _Actor()
    actor.bounding_box.location = SimpleNamespace(x=.7, y=-.2)
    actor.bounding_box.rotation = SimpleNamespace(yaw=40.)
    c, sn = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -sn], [sn, c]])
    origin = np.array([-25., 17.])
    points = signal_vehicle_points(actor, [[*origin, angle]])[0]
    np.testing.assert_allclose(points[-2:], np.array([[-.8, 0.], [-2., 0.]]) @ rotation.T + origin)
    assert points.shape == (6, 2)


def test_sustained_teacher_speed_advantage_triggers_before_student_stops():
    actor = _Actor(speed=1.0)
    machine = TakeoverStateMachine()
    student = [[0.0, 0.5 * (i + 1)] for i in range(6)]
    for stamp in (0.0, 1.0):
        actor._transform.location.x = stamp
        result = machine.step(
            timestamp=stamp, ego_actor=actor, student_plan=student,
            teacher_plan=_plan(), teacher_control=_teacher_control(),
            actor_state={"actors": []})
        assert result.control_authority == "student"
    actor._transform.location.x = 2.1
    result = machine.step(
        timestamp=2.1, ego_actor=actor, student_plan=student,
        teacher_plan=_plan(), teacher_control=_teacher_control(),
        actor_state={"actors": []})
    assert result.control_authority == "teacher"
    assert result.trigger.trigger_type == "progress_deficit"
    assert result.trigger.details["teacher_minus_student_desired_speed_mps"] == pytest.approx(1.0)
    assert machine.step(
        timestamp=4.1, ego_actor=actor, student_plan=student,
        teacher_plan=_plan(), teacher_control=_teacher_control(),
        actor_state={"actors": []}).control_authority == "student"


def test_progress_deficit_requires_executed_teacher_propulsion():
    actor = _Actor(speed=1.0)
    machine = TakeoverStateMachine()
    student = [[0.0, 0.5 * (i + 1)] for i in range(6)]
    for stamp in (0.0, 1.0, 2.1, 3.1):
        actor._transform.location.x = stamp
        control = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}
        result = machine.step(
            timestamp=stamp, ego_actor=actor, student_plan=student,
            teacher_plan=_plan(), teacher_control=control,
            actor_state={"actors": []})
        assert result.control_authority == "student"
