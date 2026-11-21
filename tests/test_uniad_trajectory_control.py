"""Original controller parity, state ownership and executed-label identity."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame, execute_native
from src.onsite_common.teacher.v4.control_backend.planning import route_trajectory
from src.onsite_common.teacher.v4.control_backend.record import (
    SHADOW_SCHEMA_VERSION, _flatten_v4_row)
from src.onsite_uniad.training.posttraining_adapter import command_targets


def direct_original(pid, plan, speed, target):
    with np.errstate(divide="ignore", invalid="ignore"):
        steer, throttle, brake, _ = pid.control_pid(plan, np.asarray(speed), target)
    if brake < .05:
        brake = 0.
    if throttle > brake:
        brake = 0.
    if speed > 5:
        throttle = 0.
    return dict(steer=float(np.clip(float(steer), -1, 1)),
                throttle=float(np.clip(float(throttle), 0, .75)),
                brake=float(np.clip(float(brake), 0, 1)))


@pytest.mark.parametrize("speed", [-1., -.1, -1e-6, 0., .1, 3., 5., 5.01, 8.])
@pytest.mark.parametrize("bearing", [-.4, 0., .4])
@pytest.mark.parametrize("distance", [0., .1, 1.5, 4.])
def test_shared_execution_exact_original_pid_and_priority(speed, bearing, distance):
    plan = np.arange(1, 7, dtype=np.float32)[:, None] * distance * np.array(
        [np.sin(bearing), np.cos(bearing)], dtype=np.float32)
    target = np.array([.25, 6.])
    pid = PIDController()
    for i in range(40):
        pid.turn_controller.step(i / 1000.)
        pid.speed_controller.step((i % 5) / 20.)
    expected = direct_original(copy.deepcopy(pid), plan, speed, target)
    actual, _ = execute_native(copy.deepcopy(pid), plan, speed, target)
    assert actual == expected


def test_candidate_previews_are_isolated_and_commit_advances_once():
    pid = PIDController()
    frame = UniADControllerFrame(pid, 0., [1., 8.])
    plan = np.column_stack([np.arange(1, 7) * .5, np.zeros(6)])
    before = frame.record()
    expected = frame.preview(plan)[0]
    for _ in range(10):
        assert frame.preview(plan)[0] == expected
    assert frame.record() == before
    assert list(pid.turn_controller._window) == [0] * 40
    with pytest.raises(RuntimeError):
        frame.commit()
    assert frame.select(plan) == expected
    committed = frame.commit()
    native = copy.deepcopy(pid)
    execute_native(native, plan[:, ::-1], 0., np.array([1., 8.]))
    assert list(committed.turn_controller._window) == list(native.turn_controller._window)
    assert list(committed.speed_controller._window) == list(native.speed_controller._window)
    assert frame.record() == before


@pytest.mark.parametrize("navigation", [[0., 8.], [.25, 8.], [-.25, 8.], [6., 2.]])
@pytest.mark.parametrize("bearing", [-.5, .5])
def test_teacher_projection_uses_original_navigation_and_reachable_aim(navigation, bearing):
    frame = UniADControllerFrame(PIDController(), 1., navigation)
    plan = np.arange(1, 7)[:, None] * np.array([np.cos(bearing), np.sin(bearing)])
    original = frame.record()
    command = frame.route_command(plan)
    _, meta = frame.preview(command)
    assert abs(meta["angle"] - meta["angle_final"]) < 2e-6
    assert frame.record() == original
    np.testing.assert_allclose(np.linalg.norm(np.diff(command, axis=0), axis=1), 1., atol=1e-6)


def test_route_samples_are_half_second_and_do_not_jump_backwards():
    route = np.column_stack([np.arange(-10., 30.), np.zeros(40)])
    plan, clamped = route_trajectory(route, 2.)
    np.testing.assert_allclose(plan, np.column_stack([np.arange(1, 7), np.zeros(6)]))
    assert not clamped
    stop, _ = route_trajectory(route, 0.)
    assert not stop.any()


def command_row(speed=1.):
    frame = UniADControllerFrame(PIDController(), speed, [.2, 12.])
    plan = frame.route_command(np.column_stack([np.arange(1, 7), np.full(6, -.01)]))
    control = frame.select(plan)
    return {
        "schema_version": SHADOW_SCHEMA_VERSION,
        "coordinate_frame": "carla_ego_x_forward_y_right",
        "trajectory_xy": plan.tolist(), "sample_times_seconds": list(np.arange(1, 7) * .5),
        "controller_input": frame.record(),
        **{"teacher_" + k: v for k, v in control.items()},
    }


def test_command_labels_include_every_point_without_future_motion():
    row = command_row()
    target, mask = command_targets(pd.DataFrame([row]))
    np.testing.assert_array_equal(target[0], np.asarray(row["trajectory_xy"], np.float32)[:, ::-1])
    assert mask.shape == (1, 6) and mask.all()


@pytest.mark.parametrize("corrupt", ["legacy", "control", "times", "coordinate"])
def test_training_rejects_legacy_and_nonreplayable_command(corrupt):
    row = command_row()
    if corrupt == "legacy":
        row["schema_version"] = "teacher_v4_multimodal_shadow_observation_v1"
    elif corrupt == "control":
        row["teacher_steer"] += .1
    elif corrupt == "times":
        row["sample_times_seconds"][0] = .1
    else:
        row["coordinate_frame"] = "world"
    with pytest.raises(ValueError):
        command_targets(pd.DataFrame([row]))


@pytest.mark.parametrize("speed", [-.1, -1e-6, 0., 1.])
def test_shadow_applied_authority_and_parquet_roundtrip(tmp_path, speed):
    row = command_row(speed)
    control = {k: row["teacher_" + k] for k in ("steer", "throttle", "brake")}
    record = dict(schema_version=SHADOW_SCHEMA_VERSION,
                  control_authority="teacher", world_frame=100, agent_step=0,
                  carla_elapsed_second=1.,
                  sensor_frame_ids={k: 100 for k in (
                      "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                      "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "IMU")},
                  student_control=dict(steer=0., throttle=0., brake=1.),
                  applied_control=control,
                  teacher=dict(row, world_frame=100, timestamp=1.,
                               teacher_version="teacher_v4_multimodal",
                               control=control))
    flat = _flatten_v4_row(record)
    path = tmp_path / "teacher.parquet"
    pd.DataFrame([flat]).to_parquet(path)
    targets, masks = command_targets(pd.read_parquet(path))
    assert targets.shape == (1, 6, 2) and masks.all()
    record["applied_control"] = dict(control, steer=control["steer"] + .1)
    with pytest.raises(ValueError, match="authority"):
        _flatten_v4_row(record)


def test_native_forecast_is_reproducible_and_cannot_mutate_live_state():
    class Model:
        time_step = .05
        @staticmethod
        def forecast_ego_vehicle(location, heading, speed, control):
            v = float(np.asarray(speed).reshape(-1)[0])
            yaw = float(np.asarray(heading).reshape(-1)[0])
            steer, throttle, brake = control
            position = np.asarray(location) + np.array([np.cos(yaw), np.sin(yaw), 0.]) * v * .05
            return position, yaw + steer * .05, max(0., v + (throttle - brake) * .05)
    frame = UniADControllerFrame(PIDController(), 2., [.2, 12.])
    plan = np.column_stack([np.arange(1, 7), np.zeros(6)])
    before = frame.record()
    poses = frame.forecast(plan, 2., Model())
    assert poses.shape == (31, 3) and poses[-1, 0] > 4
    np.testing.assert_array_equal(poses, frame.forecast(plan, 2., Model()))
    coarse = frame.forecast(plan, 2., Model(), replan_every=2)
    assert coarse.shape == (31, 3) and np.isfinite(coarse).all()
    assert frame.record() == before


@pytest.mark.parametrize("clear", [True, False])
def test_teacher_step_uses_command_before_control_and_no_garage_actuator(monkeypatch, clear):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    vehicle = SimpleNamespace(
        get_location=lambda: SimpleNamespace(x=10., y=20., z=0.),
        get_transform=lambda: SimpleNamespace(rotation=SimpleNamespace(yaw=90.)))
    agent = SimpleNamespace(
        initialized=True, step=1, _vehicle=vehicle, target_speed=2., ego_model=object(),
        _waypoint_planner=SimpleNamespace(route_index=0, route_points=np.array([[10., 20.], [10., 40.]])))
    adapter = object.__new__(module.TeacherV4ShadowAdapter)
    adapter._agent, adapter._last_frame = agent, None
    adapter._spec = SimpleNamespace(version="teacher_v4_multimodal")
    adapter._planning_config = SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.)
    adapter._command_speed = 2.
    agent._onsite_planning_config = adapter._planning_config
    frame = UniADControllerFrame(PIDController(), 2., [0., 10.])
    monkeypatch.setattr(module, "update_intent", lambda agent, inputs: None)
    blocker_calls = []
    def counted_blocker(agent, poses):
        blocker_calls.append(1)
        return None if clear else "test_obstacle"
    monkeypatch.setattr(module, "execution_blocker", counted_blocker)
    monkeypatch.setattr(frame, "forecast", lambda route, speed, model, **kwargs: np.zeros((31, 3)))
    result = adapter.step({}, 1., 20, frame)
    assert result.controller_input == frame.record()
    assert result.control == frame.preview(result.trajectory_xy)[0]
    assert np.any(result.trajectory_xy) == clear
    if not clear:
        assert result.control["brake"] == 1. and result.control["throttle"] == 0.
    first_calls = len(blocker_calls)
    adapter.step({}, 1.05, 21, frame)
    assert len(blocker_calls) > first_calls


def test_execution_safety_rejects_physical_collision_and_offroad(monkeypatch):
    import sys
    from src.onsite_common.teacher.v4.control_backend.planning import execution_blocker
    class Location:
        def __init__(self, x=0., y=0., z=0.):
            self.x, self.y, self.z = x, y, z
        def distance(self, other):
            return np.linalg.norm([self.x-other.x, self.y-other.y, self.z-other.z])
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(
        Location=Location, LaneType=SimpleNamespace(Parking="parking")))
    def actor(identity, x):
        loc = Location(x=x)
        box = SimpleNamespace(location=Location(), rotation=SimpleNamespace(yaw=0.),
                              extent=SimpleNamespace(x=1., y=.5, z=.5))
        return SimpleNamespace(id=identity, type_id="vehicle.test", bounding_box=box,
                               get_location=lambda: loc, get_velocity=lambda: Location(),
                               get_transform=lambda: SimpleNamespace(location=loc, rotation=SimpleNamespace(yaw=0.)),
                               get_traffic_light=lambda: None)
    ego, obstacle = actor(1, 0.), actor(2, 5.)
    world = SimpleNamespace(get_actors=lambda: [ego, obstacle])
    world_map = SimpleNamespace(get_waypoint=lambda *args, **kwargs: object())
    agent = SimpleNamespace(_vehicle=ego, _world=world, world_map=world_map,
                            _waypoint_planner=SimpleNamespace(_onsite_route_signals=()),
                            config=SimpleNamespace(detection_radius=50.))
    stopped = np.zeros((31, 3))
    moving = stopped.copy()
    moving[:, 0] = np.arange(31) * .2
    assert execution_blocker(agent, stopped) is None
    assert execution_blocker(agent, moving).startswith("collision")
    world_map.get_waypoint = lambda *args, **kwargs: None
    assert execution_blocker(agent, stopped).startswith("offroad")


def test_execution_safety_checks_static_detour_obstacle_on_actual_path(monkeypatch):
    import sys
    from src.onsite_common.teacher.v4.control_backend.planning import execution_blocker
    class Location:
        def __init__(self, x=0., y=0., z=0.):
            self.x, self.y, self.z = x, y, z
        def distance(self, other):
            return np.linalg.norm([self.x-other.x, self.y-other.y, self.z-other.z])
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(
        Location=Location, LaneType=SimpleNamespace(Parking="Parking")))
    def actor(identity, x):
        loc = Location(x=x)
        box = SimpleNamespace(location=Location(), rotation=SimpleNamespace(yaw=0.),
                              extent=SimpleNamespace(x=1., y=.5, z=.5))
        return SimpleNamespace(id=identity, type_id="vehicle.test", bounding_box=box,
                               get_location=lambda: loc, get_velocity=lambda: Location(),
                               get_transform=lambda: SimpleNamespace(location=loc, rotation=SimpleNamespace(yaw=0.)),
                               get_traffic_light=lambda: None)
    ego, parked = actor(1, 0.), actor(2, 5.)
    world = SimpleNamespace(get_actors=lambda: [ego, parked])
    agent = SimpleNamespace(
        _vehicle=ego, _world=world,
        world_map=SimpleNamespace(get_waypoint=lambda *args, **kwargs: object()),
        config=SimpleNamespace(detection_radius=50.),
        _onsite_static_obstacle_ids={2},
        _onsite_detour_end_index=20,
        _waypoint_planner=SimpleNamespace(route_index=0),
    )
    moving = np.zeros((31, 3))
    moving[:, 0] = np.arange(31) * .2
    assert execution_blocker(agent, moving).startswith("collision")
    # A geometrically validated ideal detour cannot exempt this body from
    # the native PID execution forecast, before or after detour completion.
    agent._waypoint_planner.route_index = 20
    assert execution_blocker(agent, moving).startswith("collision")


def test_execution_safety_uses_official_position_predicate(monkeypatch):
    import sys
    from src.onsite_common.teacher.v4.control_backend.planning import execution_blocker
    class Location:
        def __init__(self, x=0., y=0., z=0.):
            self.x, self.y, self.z = x, y, z
        def distance(self, other):
            return np.linalg.norm([self.x-other.x, self.y-other.y, self.z-other.z])
    class LaneType:
        Parking = "Parking"
    waypoint = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(
        Location=Location, LaneType=LaneType))
    box = SimpleNamespace(location=Location(), rotation=SimpleNamespace(yaw=0.),
                          extent=SimpleNamespace(x=1., y=.5, z=.5))
    ego = SimpleNamespace(
        id=1, type_id="vehicle.ego", bounding_box=box,
        get_location=lambda: Location(),
        get_transform=lambda: SimpleNamespace(
            location=Location(), rotation=SimpleNamespace(yaw=0.)))
    world = SimpleNamespace(get_actors=lambda: [ego])
    def get_waypoint(location, project_to_road=False, lane_type=None):
        # Only the predicted vehicle position is on the native driving lane;
        # its corners are deliberately outside this test predicate.
        if (not project_to_road and lane_type is None
                and abs(location.x) < 1e-9 and abs(location.y) < 1e-9):
            return waypoint
        return None
    agent = SimpleNamespace(
        _vehicle=ego, _world=world,
        world_map=SimpleNamespace(get_waypoint=get_waypoint),
        _waypoint_planner=SimpleNamespace(_onsite_route_signals=()),
        config=SimpleNamespace(detection_radius=50.))
    assert execution_blocker(agent, np.zeros((31, 3))) is None


@pytest.mark.parametrize("navigation_right", [-3.5, 3.5])
def test_near_navigation_tangent_does_not_rotate_parallel_detour(navigation_right):
    frame = UniADControllerFrame(PIDController(), 0., [navigation_right, 2.])
    route = np.column_stack([np.arange(1, 7) * .5, np.zeros(6)])
    command = frame.route_command(route)
    np.testing.assert_allclose(command[:5], route[:5], rtol=0, atol=2e-7)
    _, metadata = frame.preview(command)
    assert abs(metadata["angle_final"]) < 1e-7
    assert metadata["desired_speed"] == pytest.approx(1., abs=1e-6)
    assert abs(metadata["angle_target"] - metadata["angle_last"]) <= .3
    assert command[-1, 1] * navigation_right > 0

def test_native_safety_forecast_replans_parallel_detour_at_each_tick():
    class Model:
        time_step = .05
        @staticmethod
        def forecast_ego_vehicle(location, heading, speed, control):
            v = float(np.asarray(speed).reshape(-1)[0])
            yaw = float(np.asarray(heading).reshape(-1)[0])
            steer, throttle, brake = control
            position = np.asarray(location) + np.array([np.cos(yaw), np.sin(yaw), 0.]) * v * .05
            return position, yaw + steer * .05, max(0., v + (throttle - brake) * .05)
    frame = UniADControllerFrame(PIDController(), 1., [3.5, 2.])
    route = np.column_stack([np.arange(-2., 20.), np.zeros(22)])
    before = frame.record()
    poses = frame.forecast(route, 1., Model())
    assert poses[-1, 0] > 2.8
    assert np.max(np.abs(poses[:, 1])) < 1e-5
    assert frame.record() == before

def test_finite_route_end_slows_without_degenerate_terminal_heading():
    route = np.array([[0., 0.], [2., 0.]])
    command, clamped = route_trajectory(route, 2.)
    assert clamped
    np.testing.assert_allclose(command[:, 0], np.arange(1, 7) / 3., atol=1e-7)
    assert np.all(np.linalg.norm(np.diff(command, axis=0), axis=1) > 0)

def test_already_executable_plan_needs_no_candidate_search(monkeypatch):
    frame = UniADControllerFrame(PIDController(), 2., [.2, 12.])
    plan = np.column_stack([np.arange(1, 7), np.zeros(6)]).astype(np.float32)
    calls = []
    preview = frame.preview
    def counted(command):
        calls.append(1)
        return preview(command)
    monkeypatch.setattr(frame, "preview", counted)
    np.testing.assert_array_equal(frame.route_command(plan), plan)
    assert len(calls) == 1


def test_teacher_retains_selected_speed_and_rechecks_consecutive_frames(monkeypatch):
    import src.onsite_common.teacher.v4.control_backend.shadow as module
    vehicle = SimpleNamespace(
        get_location=lambda: SimpleNamespace(x=0., y=0., z=0.),
        get_transform=lambda: SimpleNamespace(rotation=SimpleNamespace(yaw=0.)))
    agent = SimpleNamespace(
        initialized=True, step=1, _vehicle=vehicle, target_speed=5., ego_model=object(),
        _waypoint_planner=SimpleNamespace(route_index=0,
                                         route_points=np.array([[0., 0.], [100., 0.]])))
    adapter = object.__new__(module.TeacherV4ShadowAdapter)
    adapter._agent, adapter._last_frame = agent, None
    adapter._spec = SimpleNamespace(version="teacher_v4_multimodal")
    adapter._planning_config = SimpleNamespace(max_acceleration_mps2=2.5,
                                               max_deceleration_mps2=5.)
    adapter._command_speed = 2.
    agent._onsite_planning_config = adapter._planning_config
    frame = UniADControllerFrame(PIDController(), .5, [0., 100.])
    requested = []

    def forecast(route, speed, model, **kwargs):
        requested.append((speed, kwargs["initial_command_speed"]))
        return np.column_stack((np.linspace(0., speed, 31), np.zeros((31, 2))))

    monkeypatch.setattr(frame, "forecast", forecast)
    monkeypatch.setattr(module, "update_intent", lambda agent, inputs: None)
    monkeypatch.setattr(module, "execution_blocker", lambda agent, poses:
                        "collision" if poses[-1, 0] > 1.7 else None)
    result = adapter.step({}, 1., 20, frame)
    selected = adapter._command_speed
    assert 0 < selected <= 1.7 and result.control["throttle"] > 0
    assert frame.preview(result.trajectory_xy)[1]["desired_speed"] == pytest.approx(selected)
    first_count = len(requested)
    second = adapter.step({}, 1.05, 21, frame)
    assert requested[first_count] == pytest.approx((5., selected + 2.5 * .05))
    assert len(requested) > first_count
    assert adapter._command_speed > 0 and second.control["throttle"] > 0


def test_prediction_extension_preserves_live_control_sources_verbatim():
    import hashlib
    import inspect
    from pathlib import Path
    from src.onsite_uniad.collection.trajectory_control import execute_native
    expected = {
        "execute_native": "58a481d6c57f56035bae4e148278b385e6db5152979d2a32f517b2737441a59a",
        "preview": "08528f215e7ad3e5eaa59ae5f200e7044fdc72d76e19a4071c81fc4d3c3706e6",
        "select": "26679518a01d8d611bfc09728f4f4d241ad437e0d7fe30aaef7332904ff5b2cc",
        "commit": "33586b66f77f32d58fc3030a15e3fa6f3469f1ff666baf2d1668715224a8d46d",
        "record": "29f3310f990e56f252eddc355408519d4be9c84f23e1ab0c6df63f6efb662a31",
        "route_command": "ee9fff1d1ce3a9c67c8f4e7571421f7ce47fd204707a0637cdb334bd81ca775c",
        "__init__": "fb6986d4959158c4981f58a825dd7465b99f4739935395684a47de0ae4cf72f3",
    }
    for name, digest in expected.items():
        function = execute_native if name == "execute_native" else getattr(UniADControllerFrame, name)
        assert hashlib.sha256(inspect.getsource(function).encode()).hexdigest() == digest
    source = Path(inspect.getfile(PIDController))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "397881ba9dee58cee8f2daa30cb73483ce8c25e778261bf2f20559ab6d9ae891"


def test_default_native_forecast_matches_frozen_pre_extension_outputs():
    import hashlib
    from tests.test_teacher_v4_shadow import _PinnedModel
    expected = iter([
        "8874034280d30a1db50063f02bc31d470ef660bd2f551f339ad7304c5adac976",
        "8874034280d30a1db50063f02bc31d470ef660bd2f551f339ad7304c5adac976",
        "2cdf79146bfe17fe62b9a7cfc3a0ea6724e2d965d6b5c1cffb5570ca0a77ee49",
        "aca8014aa82ed5a36f9e88f30dc78d688bb5ea62e51712054a889b39f8571c47",
        "06653030bb5dfd94d5c8d2ef7192b1e7945f2b8ecc43eef5e678e6a52a808524",
        "3bd57f6745409fb0b3569013ab6aef310a42bb660d59e12d09bf524d2a5dc002",
    ])
    for speed, target, route in [(0., [0., 100.], [[0., 0.], [100., 0.]]),
                                  (2., [.2, 12.], [[0., 0.], [5., 1.], [20., 3.]]),
                                  (1., [-3.5, 2.], [[0., 0.], [20., 0.]])]:
        frame = UniADControllerFrame(PIDController(), speed, target)
        for cadence in (1, 2):
            poses = frame.forecast(route, 3., _PinnedModel(), replan_every=cadence)
            assert hashlib.sha256(poses.tobytes()).hexdigest() == next(expected)


def test_stopping_forecast_keeps_movement_prefix_and_incoming_pid():
    from tests.test_teacher_v4_shadow import _PinnedModel
    frame = UniADControllerFrame(PIDController(), .5, [.2, 30.])
    before = frame.record()
    route = np.array([[0., 0.], [100., 0.]])
    ordinary = frame.forecast(route, 1.5, _PinnedModel(), replan_every=2)
    extended = frame.forecast(route, 1.5, _PinnedModel(), replan_every=2,
                              steps=120, stop_after_steps=60)
    np.testing.assert_array_equal(ordinary, extended[:31])
    assert extended.shape == (61, 3)
    assert np.linalg.norm(extended[-1, :2] - extended[30, :2]) > 0
    assert np.max(np.linalg.norm(np.diff(extended[-6:, :2], axis=0), axis=1)) < 1e-4
    assert frame.record() == before


@pytest.mark.parametrize("stop_tick", [-1, 60, True, 1.5])
def test_stopping_forecast_rejects_invalid_stop_ticks(stop_tick):
    from tests.test_teacher_v4_shadow import _PinnedModel
    frame = UniADControllerFrame(PIDController(), 0., [0., 100.])
    with pytest.raises(ValueError, match="stop tick"):
        frame.forecast([[0., 0.], [100., 0.]], 1., _PinnedModel(), stop_after_steps=stop_tick)


def test_execution_safety_checks_entire_tail_with_global_actor_time(monkeypatch):
    import sys
    from src.onsite_common.teacher.v4.control_backend.planning import execution_blocker
    class Location:
        def __init__(self, x=0., y=0., z=0.):
            self.x, self.y, self.z = x, y, z
        def distance(self, other):
            return np.linalg.norm([self.x-other.x, self.y-other.y, self.z-other.z])
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(
        Location=Location, LaneType=SimpleNamespace(Parking="parking")))
    def actor(identity, x, velocity):
        loc = Location(x=x)
        box = SimpleNamespace(location=Location(), rotation=SimpleNamespace(yaw=0.),
                              extent=SimpleNamespace(x=1., y=.5, z=.5))
        return SimpleNamespace(id=identity, type_id="vehicle.test", bounding_box=box,
                               get_location=lambda: loc, get_velocity=lambda: Location(x=velocity),
                               get_transform=lambda: SimpleNamespace(location=loc, rotation=SimpleNamespace(yaw=0.)),
                               get_traffic_light=lambda: None)
    ego, incoming = actor(1, 0., 0.), actor(2, 60., -12.)
    world = SimpleNamespace(get_actors=lambda: [ego, incoming])
    world_map = SimpleNamespace(get_waypoint=lambda *args, **kwargs: object())
    agent = SimpleNamespace(_vehicle=ego, _world=world, world_map=world_map,
                            _waypoint_planner=SimpleNamespace(_onsite_route_signals=()),
                            config=SimpleNamespace(detection_radius=10.))
    poses = np.zeros((61, 3))
    assert execution_blocker(agent, poses[:31]) is None
    blocker = execution_blocker(agent, poses)
    assert blocker.startswith("collision actor=2")
    assert "forecast_seconds=4.90" in blocker
    world.get_actors = lambda: [ego]
    poses[:, 0] = np.minimum(np.arange(61) * .1, 4.)
    world_map.get_waypoint = lambda loc, **kw: object() if loc.x <= 3.5 else None
    assert execution_blocker(agent, poses[:31]) is None
    assert execution_blocker(agent, poses).startswith("offroad forecast_seconds=3.60")
    waypoint = SimpleNamespace(road_id=1, lane_id=1, lane_width=4., is_junction=True,
                               transform=SimpleNamespace(location=Location(x=4.),
                                                         rotation=SimpleNamespace(yaw=0.)))
    red = SimpleNamespace(id=9, get_state=lambda: SimpleNamespace(name="Red"),
                          get_stop_waypoints=lambda: [waypoint])
    world_map.get_waypoint = lambda *args, **kwargs: waypoint
    world.get_map = lambda: world_map
    ego.get_world = lambda: world
    ego.get_traffic_light = lambda: red
    poses[:, 0] = np.arange(61) * .1
    assert execution_blocker(agent, poses[:31]) is None
    assert execution_blocker(agent, poses) == "red_light"


@pytest.mark.parametrize("start,cap", [(.3, 5.), (1.5, 3.), (2., 1.)])
def test_ramp_first_control_matches_live_command_and_preserves_pid(start, cap):
    from tests.test_teacher_v4_shadow import _PinnedModel
    from src.onsite_common.teacher.v4.control_backend.planning import route_trajectory
    actions = []
    class Model(_PinnedModel):
        @staticmethod
        def forecast_ego_vehicle(location, heading, speed, action):
            actions.append(np.asarray(action).copy())
            return _PinnedModel.forecast_ego_vehicle(location, heading, speed, action)
    frame = UniADControllerFrame(PIDController(), .2, [.2, 30.])
    before = frame.record()
    route = np.array([[0., 0.], [30., .5]])
    plan = frame.route_command(route_trajectory(route, start)[0])
    live = frame.preview(plan)[0]
    frame.forecast(route, cap, Model(), initial_command_speed=start, acceleration=2.5, deceleration=5.)
    np.testing.assert_array_equal(actions[0], [live["steer"], live["throttle"], live["brake"]])
    assert frame.record() == before


@pytest.mark.parametrize("start,acceleration", [(None, 2.5), (.5, None), (-.1, 2.5), (.5, 0), (.5, float("nan"))])
def test_ramp_rejects_missing_or_invalid_parameters(start, acceleration):
    from tests.test_teacher_v4_shadow import _PinnedModel
    frame = UniADControllerFrame(PIDController(), 0., [0., 100.])
    with pytest.raises(ValueError, match="forecast ramp"):
        frame.forecast([[0., 0.], [100., 0.]], 5., _PinnedModel(),
                       initial_command_speed=start, acceleration=acceleration, deceleration=5.)


def test_execution_keeps_original_red_signal_while_native_light_is_unavailable(monkeypatch):
    import sys
    from src.onsite_common.teacher.takeover import SignalStopLine
    from src.onsite_common.teacher.v4.control_backend.planning import execution_blocker
    class Location:
        def __init__(self, x=0., y=0., z=0.):
            self.x, self.y, self.z = x, y, z
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(
        Location=Location, LaneType=SimpleNamespace(Parking="parking")))
    box = SimpleNamespace(location=Location(), rotation=SimpleNamespace(yaw=0.),
                          extent=SimpleNamespace(x=2., y=1., z=.5))
    location = Location(y=3.5)
    ego = SimpleNamespace(
        id=1, type_id="vehicle.ego", bounding_box=box, get_location=lambda: location,
        get_transform=lambda: SimpleNamespace(location=location, rotation=SimpleNamespace(yaw=0.)),
        get_traffic_light=lambda: None)
    light = SimpleNamespace(id=9, get_state=lambda: SimpleNamespace(name="Red"))
    gate = SignalStopLine(light, (5., 0.), (1., 0.), -1.75, 5.25)
    agent = SimpleNamespace(
        _vehicle=ego, _world=SimpleNamespace(get_actors=lambda: [ego]),
        world_map=SimpleNamespace(get_waypoint=lambda *args, **kwargs: object()),
        _onsite_detour_signal=(gate, 50))
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_signals
    stop = SimpleNamespace(road_id=7, lane_id=1, lane_width=3.5, is_junction=True,
                           transform=SimpleNamespace(location=Location(x=5.),
                                                     rotation=SimpleNamespace(yaw=0.)))
    light.get_stop_waypoints = lambda: [stop]
    base = np.column_stack((np.arange(101) * .1, np.zeros((101, 2))))
    planner = SimpleNamespace(original_route_points=base, route_waypoints=[stop] * len(base),
                              route_index=0, points_per_meter=10,
                              ego_vehicles_route_point_search_distance=40)
    initialize_route_signals(planner, SimpleNamespace(get_traffic_lights_from_waypoint=lambda *_: [light]))
    agent._waypoint_planner = planner
    poses = np.zeros((31, 3))
    poses[:, 0] = np.linspace(0., 4., 31)
    assert execution_blocker(agent, poses) == "red_light"
    light.get_state = lambda: SimpleNamespace(name="Green")
    assert execution_blocker(agent, poses) is None
