"""Offline contracts for the project-owned leaderboard Teacher shadow wrapper."""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.onsite_common.teacher.v4.control_backend.shadow import V4ShadowObservation
from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
from src.onsite_common.experiments.identity import RunIdentity, RunPaths
from src.onsite_common.experiments.seeds import build_seed_manifest, write_seed_manifest

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


@pytest.fixture
def wrapper(monkeypatch: pytest.MonkeyPatch):
    student_control = SimpleNamespace(steer=0.1, throttle=0.3, brake=0.0)

    class FakeUniadAgent:
        def __init__(self, host, port, debug=False):
            self.student_control = student_control
            self.student_calls = 0
            self.step = -1
            snapshot = lambda: SimpleNamespace(
                frame=20, timestamp=SimpleNamespace(elapsed_seconds=1.0))
            world = SimpleNamespace(get_snapshot=snapshot)
            pose = SimpleNamespace(
                location=SimpleNamespace(x=0.0, y=0.0),
                rotation=SimpleNamespace(yaw=0.0))
            velocity = SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.hero_actor = SimpleNamespace(
                get_world=lambda: world, get_transform=lambda: pose,
                get_velocity=lambda: velocity)
            self._sensor_records = []
            self.pidcontroller = PIDController()
            self.pid_metadata = {"speed": 0., "target": [0., 10.]}

        def set_global_plan(self, gps, world):
            self.student_plan = (gps, world)

        def setup(self, path):
            self.student_setup_path = path

        def run_step(self, inputs, timestamp):
            self.student_calls += 1
            self.step += 1
            self._sensor_records.append({"agent_step": self.step, "heavy_capture_index": 0})
            self.pid_metadata["plan"] = [[0.0, float(index)] for index in range(1, 7)]
            return self.student_control

        def destroy(self):
            self.student_destroyed = True

    official = types.ModuleType("uniad_b2d_trajectory_agent")
    official.CAMERA_IDS = CAMERAS
    official.UniadAgent = FakeUniadAgent
    timer = types.ModuleType("srunner.scenariomanager.timer")
    timer.GameTime = SimpleNamespace(
        get_frame=lambda: 20, get_time=lambda: 1.0,
        get_carla_time=lambda: 1.0)
    srunner = types.ModuleType("srunner")
    srunner.__path__ = []
    scenariomanager = types.ModuleType("srunner.scenariomanager")
    scenariomanager.__path__ = []
    for name, value in (
        ("uniad_b2d_trajectory_agent", official),
        ("srunner", srunner),
        ("srunner.scenariomanager", scenariomanager),
        ("srunner.scenariomanager.timer", timer),
    ):
        monkeypatch.setitem(sys.modules, name, value)
    from src.onsite_common.teacher import shadow_agent as shared_shadow
    monkeypatch.setattr(shared_shadow, "GameTime", timer.GameTime)
    name = "onsite_shadow_agent_test_module"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "src/onsite_uniad/collection/shadow_agent.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _inputs(frame: int = 20):
    return {name: (frame, object()) for name in (*CAMERAS, "IMU")}


def _observation(frame: int = 20) -> V4ShadowObservation:
    return V4ShadowObservation(
        world_frame=frame, timestamp=1.0,
        control={"steer": 0.0, "throttle": 0.2, "brake": 0.0},
        trajectory_xy=((1.0, 0.0),) * 6,
        sample_times_seconds=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
        coordinate_frame="carla_ego_x_forward_y_right",
        teacher_version="teacher_v4_multimodal",
        controller_input={"speed_mps": 0., "navigation_target_right_forward": [0., 10.],
                          "turn_errors": [0.] * 40, "speed_errors": [0.] * 40})


def test_dynamic_entrypoint_and_default_off_does_not_load_teacher(
        wrapper, monkeypatch: pytest.MonkeyPatch) -> None:
    assert wrapper.get_entry_point() == "UniADShadowAgent"
    assert getattr(wrapper, wrapper.get_entry_point()) is wrapper.UniADShadowAgent
    monkeypatch.delenv("ONSITE_TEACHER_SHADOW_MODE", raising=False)
    monkeypatch.delenv("ONSITE_SHADOW_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(wrapper, "resolve_teacher",
                        MagicMock(side_effect=AssertionError("Teacher must not load")))
    agent = wrapper.UniADShadowAgent("localhost", 2000)
    dense = [(1, 2), (3, 4)]
    agent.set_global_plan(["a", "b"], dense)
    agent.setup("student_config")
    assert agent._shadow_dense_route == tuple(dense)
    assert agent.run_step({}, 1.0) is agent.student_control
    assert agent.student_calls == 1
    agent.destroy()
    assert agent.student_destroyed


def test_runtime_contract_uses_same_experiment_seed_and_rejects_outside(
        wrapper, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path
    identity = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                                  "20260914T120000Z", "uniad", "shadow", 0,
                                  batch_id="stage1_smoke")
    paths = RunPaths.for_identity(root, identity)
    paths.reserve("0" * 64, "b2d_proxy")
    runtime = paths.active_dir
    manifest = runtime.parent / "manifest/seed_manifest.json"
    write_seed_manifest(manifest, build_seed_manifest(20260913, "6502", 0))
    monkeypatch.setenv("ONSITE_SHADOW_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("ONSITE_SEED_MANIFEST", str(manifest))
    monkeypatch.setenv("ONSITE_ROUTE_ID", "6502")
    monkeypatch.setenv("PDM_TUNING_PROFILE", "comfort_v1")
    config = wrapper.ShadowRuntimeConfig.from_environment(root)
    assert config.teacher_seed == build_seed_manifest(20260913, "6502")[
        "teacher_candidate_seed"]
    assert config.teacher_version == "teacher_v4_multimodal"
    alien = root / "run/old"
    alien.mkdir(parents=True)
    monkeypatch.setenv("ONSITE_SHADOW_RUNTIME_DIR", str(alien))
    with pytest.raises(ValueError, match="active experiment runtime"):
        wrapper.ShadowRuntimeConfig.from_environment(root)
    unclaimed = root / "experiments/stage1/b2d/unclaimed/RouteScenario_6502/id/runtime"
    unclaimed.mkdir(parents=True)
    monkeypatch.setenv("ONSITE_SHADOW_RUNTIME_DIR", str(unclaimed))
    with pytest.raises(FileNotFoundError, match="run claim"):
        wrapper.ShadowRuntimeConfig.from_environment(root)
    monkeypatch.setenv("ONSITE_SHADOW_RUNTIME_DIR", str(runtime))
    outside = root / "experiments/another/manifest/seed_manifest.json"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(manifest.read_bytes())
    monkeypatch.setenv("ONSITE_SEED_MANIFEST", str(outside))
    with pytest.raises(ValueError, match="same experiment"):
        wrapper.ShadowRuntimeConfig.from_environment(root)


def test_observe_setup_creates_one_sidecar_and_keeps_student_control(
        wrapper, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runtime = tmp_path / "experiments/stage1/b2d/6502/time__id/runtime"
    runtime.mkdir(parents=True)
    seed_manifest = write_seed_manifest(
        runtime / "seed_manifest.json", build_seed_manifest(20260913, "6502"))
    teacher_seed = json.loads(seed_manifest.read_text())["teacher_candidate_seed"]
    config = SimpleNamespace(root=tmp_path, runtime_dir=runtime,
                             seed_manifest=seed_manifest, teacher_seed=teacher_seed,
                             teacher_version="teacher_v4_multimodal",
                             takeover_mode="off")
    monkeypatch.setenv("ONSITE_TEACHER_SHADOW_MODE", "observe")
    monkeypatch.setenv("PDM_TUNING_PROFILE", "comfort_v1")
    monkeypatch.setattr(wrapper.ShadowRuntimeConfig, "from_environment",
                        lambda: config)
    monkeypatch.setattr(wrapper, "resolve_teacher",
                        lambda version, root: SimpleNamespace(
                            require=lambda capability: None,
                            shadow_agent_path=Path(wrapper.__file__).resolve(),
                            environment={"PDM_TUNING_PROFILE": "comfort_v1"},
                            control_backend_version="teacher_v4_multimodal",
                            version="teacher_v4_multimodal",
                            capabilities=SimpleNamespace(native_trajectories=False)))
    adapter = SimpleNamespace(step=MagicMock(return_value=_observation()))
    monkeypatch.setattr(wrapper, "_load_shadow_adapter",
                        lambda owner, config, spec: adapter)
    agent = wrapper.UniADShadowAgent("localhost", 2000)
    agent.set_global_plan(["a", "b"], [(1, 2), (3, 4)])
    agent.setup("student_config")
    inputs = _inputs()
    returned = agent.run_step(inputs, 1.0)
    assert returned is agent.student_control
    assert agent.student_calls == 1
    adapter.step.assert_called_once()
    assert adapter.step.call_args.args[0]["imu"] is inputs["IMU"]
    assert adapter.step.call_args.args[2] == 20
    agent.destroy()
    rows = [json.loads(line) for line in (
        runtime / "teacher_v4_multimodal_shadow_v1.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    application = json.loads((runtime / "teacher_seed_application.json").read_text())
    assert application["teacher_seed"] == teacher_seed
    assert application["rng_scope"] == "deterministic_teacher_no_random_sampling"
    assert rows[0]["world_frame"] == 20
    assert rows[0]["agent_step"] == 0
    assert rows[0]["carla_elapsed_second"] == 1.0
    assert rows[0]["control_authority"] == "student"
    assert rows[0]["teacher"]["trajectory_xy"] == [[1.0, 0.0]] * 6
    with pytest.raises(FileExistsError):
        agent2 = wrapper.UniADShadowAgent("localhost", 2000)
        agent2.set_global_plan(["a", "b"], [(1, 2), (3, 4)])
        agent2.setup("student_config")


def test_frame_mismatch_fails_before_student_or_teacher(
        wrapper, tmp_path: Path) -> None:
    agent = wrapper.UniADShadowAgent("localhost", 2000)
    agent._shadow_mode = "observe"
    agent._shadow_adapter = SimpleNamespace(step=MagicMock())
    agent._shadow_stream = io.StringIO()
    agent._shadow_last_frame = None
    agent._shadow_rows = 0
    inputs = _inputs()
    inputs["CAM_FRONT"] = (19, object())
    with pytest.raises(RuntimeError, match="sensor frame"):
        agent.run_step(inputs, 1.0)
    assert agent.student_calls == 0
    agent._shadow_adapter.step.assert_not_called()


def test_callback_game_time_keeps_distinct_carla_elapsed_time(
        wrapper, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    timer = sys.modules["srunner.scenariomanager.timer"].GameTime
    monkeypatch.setattr(timer, "get_carla_time", lambda: 4.0)
    snapshot = lambda: SimpleNamespace(
        frame=20, timestamp=SimpleNamespace(elapsed_seconds=4.0))
    agent = wrapper.UniADShadowAgent("localhost", 2000)
    agent.hero_actor.get_world = lambda: SimpleNamespace(get_snapshot=snapshot)
    agent._shadow_mode = "observe"
    agent._shadow_schema_version = "test"
    agent._shadow_stream = io.StringIO()
    observation = replace(_observation(), timestamp=4.0)
    agent._shadow_adapter = SimpleNamespace(step=MagicMock(return_value=observation))
    agent.run_step(_inputs(), 1.0)
    assert agent._shadow_adapter.step.call_args.args[1] == 4.0
    row = json.loads(agent._shadow_stream.getvalue())
    assert row["carla_elapsed_second"] == 4.0


def test_observe_uses_one_teacher_version_without_label_flags(wrapper) -> None:
    agent = wrapper.UniADShadowAgent("localhost", 2000)
    agent._shadow_mode = "observe"
    promoted = _observation().__dict__.copy()
    agent._shadow_adapter = SimpleNamespace(
        step=MagicMock(return_value=V4ShadowObservation(**promoted)))
    assert agent._shadow_adapter.step.return_value.teacher_version


@pytest.mark.parametrize("control", [dict(steer=0., throttle=0., brake=1.),
                                     dict(steer=.1, throttle=.4, brake=0.)])
def test_takeover_receives_exact_teacher_control_without_trajectory_proxy(wrapper, control):
    from dataclasses import replace
    observation = replace(_observation(), control=control)
    agent = wrapper.UniADShadowAgent("localhost", 2000)
    agent._shadow_mode = "observe"
    agent._teacher_version = "teacher_v4_multimodal"
    agent._shadow_schema_version = "test"
    agent._shadow_stream = io.StringIO()
    signal = object()
    agent._shadow_adapter = SimpleNamespace(
        step=MagicMock(return_value=observation), signal_stop_line=lambda: signal)
    step = MagicMock(return_value=SimpleNamespace(
        trigger=None, control_authority="student", event_id=None, active_until=None))
    agent._takeover = SimpleNamespace(step=step)
    assert agent.run_step(_inputs(), 1.) is agent.student_control
    assert step.call_args.kwargs["teacher_control"] is observation.control
    assert step.call_args.kwargs["bound_signal"] is signal
    assert "teacher_trajectory" not in step.call_args.kwargs
