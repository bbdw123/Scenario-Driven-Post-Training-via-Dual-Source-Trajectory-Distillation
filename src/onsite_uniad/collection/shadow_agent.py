"""Project-owned UniAD leaderboard agent with a version-closed read-only Teacher observation.

The official UniAD agent computes a Student command once. Teacher planning uses
the same current navigation inputs and incoming PID history. Control authority
selects which PID state advances; pure-Student execution is unchanged.
"""
from __future__ import annotations

import copy
from concurrent.futures import Future, ThreadPoolExecutor
import importlib
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, TextIO, Tuple

import numpy as np
import torch
from srunner.scenariomanager.timer import GameTime
from uniad_b2d_trajectory_agent import CAMERA_IDS, UniadAgent
from src.onsite_uniad.collection.supervision.agent import SupervisionMixin
from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame

from src.onsite_common.teacher.versions import (
    DEFAULT_TEACHER_VERSION, ROOT, TeacherRuntimeSpec, load_entrypoint,
    resolve_teacher,
)
from src.onsite_common.experiments.identity import RunPaths
from src.onsite_common.experiments.seeds import read_seed_manifest, teacher_rng_scope
from src.onsite_common.collection.observations.world_observer import CarlaWorldObserver

def _shadow_sidecar_name(version: str) -> str:
    return "{}_shadow_v1.jsonl".format(version)

def _shadow_schema_version(version: str) -> str:
    values = {
        "teacher_v4_multimodal": "teacher_v4_multimodal_shadow_observation_v2",
        "teacher_v5_pdm_lite": "teacher_v5_pdm_lite_shadow_observation_v1",
    }
    try:
        return values[version]
    except KeyError as exc:
        raise ValueError("unknown Teacher shadow schema namespace: {}".format(version)) from exc
WORLD_SIDECAR_NAME = "carla_world_observer_v1.jsonl"
_TIME_TOLERANCE = 1e-5
_TRAFFIC_DYNAMIC_KEYS = (
    "traffic_light_id", "state", "affects_ego_available", "affects_ego",
    "affects_ego_unavailable_reason")


def _json_compatible(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(child) for child in value]
    return value


def _compact_traffic_control(
    traffic: Mapping[str, Any],
    previous: Optional[Mapping[int, Mapping[str, Any]]],
) -> tuple[Mapping[str, Any], Mapping[int, Mapping[str, Any]]]:
    """Losslessly delta-encode per-frame state; geometry lives in traffic_static."""
    lights = traffic.get("lights")
    if not isinstance(lights, list):
        raise ValueError("traffic control requires an explicit lights list")
    current = {}
    for light in lights:
        if not isinstance(light, Mapping):
            raise ValueError("traffic light must be a mapping")
        if any(key not in light for key in _TRAFFIC_DYNAMIC_KEYS):
            raise ValueError("traffic light lacks dynamic state fields")
        dynamic = {key: light[key] for key in _TRAFFIC_DYNAMIC_KEYS}
        identity = int(dynamic["traffic_light_id"])
        if identity in current:
            raise ValueError("traffic light IDs must be unique")
        current[identity] = dynamic
    if previous is None:
        encoding = "snapshot"
        records = list(current.values())
    else:
        if set(previous) != set(current):
            raise ValueError("traffic light identity set changed during delta encoding")
        encoding = "delta"
        records = [record for identity, record in current.items()
                   if previous[identity] != record]
    return ({
        "world_frame": traffic.get("world_frame"),
        "encoding": encoding,
        "lights": records,
    }, current)


def get_entry_point() -> str:
    return "UniADShadowAgent"


@dataclass(frozen=True)
class ShadowRuntimeConfig:
    root: Path
    runtime_dir: Path
    seed_manifest: Path
    route_id: str
    teacher_seed: int
    teacher_version: str
    takeover_mode: str

    @classmethod
    def from_environment(cls, root: Path = ROOT) -> "ShadowRuntimeConfig":
        root = Path(root).resolve()
        runtime_text = os.environ.get("ONSITE_SHADOW_RUNTIME_DIR")
        manifest_text = os.environ.get("ONSITE_SEED_MANIFEST")
        route_id = os.environ.get("ONSITE_ROUTE_ID")
        teacher_version = os.environ.get(
            "ONSITE_TEACHER_SHADOW_VERSION", DEFAULT_TEACHER_VERSION)
        takeover_mode = os.environ.get("ONSITE_TAKEOVER_MODE", "off")
        if takeover_mode not in ("off", "teacher_2s"):
            raise ValueError("ONSITE_TAKEOVER_MODE must be off or teacher_2s")
        if not runtime_text or not manifest_text or not route_id:
            raise ValueError(
                "ONSITE_SHADOW_RUNTIME_DIR, ONSITE_SEED_MANIFEST and ONSITE_ROUTE_ID are required")
        runtime = Path(runtime_text)
        if not runtime.is_absolute() or not runtime.is_dir():
            raise ValueError("shadow runtime directory must already exist and be absolute")
        runtime = runtime.resolve()
        paths = RunPaths.from_active_dir(root, runtime)
        if paths.active_dir != runtime:
            raise ValueError("shadow runtime does not belong to its experiment claim")
        manifest = Path(manifest_text).resolve()
        try:
            manifest.relative_to(runtime.parent)
        except ValueError as exc:
            raise ValueError("seed manifest must belong to the same experiment") from exc
        seeds = read_seed_manifest(manifest, route_id=route_id)
        return cls(root, runtime, manifest, route_id,
                   int(seeds["teacher_candidate_seed"]), teacher_version,
                   takeover_mode)


def _world_stamp(world: Any) -> Tuple[int, float]:
    snapshot = world.get_snapshot()
    frame = int(snapshot.frame)
    elapsed = float(snapshot.timestamp.elapsed_seconds)
    if frame < 0 or not math.isfinite(elapsed):
        raise ValueError("CARLA world snapshot has invalid frame/time")
    return frame, elapsed


def _require_equal_stamp(observed: Tuple[int, float], expected: Tuple[int, float]) -> None:
    if observed[0] != expected[0] or abs(observed[1] - expected[1]) > _TIME_TOLERANCE:
        raise RuntimeError("Teacher shadow world frame/time changed during observation")


def _load_shadow_adapter(owner: "UniADShadowAgent",
                         config: ShadowRuntimeConfig,
                         spec: TeacherRuntimeSpec) -> Any:
    """Construct the selected version-closed Garage agent without changing student RNG."""
    upstream = (config.root /
                "third_party/carla_garage/Bench2Drive/leaderboard/team_code/autopilot.py").resolve()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    student_save_path = os.environ.pop("SAVE_PATH", None)
    adapter = None
    try:
        autopilot_module = importlib.import_module("autopilot")
        if Path(inspect.getfile(autopilot_module.AutoPilot)).resolve() != upstream:
            raise ValueError("selected Teacher imported a different Garage AutoPilot")
        if autopilot_module.SAVE_PATH is not None:
            raise ValueError("Garage AutoPilot was imported with SAVE_PATH enabled")
        loader_spec = importlib.util.spec_from_file_location(
            "onsite_{}".format(spec.version), spec.agent_path)
        if loader_spec is None or loader_spec.loader is None:
            raise ImportError("Teacher source cannot be loaded: {}".format(spec.agent_path))
        module = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(module)
        teacher_type = getattr(module, module.get_entry_point())
        if Path(inspect.getfile(teacher_type.run_step)).resolve() != spec.agent_path:
            raise ValueError("Teacher run_step source differs from pinned bundle")
        teacher = teacher_type(owner._carla_host, owner._carla_port, owner._carla_debug)
        teacher.set_global_plan(owner._shadow_plan_gps, owner._shadow_dense_route)
        # The official leaderboard base downsamples the plan but does not keep
        # Garage's required dense copy. Store the already supplied route once.
        teacher.org_dense_route_world_coord = owner._shadow_dense_route
        teacher.setup(spec.agent_config)
        if spec.shadow_adapter_entrypoint is None:
            raise RuntimeError("registered Teacher lacks shadow adapter entrypoint")
        adapter_type = load_entrypoint(spec.shadow_adapter_entrypoint)
        adapter = adapter_type(teacher, seed=config.teacher_seed, root=config.root)
    finally:
        if student_save_path is not None:
            os.environ["SAVE_PATH"] = student_save_path
        try:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
        except BaseException as error:
            if adapter is not None:
                try:
                    adapter.destroy()
                except BaseException as cleanup_error:
                    raise error from cleanup_error
            raise
    return adapter


class UniADShadowAgent(SupervisionMixin, UniadAgent):
    """Official UniAD control with a strict sidecar for the selected Teacher version."""

    def __init__(self, carla_host: str, carla_port: int, debug: bool = False) -> None:
        self._carla_host, self._carla_port, self._carla_debug = (
            carla_host, carla_port, debug)
        self._shadow_mode: Optional[str] = None
        self._teacher_version = DEFAULT_TEACHER_VERSION
        self._shadow_schema_version = _shadow_schema_version(DEFAULT_TEACHER_VERSION)
        self._shadow_adapter: Optional[Any] = None
        self._shadow_stream: Optional[TextIO] = None
        self._event_stream: Optional[TextIO] = None
        self._world_stream: Optional[TextIO] = None
        self._world_observer: Optional[CarlaWorldObserver] = None
        self._world_rows = 0
        self._traffic_dynamic_state: Optional[Mapping[int, Mapping[str, Any]]] = None
        self._takeover: Optional[Any] = None
        self._takeover_config: Optional[Any] = None
        self._shadow_runtime: Optional[ShadowRuntimeConfig] = None
        self._shadow_last_frame: Optional[int] = None
        self._shadow_rows = 0
        self._phase_samples: list[tuple[float, ...]] = []
        self._teacher_executor: Optional[ThreadPoolExecutor] = None
        self._teacher_future: Optional[Future] = None
        self._teacher_pending: Optional[Mapping[str, Any]] = None
        self._teacher_worker_started: Optional[float] = None
        super().__init__(carla_host, carla_port, debug)

    def set_global_plan(self, global_plan_gps: Any,
                        global_plan_world_coord: Any) -> None:
        self._shadow_plan_gps = tuple(global_plan_gps)
        self._shadow_dense_route = tuple(global_plan_world_coord)
        if not self._shadow_dense_route:
            raise ValueError("Teacher shadow requires a nonempty route")
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def setup(self, path_to_conf_file: str) -> None:
        mode = os.environ.get("ONSITE_TEACHER_SHADOW_MODE", "off")
        if mode not in ("off", "observe"):
            raise ValueError("ONSITE_TEACHER_SHADOW_MODE must be off or observe")
        self._shadow_mode = mode
        if mode == "off":
            super().setup(path_to_conf_file)
            return
        config = ShadowRuntimeConfig.from_environment()
        spec = resolve_teacher(config.teacher_version, root=config.root)
        if spec.shadow_agent_path != Path(__file__).resolve():
            raise RuntimeError("registered Teacher shadow wrapper differs from loaded file")
        for name, value in spec.environment.items():
            if os.environ.get(name) != value:
                raise ValueError("registered Teacher environment mismatch: {}".format(name))
        super().setup(path_to_conf_file)
        if not hasattr(self, "_shadow_dense_route"):
            raise RuntimeError("global plan must be provided before Teacher setup")
        try:
            self._shadow_adapter = _load_shadow_adapter(self, config, spec)
            sidecar = config.runtime_dir / _shadow_sidecar_name(spec.version)
            self._teacher_version = spec.version
            self._shadow_schema_version = _shadow_schema_version(spec.version)
            self._shadow_stream = sidecar.open("x", encoding="utf-8")
            application = config.runtime_dir / "teacher_seed_application.json"
            with application.open("x", encoding="utf-8") as stream:
                json.dump({
                    "schema_version": "teacher_seed_application_v1",
                    "seed_manifest_sha256": hashlib.sha256(config.seed_manifest.read_bytes()).hexdigest(),
                    "teacher_seed": config.teacher_seed,
                    "teacher_version": config.teacher_version,
                    "teacher_control_backend_version": spec.control_backend_version,
                    "rng_scope": teacher_rng_scope(config.teacher_version),
                    "application": "{} shadow adapter initialized".format(spec.version),
                }, stream, sort_keys=True, indent=2)
                stream.write("\n")
            if os.environ.get("ONSITE_COLLECT_SENSOR") == "1":
                self._world_stream = (config.runtime_dir / WORLD_SIDECAR_NAME).open(
                    "x", encoding="utf-8")
                self._event_stream = (config.runtime_dir / "event_timeline_v1.jsonl").open(
                    "x", encoding="utf-8")
            self._shadow_runtime = config
            self._teacher_executor = ThreadPoolExecutor(max_workers=1,
                                                        thread_name_prefix="teacher-shadow")
            if config.takeover_mode == "teacher_2s":
                self._takeover_config, self._takeover = spec.create_takeover()
            else:
                self._takeover_config = None
                self._takeover = None
            if self._takeover is not None:
                policy_path = config.runtime_dir / "takeover_policy_v1.json"
                with policy_path.open("x", encoding="utf-8") as stream:
                    json.dump({
                        "schema_version": "takeover_policy_v1",
                        "mode": "teacher_2s",
                        **asdict(self._takeover_config),
                    }, stream, sort_keys=True, indent=2)
                    stream.write("\n")
        except BaseException as error:
            try:
                self._close_teacher_resources()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    @staticmethod
    def _navigation_target_from_tick(tick_data: Mapping[str, Any]) -> np.ndarray:
        """Reproduce the official UniAD tick navigation target exactly."""
        compass = float(tick_data["compass"])
        if not math.isfinite(compass):
            compass = 0.0
        pos = np.asarray(tick_data["pos"], dtype=np.float64)
        near_node = np.asarray(tick_data["command_near_xy"], dtype=np.float64)
        if pos.shape != (2,) or near_node.shape != (2,) or not np.isfinite(pos).all() or not np.isfinite(near_node).all():
            raise RuntimeError("official tick navigation inputs must be finite XY pairs")
        can_bus_xy = np.asarray([pos[0], -pos[1]], dtype=np.float64)
        command_near_xy = np.asarray([near_node[0] - can_bus_xy[0],
                                      -near_node[1] - can_bus_xy[1]], dtype=np.float64)
        rotation = np.asarray([[math.cos(compass), -math.sin(compass)],
                              [math.sin(compass), math.cos(compass)]], dtype=np.float64)
        target = rotation @ command_near_xy
        if not np.isfinite(target).all():
            raise RuntimeError("official tick navigation target is nonfinite")
        return target

    def _teacher_task(self, payload: Mapping[str, Any]):
        started = time.perf_counter()
        try:
            observation = self._shadow_adapter.step(
                {"imu": payload["imu"]}, payload["timestamp"],
                payload["world_frame"], payload["controller"])
            return observation, time.perf_counter() - started, payload["controller"]
        except BaseException:
            # Future.result() on the main thread re-raises the original error.
            raise

    def _launch_teacher(self, tick_data: Mapping[str, Any]) -> None:
        if self._teacher_executor is None:
            raise RuntimeError("Teacher executor is not initialized")
        if self._teacher_future is not None:
            raise RuntimeError("previous Teacher worker was not joined")
        pending = self._teacher_pending
        if pending is None:
            raise RuntimeError("Teacher launch has no current frame context")
        speed = float(tick_data["speed"])
        target = self._navigation_target_from_tick(tick_data)
        incoming = pending["incoming_pid"]
        controller = UniADControllerFrame(incoming, speed, target)
        payload = {
            "imu": pending["imu"], "timestamp": float(pending["timestamp"]),
            "world_frame": int(pending["world_frame"]), "controller": controller,
            "student_speed": speed, "student_target": target,
        }
        self._teacher_worker_started = time.perf_counter()
        pending["tick_speed"] = speed
        pending["tick_target"] = target
        self._teacher_future = self._teacher_executor.submit(self._teacher_task, payload)

    def _await_teacher(self, expected_frame: int, expected_timestamp: float,
                       student_speed: float, student_target: Any):
        future = self._teacher_future
        pending = self._teacher_pending
        if future is None or pending is None:
            raise RuntimeError("Teacher worker was not launched by the current tick")
        try:
            observation, worker_elapsed, controller = future.result()
        except BaseException as error:
            # The failed task is finished. Join the parent thread before closing
            # its adapter-owned CPU children, then preserve the original error.
            try:
                self._close_teacher_resources()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        finally:
            self._teacher_future = None
            self._teacher_pending = None
            self._teacher_worker_started = None
        if observation.world_frame != expected_frame or abs(
                float(observation.timestamp) - expected_timestamp) > _TIME_TOLERANCE:
            raise RuntimeError("Teacher observation frame/time differs from Student")
        if abs(float(pending["tick_speed"]) - float(student_speed)) > _TIME_TOLERANCE:
            raise RuntimeError("Teacher/Student speed input parity mismatch")
        if not np.allclose(np.asarray(pending["tick_target"]), np.asarray(student_target),
                           rtol=0, atol=_TIME_TOLERANCE):
            raise RuntimeError("Teacher/Student navigation target parity mismatch")
        return observation, float(worker_elapsed), controller

    def tick(self, input_data: Mapping[str, Any]) -> Mapping[str, Any]:
        """Run the official tick once, then launch Teacher while Student infers."""
        tick_data = super().tick(input_data)
        if self._shadow_mode == "observe":
            self._launch_teacher(tick_data)
        return tick_data

    def _write_takeover_event(
        self, *, world_frame: int, timestamp: float, event_id: int, trigger: Any,
    ) -> None:
        if self._event_stream is None:
            return
        row = {
            "schema_version": "takeover_event_v1",
            "event_type": "teacher_takeover",
            "frame": int(world_frame),
            "carla_elapsed_seconds": float(timestamp),
            "event_id": int(event_id),
            "trigger_type": trigger.trigger_type,
            "trigger_details": dict(trigger.details),
            "duration_seconds": self._takeover_config.duration_seconds,
        }
        self._event_stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self._event_stream.flush()

    @staticmethod
    def _apply_teacher_control(reference: Any, observation: Any) -> Any:
        control = getattr(observation, "control", None)
        if not isinstance(control, Mapping):
            raise ValueError("Teacher observation lacks a control mapping")
        return type(reference)(
            steer=float(control["steer"]),
            throttle=float(control["throttle"]),
            brake=float(control["brake"]),
        )

    def _record_phase_timing(self, phases: tuple[float, ...]) -> None:
        self._phase_samples.append(phases)
        if len(self._phase_samples) < 100:
            return
        means = [sum(row[index] for row in self._phase_samples) / 100.0
                 for index in range(8)]
        print("ONSITE_SHADOW_PHASE_MEAN_100 "
              "student_s={:.3f} teacher_worker_s={:.3f} teacher_wait_s={:.3f} "
              "overlap_s={:.3f} world_s={:.3f} takeover_s={:.3f} "
              "sidecar_s={:.3f} total_s={:.3f}".format(
                  *means), flush=True)
        self._phase_samples.clear()

    def run_step(self, input_data: Mapping[str, Any], timestamp: float) -> Any:
        if self._shadow_mode == "off":
            return super().run_step(input_data, timestamp)
        if self._shadow_mode != "observe":
            raise RuntimeError("UniAD shadow wrapper setup was not completed")
        if self._shadow_adapter is None or self._shadow_stream is None:
            raise RuntimeError("selected Teacher shadow was not initialized")
        world_frame = GameTime.get_frame()
        recorded_time = GameTime.get_carla_time_for_frame(world_frame)
        if recorded_time is None or not math.isfinite(float(recorded_time)):
            raise RuntimeError("missing exact CARLA elapsed time for shadow world frame")
        if not math.isfinite(float(timestamp)) or abs(
                float(timestamp) - float(recorded_time)) > _TIME_TOLERANCE:
            raise RuntimeError("UniAD callback time differs from CARLA world frame")
        if self._shadow_last_frame is not None and world_frame <= self._shadow_last_frame:
            raise RuntimeError("selected Teacher shadow requires increasing world frames")
        sensors = (*CAMERA_IDS, "IMU")
        sensor_frames = {name: int(input_data[name][0]) for name in sensors}
        if any(frame != world_frame for frame in sensor_frames.values()):
            raise RuntimeError("UniAD sensor frame differs from CARLA world frame")
        world = self.hero_actor.get_world()
        before = _world_stamp(world)
        phase_start = time.perf_counter()
        incoming_pid = copy.deepcopy(self.pidcontroller)
        self._teacher_pending = {
            "incoming_pid": incoming_pid,
            "imu": input_data["IMU"],
            "timestamp": float(timestamp),
            "world_frame": int(world_frame),
        }
        try:
            # The overridden tick launches the persistent Teacher worker after
            # preprocessing and before the official Student model forward.
            student_control = super().run_step(input_data, timestamp)
        except BaseException:
            self._cancel_teacher_worker()
            self._teacher_pending = None
            raise
        _require_equal_stamp(_world_stamp(world), before)
        after_student = time.perf_counter()
        student_speed = float(self.pid_metadata["speed"])
        student_target = np.asarray(self.pid_metadata["target"], dtype=np.float64)
        if student_target.shape != (2,):
            self._cancel_teacher_worker()
            raise RuntimeError("Student PID metadata target must be a 2D navigation target")
        if abs(student_speed - float(self._teacher_pending["tick_speed"])) > _TIME_TOLERANCE:
            self._cancel_teacher_worker()
            raise RuntimeError("Student PID speed differs from official tick input")
        if not np.allclose(student_target, self._teacher_pending["tick_target"], rtol=0, atol=_TIME_TOLERANCE):
            self._cancel_teacher_worker()
            raise RuntimeError("Student PID navigation target differs from official tick input")
        teacher_started = self._teacher_worker_started
        observation, teacher_worker_elapsed, controller = self._await_teacher(
            world_frame, float(timestamp), student_speed, student_target)
        teacher_overlap = max(0.0, after_student - teacher_started) if teacher_started is not None else 0.0
        _require_equal_stamp(_world_stamp(world), before)
        after_teacher = time.perf_counter()

        observed = None
        if self._world_stream is not None:
            if self._world_observer is None:
                self._world_observer = CarlaWorldObserver(
                    world, self.hero_actor, route_plan=self._shadow_dense_route,
                    carla_version="0.9.15", route_id=self._shadow_runtime.route_id,
                    map_asset_root=(self._shadow_runtime.root /
                                    "data/raw/posttraining_v1"))
            observed = self._world_observer.observe(
                world_frame=world_frame,
                carla_elapsed_seconds=float(recorded_time))
            _require_equal_stamp(_world_stamp(world), before)
            if os.environ.get("ONSITE_REQUIRE_WORLD_CAPABILITIES") == "1" and (
                    observed.actor_state is None or observed.traffic_control is None
                    or observed.route_geometry is None or observed.map_reference is None):
                raise RuntimeError("required CARLA world capability missing at frame {}: {}".format(
                    world_frame, observed.unavailable))
            if observed.traffic_control is None:
                compact_traffic = None
                self._traffic_dynamic_state = None
            else:
                compact_traffic, self._traffic_dynamic_state = _compact_traffic_control(
                    observed.traffic_control, self._traffic_dynamic_state)
            world_row = {
                "schema_version": "carla_world_observation_v2",
                "agent_step": int(self.step),
                "world_frame": world_frame,
                "carla_elapsed_seconds": float(recorded_time),
                "actor_state": observed.actor_state,
                "traffic_control": compact_traffic,
                "traffic_static": (
                    observed.traffic_static if self._world_rows == 0 else None),
                "route_geometry": (observed.route_geometry if self._world_rows == 0 else None),
                "map_reference": (observed.map_reference if self._world_rows == 0 else None),
                "unavailable": observed.unavailable,
            }
            self._world_stream.write(json.dumps(
                _json_compatible(world_row), sort_keys=True, allow_nan=False) + "\n")
            self._world_rows += 1
            if self._world_rows % 20 == 0:
                self._world_stream.flush()
        after_world = time.perf_counter()

        decision = None
        if self._takeover is not None:
            decision = self._takeover.step(
                timestamp=float(recorded_time),
                ego_actor=self.hero_actor,
                student_plan=self.pid_metadata.get("plan"),
                student_control={
                    name: float(getattr(student_control, name))
                    for name in ("throttle", "brake")
                },
                teacher_control=observation.control,
                teacher_plan=observation.trajectory_xy,
                static_recovery_hold=getattr(observation, "static_recovery_hold", None),
                static_recovery_pending=getattr(observation, "static_recovery_pending", False),
                forced_motion_escape=getattr(observation, "forced_motion_escape", None),
                bound_signal=self._shadow_adapter.signal_stop_line(),
                actor_state=(observed.actor_state if observed is not None else None),
            )
            if decision.trigger is not None:
                self._write_takeover_event(
                    world_frame=world_frame, timestamp=float(recorded_time),
                    event_id=int(decision.event_id), trigger=decision.trigger)
        if decision is not None and decision.control_authority == "teacher":
            applied_control = self._apply_teacher_control(student_control, observation)
            self.pidcontroller = controller.commit()
        else:
            applied_control = student_control
        after_takeover = time.perf_counter()
        phase_end = time.perf_counter()

        teacher_payload = asdict(observation)
        if os.environ.get("ONSITE_CAPTURE_TEACHER_CANDIDATES", "0") == "1":
            bank = self._shadow_adapter.runtime_candidate_bank()
            diagnostics = dict(teacher_payload.get("planning_diagnostics") or {})
            diagnostics["runtime_candidate_bank"] = list(bank)
            diagnostics["runtime_candidate_bank_schema"] = "teacher_v4_runtime_candidate_bank_v1"
            diagnostics["runtime_candidate_bank_status"] = (
                "available" if bank else "empty"
            )
            if not bank:
                diagnostics["runtime_candidate_bank_reason"] = (
                    diagnostics.get("execution_blocker")
                    or "no_executable_teacher_candidate"
                )
            teacher_payload["planning_diagnostics"] = diagnostics
        row = {
            "schema_version": self._shadow_schema_version,
            "control_authority": (decision.control_authority if decision is not None
                                  else "student"),
            "world_frame": world_frame,
            "agent_step": int(self.step),
            "carla_elapsed_second": float(recorded_time),
            "sensor_frame_ids": sensor_frames,
            "student_control": {
                name: float(getattr(student_control, name))
                for name in ("steer", "throttle", "brake")
            },
            "applied_control": {
                name: float(getattr(applied_control, name))
                for name in ("steer", "throttle", "brake")
            },
            "takeover": ({
                "event_id": decision.event_id,
                "active_until": decision.active_until,
                "trigger_type": (decision.trigger.trigger_type
                                 if decision.trigger is not None else None),
                "trigger_details": (dict(decision.trigger.details)
                                    if decision.trigger is not None else None),
            } if decision is not None else None),
            "teacher": teacher_payload,
            "timing": {
                "teacher_worker_elapsed_seconds": teacher_worker_elapsed,
                "teacher_wait_after_student_seconds": max(0.0, after_teacher - after_student),
                "parallel_overlap_seconds": teacher_overlap,
                "total_elapsed_seconds": phase_end - phase_start,
            },
        }
        self._shadow_stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self._shadow_rows += 1
        if self._shadow_rows % 20 == 0:
            self._shadow_stream.flush()
        self._shadow_last_frame = world_frame
        self._record_phase_timing((
            after_student - phase_start,
            teacher_worker_elapsed,
            max(0.0, after_teacher - after_student),
            teacher_overlap,
            after_world - after_teacher,
            after_takeover - after_world,
            phase_end - after_takeover,
            phase_end - phase_start,
        ))
        return applied_control

    def _cancel_teacher_worker(self) -> None:
        future = self._teacher_future
        self._teacher_future = None
        self._teacher_pending = None
        self._teacher_worker_started = None
        if future is not None:
            future.cancel()
            # result() joins a running worker and propagates its exception to
            # the caller that already owns the original failure.
            try:
                future.result()
            except BaseException:
                pass

    def _close_teacher_resources(self) -> None:
        self._cancel_teacher_worker()
        if self._teacher_executor is not None:
            self._teacher_executor.shutdown(wait=True)
            self._teacher_executor = None
        adapter = self._shadow_adapter
        self._shadow_adapter = None
        try:
            if adapter is not None:
                adapter.destroy()
        finally:
            for stream_name in ("_event_stream", "_world_stream", "_shadow_stream"):
                stream = getattr(self, stream_name)
                if stream is not None:
                    stream.flush()
                    stream.close()
                    setattr(self, stream_name, None)

    def destroy(self) -> None:
        try:
            self._close_teacher_resources()
        finally:
            super().destroy()
