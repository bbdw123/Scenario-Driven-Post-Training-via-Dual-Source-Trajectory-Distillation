"""Strict frame-aligned executed Teacher commands and controller inputs."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SHADOW_SCHEMA_VERSION = "teacher_v5_pdm_lite_shadow_observation_v1"
SHADOW_TEACHER_VERSION = "teacher_v5_pdm_lite"
_TIME_TOLERANCE_SECONDS = 1e-5
_SENSOR_IDS = frozenset(("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                         "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "IMU"))


class TeacherShadowUnavailable(RuntimeError):
    """A verified, independently produced live Teacher proposal is unavailable."""


def require_verified_live_shadow(stream: Optional[Path]) -> None:
    """Require the selected version sidecar; calibration is not a runtime gate."""
    if stream is None:
        raise TeacherShadowUnavailable(
            "production episode requires a Teacher v5 shadow stream")
    source = Path(stream)
    if not source.is_file():
        raise FileNotFoundError("Teacher v5 shadow stream is missing: {}".format(source))


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError("{} must be numeric".format(label))
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be numeric".format(label)) from exc
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(label))
    return result


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("{} must be a nonnegative integer".format(label))
    return value


def _control(value: Any, label: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError("{} must be an object".format(label))
    result = {name: _finite_number(value.get(name), label + "." + name)
              for name in ("steer", "throttle", "brake")}
    if not -1 <= result["steer"] <= 1 or any(
            not 0 <= result[name] <= 1 for name in ("throttle", "brake")):
        raise ValueError("{} control is outside CARLA bounds".format(label))
    return result


def validate_controller_input(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
            "speed_mps", "navigation_target_right_forward", "turn_errors", "speed_errors"}:
        raise ValueError("missing exact controller inputs/history")
    result = {"speed_mps": _finite_number(value["speed_mps"], "controller speed")}
    for key, count in (("navigation_target_right_forward", 2),
                       ("turn_errors", 40), ("speed_errors", 40)):
        array = value[key]
        if not isinstance(array, (list, tuple)) or len(array) != count:
            raise ValueError("invalid controller " + key)
        result[key] = [_finite_number(v, key) for v in array]
    return result


def _flatten_v5_row(record: Mapping[str, Any]) -> dict[str, Any]:
    if record.get("schema_version") != SHADOW_SCHEMA_VERSION:
        raise ValueError("unsupported Teacher v5 shadow schema_version")
    authority = record.get("control_authority")
    if authority not in ("student", "teacher"):
        raise ValueError("Teacher shadow control authority must be student or teacher")
    world_frame = _integer(record.get("world_frame"), "world_frame")
    agent_step = _integer(record.get("agent_step"), "agent_step")
    elapsed = _finite_number(record.get("carla_elapsed_second"), "carla_elapsed_second")
    sensors = record.get("sensor_frame_ids")
    if not isinstance(sensors, Mapping) or frozenset(sensors) != _SENSOR_IDS:
        raise ValueError("Teacher v5 sidecar requires seven exact sensor frame IDs")
    if any(_integer(value, "sensor_frame_id") != world_frame for value in sensors.values()):
        raise ValueError("Teacher v5 sensor/world frame mismatch")
    teacher = record.get("teacher")
    if not isinstance(teacher, Mapping):
        raise ValueError("Teacher v5 sidecar lacks teacher observation")
    if teacher.get("teacher_version") != SHADOW_TEACHER_VERSION:
        raise ValueError("Teacher shadow selected-version mismatch")
    controller = validate_controller_input(teacher.get("controller_input"))
    if teacher.get("coordinate_frame") != "carla_ego_x_forward_y_right":
        raise ValueError("Teacher v5 shadow coordinate frame mismatch")
    if _integer(teacher.get("world_frame"), "teacher.world_frame") != world_frame or abs(
            _finite_number(teacher.get("timestamp"), "teacher.timestamp") - elapsed
    ) > _TIME_TOLERANCE_SECONDS:
        raise ValueError("Teacher v5 observation world frame/time mismatch")
    times = teacher.get("sample_times_seconds")
    if not isinstance(times, list) or len(times) != 6 or any(
            abs(_finite_number(value, "sample_time") - 0.5 * (index + 1)) > 1e-6
            for index, value in enumerate(times)):
        raise ValueError("Teacher v5 shadow requires six 0.5 s horizon samples")
    trajectory = teacher.get("trajectory_xy")
    if not isinstance(trajectory, list) or len(trajectory) != 6 or any(
            not isinstance(point, list) or len(point) != 2 for point in trajectory):
        raise ValueError("Teacher v5 derived trajectory must be 6x2")
    student_control = _control(record.get("student_control"), "student_control")
    teacher_control = _control(teacher.get("control"), "teacher.control")
    applied = _control(record.get("applied_control"), "applied_control")
    expected = teacher_control if authority == "teacher" else student_control
    if any(abs(applied[name] - expected[name]) > 1e-7 for name in expected):
        raise ValueError("applied control disagrees with actual authority")
    return {
        "schema_version": SHADOW_SCHEMA_VERSION,
        "world_frame": world_frame,
        "agent_step": agent_step,
        "carla_elapsed_seconds": elapsed,
        "control_authority": authority,
        "sensor_frame_ids": {name: world_frame for name in sorted(_SENSOR_IDS)},
        "teacher_version": SHADOW_TEACHER_VERSION,
        "controller_input": controller,
        "coordinate_frame": "carla_ego_x_forward_y_right",
        "student_steer": student_control["steer"],
        "student_throttle": student_control["throttle"],
        "student_brake": student_control["brake"],
        "teacher_steer": teacher_control["steer"],
        "teacher_throttle": teacher_control["throttle"],
        "teacher_brake": teacher_control["brake"],
        "sample_times_seconds": [float(value) for value in times],
        "trajectory_xy": [[_finite_number(value, "trajectory_xy")
                                    for value in point] for point in trajectory],
    }


def read_v5_shadow_stream(path: Optional[Path]) -> list[dict[str, Any]]:
    if path is None:
        raise TeacherShadowUnavailable(
            "live v5 shadow collection requires teacher_v5_pdm_lite_shadow_v1.jsonl")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError("Teacher v5 shadow sidecar missing: {}".format(source))
    rows = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid Teacher v5 JSONL at {}:{}".format(
                    source, line_number)) from exc
            if not isinstance(record, Mapping):
                raise ValueError("Teacher v5 sidecar record must be an object")
            row = _flatten_v5_row(record)
            if rows and (row["world_frame"] <= rows[-1]["world_frame"] or
                         row["agent_step"] <= rows[-1]["agent_step"] or
                         row["carla_elapsed_seconds"] <= rows[-1]["carla_elapsed_seconds"]):
                raise ValueError("Teacher v5 sidecar frames/steps/time must increase")
            rows.append(row)
    if not rows:
        raise ValueError("Teacher v5 shadow sidecar is empty: {}".format(source))
    return rows


def join_v5_shadow_to_metric(
    shadow_rows: Sequence[Mapping[str, Any]],
    metric_rows: Sequence[Mapping[str, Any]],
) -> dict[int, Mapping[str, Any]]:
    """Require one v5 row per metric world frame, with exact step and time."""
    by_world = {int(row["world_frame"]): row for row in shadow_rows}
    if len(by_world) != len(shadow_rows):
        raise ValueError("Teacher v5 sidecar has duplicate world frames")
    if len(metric_rows) != len(shadow_rows):
        raise ValueError("Teacher v5 sidecar/metric frame count mismatch")
    seen = set()
    for record in metric_rows:
        frame = record.get("carla_world_frame", record.get("world_frame"))
        world_frame = _integer(frame, "metric.carla_world_frame")
        if world_frame in seen or world_frame not in by_world:
            raise ValueError("Teacher v5 sidecar/metric world-frame mismatch")
        seen.add(world_frame)
        row = by_world[world_frame]
        if _integer(record.get("agent_step"), "metric.agent_step") != row["agent_step"]:
            raise ValueError("Teacher v5 sidecar/metric agent_step mismatch")
        if abs(_finite_number(record.get("carla_elapsed_seconds"),
                              "metric.carla_elapsed_seconds") -
               row["carla_elapsed_seconds"]) > _TIME_TOLERANCE_SECONDS:
            raise ValueError("Teacher v5 sidecar/metric CARLA elapsed time mismatch")
        metric_sensors = record.get("sensor_frame_ids", record.get("sensor_frames"))
        if metric_sensors is not None:
            if not isinstance(metric_sensors, Mapping):
                raise ValueError("metric sensor_frame_ids must be an object")
            if any(_integer(value, "metric.sensor_frame_id") != world_frame
                   for name, value in metric_sensors.items() if name in _SENSOR_IDS):
                raise ValueError("Teacher v5 sidecar/metric sensor-frame mismatch")
    return by_world
