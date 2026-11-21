"""Capture the exact unique RGB sensor frames consumed by online model forwards.

The low-rate analysis stream remains independent. This module records forward IDs
and sensor frame IDs from the worker's own callback, then persists each consumed
camera/frame exactly once rather than inferring either from agent-step parity.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

from ...data_contract.raw.storage import write_parquet_zstd

CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)


def capture_model_inputs(
    stage: Path,
    metric_rows: Sequence[Mapping[str, Any]],
    sensor_records: Sequence[Mapping[str, Any]],
    sensor_root: Path,
    *,
    require_complete: bool,
) -> dict[str, Any]:
    """Copy each consumed unique JPEG once and write a strict forward map.

    An older 10 Hz sensor stream can be inspected without mutating its episode.
    A new production stream must cover every model forward or fails before raw
    finalization.
    """
    stage, sensor_root = Path(stage), Path(sensor_root).resolve()
    by_camera_frame: dict[tuple[str, int], Path] = {}
    for record in sensor_records:
        cameras = record.get("cameras")
        if not isinstance(cameras, Mapping) or set(cameras) != set(CAMERAS):
            raise ValueError("sensor record requires exactly six cameras")
        for camera in CAMERAS:
            item = cameras[camera]
            if not isinstance(item, Mapping):
                raise ValueError("sensor camera record must be a mapping")
            frame_id = item.get("frame_id")
            if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
                raise ValueError("sensor camera frame_id must be nonnegative integer")
            relative = item.get("path")
            if not isinstance(relative, str):
                raise ValueError("sensor camera path must be a string")
            source = (sensor_root / relative).resolve()
            try:
                source.relative_to(sensor_root)
            except ValueError as exc:
                raise ValueError("sensor camera path escapes sensor root") from exc
            if source.suffix.lower() != ".jpg" or not source.is_file():
                raise ValueError("recorded sensor JPEG is missing: {}".format(source))
            key = (camera, frame_id)
            old = by_camera_frame.setdefault(key, source)
            if old != source:
                raise ValueError("same camera/frame references two sensor files")
    refs: list[dict[str, Any]] = []
    copied: set[tuple[str, int]] = set()
    forward_history: list[int] = []
    missing: list[tuple[int, str, int]] = []
    for metric in metric_rows:
        if metric.get("model_forward") is not True:
            continue
        step = metric.get("agent_step")
        forward_id = metric.get("student_prediction_source_step")
        world_frame = metric.get("carla_world_frame")
        elapsed = metric.get("carla_elapsed_seconds")
        sensor_ids = metric.get("sensor_frame_ids")
        if (any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in (step, forward_id, world_frame))
                or step != forward_id or
                not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool)
                or not math.isfinite(float(elapsed))
                or not isinstance(sensor_ids, Mapping) or set(sensor_ids) != set(CAMERAS)):
            raise ValueError("model forward lacks explicit step/frame/sensor identity")
        if forward_history and forward_id <= forward_history[-1]:
            raise ValueError("model forward IDs must strictly increase")
        row = {
            "agent_step": step,
            "model_forward_id": forward_id,
            "carla_world_frame": world_frame,
            "carla_elapsed_seconds": float(elapsed),
        }
        for camera in CAMERAS:
            sensor_frame = sensor_ids[camera]
            if isinstance(sensor_frame, bool) or not isinstance(sensor_frame, int):
                raise ValueError("model forward sensor frame ID must be integer")
            row[camera.lower() + "_frame_id"] = sensor_frame
            if (camera, sensor_frame) not in by_camera_frame:
                missing.append((forward_id, camera, sensor_frame))
        forward_history.append(forward_id)
        # Online UniAD carries recursive temporal state. A native training
        # queue length does not bound the causal online history.
        row["history_forward_ids"] = list(forward_history)
        row["history_length"] = len(forward_history)
        row["history_complete"] = True
        refs.append(row)
    if not refs:
        if require_complete:
            raise ValueError("production model-input capture has no forward records")
        return {"forward_sensor_mapping_complete": False, "forward_count": 0,
                "unique_sensor_frames": 0, "reason": "model forward identity unavailable"}
    if missing:
        if require_complete:
            raise ValueError("model inputs missing {} consumed sensor frames; first={}".format(
                len(missing), missing[0]))
        return {"forward_sensor_mapping_complete": False, "forward_count": len(refs),
                "unique_sensor_frames": 0,
                "reason": "{} consumed sensor frames have no JPEG".format(len(missing))}
    # The independent 10 Hz heavy frame uses the sensor tap's exact JPEG bytes.
    # Reuse its inode for a consumed frame when the bytes are identical; both
    # paths remain inside the same immutable episode after finalization.
    heavy_by_frame: dict[tuple[str, int], Path] = {}
    for metric in metric_rows:
        step = metric.get("agent_step")
        sensor_ids = metric.get("sensor_frame_ids")
        if not isinstance(step, int) or not isinstance(sensor_ids, Mapping):
            continue
        for camera in CAMERAS:
            candidate = stage / "rgb" / "{:08d}".format(step) / (camera + ".jpg")
            frame_id = sensor_ids.get(camera)
            if candidate.is_file() and isinstance(frame_id, int):
                key = (camera, frame_id)
                previous = heavy_by_frame.setdefault(key, candidate)
                if previous != candidate and previous.read_bytes() != candidate.read_bytes():
                    raise ValueError("same sensor frame has differing heavy JPEG bytes")
    linked = 0
    for row in refs:
        for camera in CAMERAS:
            key = (camera, row[camera.lower() + "_frame_id"])
            if key in copied:
                continue
            source = by_camera_frame[key]
            with Image.open(source) as image:
                if image.format != "JPEG" or min(image.size) < 64:
                    raise ValueError("consumed sensor JPEG has invalid format/resolution")
                image.verify()
            target = stage / "rgb_sensor_frames" / camera / "{:08d}.jpg".format(key[1])
            target.parent.mkdir(parents=True, exist_ok=True)
            heavy = heavy_by_frame.get(key)
            if heavy is not None:
                if source.read_bytes() != heavy.read_bytes():
                    raise ValueError("heavy JPEG differs from exact model input")
                os.link(heavy, target)
                linked += 1
            else:
                shutil.copyfile(source, target)
            copied.add(key)
    write_parquet_zstd(refs, stage / "model_input_refs_v1.parquet")
    return {
        "forward_sensor_mapping_complete": True,
        "forward_count": len(refs),
        "unique_sensor_frames": len(copied),
        "same_episode_hardlinks": linked,
        "model_input_refs_sha256": hashlib.sha256(
            (stage / "model_input_refs_v1.parquet").read_bytes()).hexdigest(),
    }
