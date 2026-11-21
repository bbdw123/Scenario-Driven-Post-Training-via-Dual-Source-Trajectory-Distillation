"""Fail-closed audit of six-camera frame alignment in one real raw episode."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image

from .sensor_retention import MARKER_NAME, retire_sensor_payloads, verified_retired_payloads

CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)


def _read_frames(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    frames = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip()]
    if any(not isinstance(frame, dict) for frame in frames):
        raise ValueError("sensor frame stream must contain JSON objects: {}".format(path))
    return frames


def _decode_images(stream: Path, frames: list[dict[str, Any]],
                   reasons: list[str], retired: dict[str, Path]) -> tuple[int, int]:
    image_count = 0
    placeholder_count = 0
    root = stream.resolve()
    for frame in frames:
        cameras = frame.get("cameras", {})
        if not isinstance(cameras, dict):
            reasons.append("invalid cameras mapping")
            continue
        for item in cameras.values():
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                reasons.append("invalid camera path")
                continue
            source = (stream / item["path"]).resolve()
            if root not in source.parents:
                reasons.append("camera path escapes sensor stream: {}".format(source))
                continue
            image = retired.get(item["path"], source)
            image_count += 1
            if not image.is_file():
                reasons.append("missing: {}".format(image))
                continue
            try:
                with Image.open(image) as content:
                    width, height = content.size
                    content.verify()
                if width <= 1 or height <= 1:
                    placeholder_count += 1
                if width < 64 or height < 64:
                    reasons.append("small: {}".format(image))
            except (OSError, ValueError) as exc:
                reasons.append("decode: {}: {}".format(image, exc))
    return image_count, placeholder_count


def _raw_rgb_complete(episode: Path) -> bool:
    rgb = episode / "rgb"
    if not rgb.is_dir():
        return False
    frames = sorted(path for path in rgb.iterdir() if path.is_dir())
    expected = {camera + ".jpg" for camera in CAMERAS}
    return bool(frames) and all({path.name for path in frame.glob("*.jpg")} == expected
                                for frame in frames)


def audit_episode(episode: Path, sensor_stream: Path) -> dict[str, Any]:
    frames = _read_frames(sensor_stream / "frames_v1.jsonl")
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    if metadata.get("control_authority") == "teacher_takeover":
        # Audit the dataset selection. Non-takeover source frames are not
        # training samples and are discarded after complete raw verification.
        from .sensor_retention import _forward_keys
        selected = _forward_keys(episode)
        frames = [frame for frame in frames
                  if any((camera, item.get("frame_id")) in selected
                         for camera, item in frame.get("cameras", {}).items())]
    reasons: list[str] = []
    checks = {
        "calibration_present": (sensor_stream / "calibration_v1.json").is_file(),
        "sensor_stream_present": (sensor_stream / "frames_v1.jsonl").is_file(),
    }
    try:
        world_ids = [int(frame["carla_frame_id"]) for frame in frames]
        elapsed = [float(frame["carla_elapsed_seconds"]) for frame in frames]
    except (KeyError, TypeError, ValueError) as exc:
        reasons.append("invalid frame identity or timestamp: {}".format(exc))
        world_ids, elapsed = [], []
    checks["six_camera_streams_present"] = bool(frames) and all(
        isinstance(frame.get("cameras"), dict) and
        set(frame["cameras"]) == set(CAMERAS) for frame in frames)
    checks["frame_id_monotonic"] = bool(world_ids) and all(
        following > preceding for preceding, following in zip(world_ids, world_ids[1:]))
    checks["elapsed_time_monotonic"] = bool(elapsed) and all(
        math.isfinite(value) and value >= 0 for value in elapsed) and all(
        following >= preceding for preceding, following in zip(elapsed, elapsed[1:]))
    try:
        checks["camera_canonical_mapping_valid"] = bool(frames) and all(
            int(camera["frame_id"]) == int(frame["carla_frame_id"])
            for frame in frames for camera in frame["cameras"].values())
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        reasons.append("invalid camera frame mapping: {}".format(exc))
        checks["camera_canonical_mapping_valid"] = False
    marker_present = (sensor_stream / MARKER_NAME).is_file()
    try:
        retired = verified_retired_payloads(episode, sensor_stream)
        checks["retirement_marker_valid"] = True
    except (ValueError, OSError) as exc:
        reasons.append("invalid explicit retirement marker: {}".format(exc))
        checks["retirement_marker_valid"] = False
        retired = {}
    # An invalid marker must never cause a silent return to source JPEG paths.
    if marker_present and not checks["retirement_marker_valid"]:
        image_count, placeholder_count = 0, 0
    else:
        image_count, placeholder_count = _decode_images(sensor_stream, frames, reasons, retired)
    checks["placeholder_count_zero"] = placeholder_count == 0
    checks["required_payload_files_present"] = not any(
        reason.startswith("missing:") for reason in reasons) and image_count == 6 * len(frames)
    checks["all_payloads_decode"] = not any(
        reason.startswith("decode:") for reason in reasons)
    checks["nontrivial_resolution"] = not any(
        reason.startswith("small:") for reason in reasons) and image_count > 0
    checks["raw_episode_six_camera_frames"] = _raw_rgb_complete(episode)
    checks["raw_episode_immutable_manifest"] = (
        (episode / "manifest.json").is_file() and (episode / "episode.json").is_file())
    passed = all(checks.values()) and not reasons
    return {
        "schema_version": "real_sensor_episode_audit_v1",
        "status": "PASS" if passed else "FAIL",
        "sensor_integrity_status": "PASS" if passed else "FAIL",
        "episode": str(episode),
        "sensor_stream": str(sensor_stream),
        "checks": checks,
        "placeholder_count": placeholder_count,
        "record_count": len(frames),
        "image_count": image_count,
        "retired_source_jpeg_count": len(retired),
        "reasons": reasons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--sensor-stream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retire-sensors", action="store_true",
                        help="verified resumable retirement of RGB/depth source images after raw verification")
    args = parser.parse_args()
    if args.retire_sensors:
        try:
            result = retire_sensor_payloads(args.episode, args.sensor_stream)
        except (ValueError, OSError) as exc:
            result = {"schema_version": "sensor_retirement_v1", "status": "FAIL",
                      "episode": str(args.episode), "sensor_stream": str(args.sensor_stream),
                      "error": "{}: {}".format(type(exc).__name__, exc)}
    else:
        result = audit_episode(args.episode, args.sensor_stream)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
