"""Retire experiment RGB/depth after verifying the finalized raw selection.

The manifest remains authoritative. A takeover episode discards source images
outside its recorded selection; other capture modes retain unmatched sources.
A journal makes interrupted retirement verifiable and resumable.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import pyarrow.parquet as pq

from ..data_contract.raw.episode import sha256_file, validate_episode_manifest
from .observations.model_inputs import CAMERAS

MARKER_NAME = "sensor_retirement_v1.json"


def _sensor_path(sensor_stream: Path, relative: str) -> Path:
    name = Path(relative)
    rgb = (len(name.parts) == 3 and name.parts[0] == "rgb"
           and name.parts[1] in CAMERAS and name.suffix == ".jpg")
    depth = (len(name.parts) == 4
             and name.parts[:2] == ("supervision_v1", "depth_sensor_frames")
             and name.parts[2] in CAMERAS and name.suffix == ".png")
    if name.is_absolute() or ".." in name.parts or not (rgb or depth):
        raise ValueError("invalid recorded sensor payload path: {}".format(relative))
    path = sensor_stream / name
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("sensor payload path must not contain symlinks")
    try:
        path.resolve().relative_to(sensor_stream.resolve())
    except ValueError as exc:
        raise ValueError("sensor payload escapes sensor stream") from exc
    return path

def _frame_sources(sensor_stream: Path) -> dict[tuple[str, int], str]:
    frames_path = sensor_stream / "frames_v1.jsonl"
    if not frames_path.is_file():
        raise ValueError("sensor frame index missing: {}".format(frames_path))
    sources: dict[tuple[str, int], str] = {}
    used_paths: set[str] = set()
    for line in frames_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        frame = json.loads(line)
        cameras = frame.get("cameras") if isinstance(frame, Mapping) else None
        if not isinstance(cameras, Mapping) or set(cameras) != set(CAMERAS):
            raise ValueError("sensor frame must contain exactly six cameras")
        for camera in CAMERAS:
            item = cameras[camera]
            if not isinstance(item, Mapping):
                raise ValueError("sensor camera record must be a mapping")
            frame_id, relative = item.get("frame_id"), item.get("path")
            if (isinstance(frame_id, bool) or not isinstance(frame_id, int)
                    or frame_id < 0 or not isinstance(relative, str)):
                raise ValueError("invalid sensor camera frame/path identity")
            _sensor_path(sensor_stream, relative)
            key = (camera, frame_id)
            if key in sources and sources[key] != relative:
                raise ValueError("camera/frame references conflicting sensor JPEGs")
            if relative in used_paths and sources.get(key) != relative:
                raise ValueError("sensor JPEG path reused for another camera/frame")
            sources[key] = relative
            used_paths.add(relative)
    if not sources:
        raise ValueError("sensor frame index is empty")
    return sources


def _forward_keys(episode: Path) -> set[tuple[str, int]]:
    refs_path = episode / "model_input_refs_v1.parquet"
    if not refs_path.is_file():
        raise ValueError("raw episode lacks exact model forward references")
    rows = pq.read_table(refs_path).to_pylist()
    if not rows:
        raise ValueError("raw model forward references are empty")
    keys: set[tuple[str, int]] = set()
    history: list[int] = []
    for row in rows:
        forward_id = row.get("model_forward_id")
        if (isinstance(forward_id, bool) or not isinstance(forward_id, int)
                or (history and forward_id <= history[-1])):
            raise ValueError("raw forward IDs are not strictly increasing")
        history.append(forward_id)
        if (row.get("history_complete") is not True
                or row.get("history_forward_ids") != history):
            raise ValueError("raw forward history is incomplete")
        for camera in CAMERAS:
            frame_id = row.get(camera.lower() + "_frame_id")
            if (isinstance(frame_id, bool) or not isinstance(frame_id, int)
                    or frame_id < 0):
                raise ValueError("raw forward has invalid six-camera frame ID")
            keys.add((camera, frame_id))
    return keys


def _depth_sources(sensor_stream: Path) -> dict[tuple[str, int], str]:
    index = sensor_stream / "supervision_v1/frames.jsonl"
    if not index.is_file():
        return {}
    sources: dict[tuple[str, int], str] = {}
    with index.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            frame_id, paths = row.get("frame_id"), row.get("depth_paths")
            if (isinstance(frame_id, bool) or not isinstance(frame_id, int)
                    or frame_id < 0 or not isinstance(paths, dict)
                    or set(paths) != set(CAMERAS)):
                raise ValueError("depth index requires exact frame and six cameras")
            for camera, relative in paths.items():
                expected = "depth_sensor_frames/{}/{:08d}.png".format(camera, frame_id)
                if relative != expected or (camera, frame_id) in sources:
                    raise ValueError("conflicting depth frame/path identity")
                source = "supervision_v1/" + relative
                _sensor_path(sensor_stream, source)
                sources[(camera, frame_id)] = source
    return sources


def _verified_plan(episode: Path, sensor_stream: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    episode, sensor_stream = episode.resolve(strict=True), sensor_stream.resolve(strict=True)
    manifest = validate_episode_manifest(episode)
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    manifest_files = {item["file"]: item["sha256"] for item in manifest["files"]}
    sources = _frame_sources(sensor_stream)
    keys = _forward_keys(episode)
    if not keys.issubset(sources):
        raise ValueError("raw forward references lack exact source sensor frames")
    selected = {sources[key]: "rgb_sensor_frames/{}/{:08d}.jpg".format(*key)
                for key in keys}
    depth_sources = _depth_sources(sensor_stream)
    for key, source in depth_sources.items():
        raw = "depth_sensor_frames/{}/{:08d}.png".format(*key)
        if raw in manifest_files:
            selected[source] = raw
    raw_depth = {name for name in manifest_files if name.startswith("depth_sensor_frames/")}
    if raw_depth != {name for name in selected.values() if name.startswith("depth_sensor_frames/")}:
        raise ValueError("raw depth frames lack exact source index entries")
    takeover = metadata.get("control_authority") == "teacher_takeover"
    if takeover:
        source_root = metadata.get("runtime", {}).get("sensor_stream")
        if not isinstance(source_root, str) or Path(source_root).resolve() != sensor_stream:
            raise ValueError("takeover source belongs to a different experiment")
        if not raw_depth or not keys.issubset(depth_sources):
            raise ValueError("takeover retirement requires recorded RGB and depth selection")
        if any("depth_sensor_frames/{}/{:08d}.png".format(*key) not in raw_depth for key in keys):
            raise ValueError("takeover raw lacks selected depth frames")
    all_sources = set(sources.values()) | set(depth_sources.values())
    paths = all_sources if takeover else set(selected)
    entries: list[dict[str, Any]] = []
    resolved: dict[str, Path] = {}
    for relative in sorted(paths):
        raw = selected.get(relative)
        recorded_sha = manifest_files.get(raw) if raw is not None else None
        if raw is not None:
            if not isinstance(recorded_sha, str):
                raise ValueError("raw manifest lacks consumed payload: {}".format(raw))
            resolved[relative] = episode / raw
        entries.append({"source": relative, "raw": raw, "sha256": recorded_sha})
    marker = {
        "schema_version": "sensor_retirement_v1",
        "episode_id": manifest["episode_id"],
        "integrity_basis": "finalized_raw_rgb_depth_selection",
        "raw_manifest_sha256": sha256_file(episode / "manifest.json"),
        "source_frames_sha256": sha256_file(sensor_stream / "frames_v1.jsonl"),
        "source_depth_index_sha256": (sha256_file(sensor_stream / "supervision_v1/frames.jsonl")
                                      if depth_sources else None),
        "retired_payload_count": len(entries),
        "retained_source_payload_count": len(all_sources - paths),
        "entries": entries,
    }
    return marker, resolved

def verified_retired_payloads(episode: Path, sensor_stream: Path) -> dict[str, Path]:
    """Resolve only explicitly retired payloads; reject a stale/tampered marker."""
    marker_path = Path(sensor_stream) / MARKER_NAME
    if marker_path.is_symlink():
        raise ValueError("sensor retirement marker must be a regular local file")
    if not marker_path.is_file():
        return {}
    expected, resolved = _verified_plan(Path(episode), Path(sensor_stream))
    recorded = json.loads(marker_path.read_text(encoding="utf-8"))
    if recorded != expected:
        raise ValueError("sensor retirement marker does not match raw/source evidence")
    recorded_sha = {item["source"]: item["sha256"] for item in expected["entries"]}
    for relative in resolved:
        source = _sensor_path(Path(sensor_stream).resolve(), relative)
        if source.is_file() and sha256_file(source) != recorded_sha[relative]:
            raise ValueError("retired source JPEG changed after verification: {}".format(source))
    return {name: path for name, path in resolved.items() if name.startswith("rgb/")}


def retire_sensor_payloads(episode: Path, sensor_stream: Path) -> dict[str, Any]:
    """Retire source images after validating raw and the explicit selection.

    The marker is a recoverable transaction journal: if unlinking is interrupted,
    another call with the same inputs finishes it after re-verification.
    """
    episode, sensor_stream = Path(episode).resolve(strict=True), Path(sensor_stream).resolve(strict=True)
    expected, resolved = _verified_plan(episode, sensor_stream)
    marker_path = sensor_stream / MARKER_NAME
    recorded_sha = {item["source"]: item["sha256"] for item in expected["entries"]}
    if marker_path.is_symlink():
        raise ValueError("sensor retirement marker must be a regular local file")
    if marker_path.exists():
        recorded = json.loads(marker_path.read_text(encoding="utf-8"))
        if recorded != expected:
            raise ValueError("sensor retirement marker does not match raw/source evidence")
    else:
        for relative in resolved:
            source = _sensor_path(sensor_stream, relative)
            # An absent source is already satisfied by its fully verified raw
            # copy; it does not require a legacy marker or a path fallback.
            if source.exists() and (not source.is_file()
                                    or sha256_file(source) != recorded_sha[relative]):
                raise ValueError("source payload has no byte-identical immutable raw copy: {}".format(source))
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".sensor_retirement_v1.", suffix=".tmp", dir=str(sensor_stream))
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(expected, stream, sort_keys=True, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, marker_path)
            directory_fd = os.open(str(sensor_stream), os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary.exists():
                temporary.unlink()
    # Verify every remaining source before deleting any file on this attempt.
    for relative, digest in recorded_sha.items():
        source = _sensor_path(sensor_stream, relative)
        if source.exists() and not source.is_file():
            raise ValueError("sensor payload must be a regular file")
        if source.is_file() and digest is not None and sha256_file(source) != digest:
            raise ValueError("source payload changed before retirement: {}".format(source))
    retired_now = 0
    retired_bytes = 0
    for relative in recorded_sha:
        source = _sensor_path(sensor_stream, relative)
        if source.is_file():
            retired_bytes += source.stat().st_size
            source.unlink()
            retired_now += 1
    return {"schema_version": "sensor_retirement_v1", "status": "PASS",
            "episode_id": expected["episode_id"], "marker": str(marker_path),
            "retired_now": retired_now,
            "retired_total": expected["retired_payload_count"],
            "retired_bytes": retired_bytes,
            "retained_source_payload_count": expected["retained_source_payload_count"]}
