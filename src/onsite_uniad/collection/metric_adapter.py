#!/usr/bin/env python3
"""Adapt the UniAD metric/sensor stream into one shared immutable episode.

This adapter is reusable by live and offline UniAD collectors.  The CARLA
worker owns the metric and sensor streams; the model-neutral EpisodeCollector
writer owns strict raw artifacts and immutable finalization.  It never assigns an
official competition score: metric streams remain in their source evaluator
namespace (normally ``b2d_proxy``) until the official offline evaluator is
available and its input adapter is run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import shutil
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
from .native_capture import load_payload
from PIL import Image
from io import BytesIO

from src.onsite_common.collection import EpisodeCollector
from src.onsite_common.data_contract.raw.episode import sha256_file
from src.onsite_common.data_contract.raw.map_assets import (
    clone_opendrive_reference, store_opendrive)
from src.onsite_common.data_contract.raw.map_provenance import (
    map_reference_from_startup, require_official_map_reference)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _read_versioned_shadow_stream(path: Path):
    """Load exactly the selected sidecar namespace; never fall back across versions."""
    import json as _json
    with Path(path).open(encoding="utf-8") as stream:
        first = next((line for line in stream if line.strip()), None)
    if first is None:
        raise ValueError("Teacher shadow sidecar is empty: {}".format(path))
    record = _json.loads(first)
    schema = record.get("schema_version") if isinstance(record, Mapping) else None
    if not isinstance(schema, str) or not schema.startswith("teacher_"):
        raise ValueError("Teacher shadow sidecar lacks a versioned schema: {}".format(path))
    if schema.startswith("teacher_v4_"):
        from src.onsite_common.teacher.v4.control_backend.record import (
            read_v4_shadow_stream, join_v4_shadow_to_metric)
        return read_v4_shadow_stream(path), join_v4_shadow_to_metric
    if schema == "teacher_v5_pdm_lite_shadow_observation_v1":
        from src.onsite_common.teacher.v5.control_backend.record import (
            read_v5_shadow_stream, join_v5_shadow_to_metric)
        return read_v5_shadow_stream(path), join_v5_shadow_to_metric
    raise ValueError("unsupported Teacher shadow schema namespace: {}".format(schema))
from src.onsite_common.teacher.versions import UPSTREAM_COMMIT


def synthetic_smoke_plan_offsets(student_plan: np.ndarray) -> Dict[str, Any]:
    """Exercise candidate storage without claiming independent planning.

    The selected trajectory is the student's own plan. Two lateral offsets
    test serialization only; the fixed order scores have no driving meaning.
    """
    plan = np.asarray(student_plan, dtype=np.float32)
    if plan.shape != (6, 2) or not np.isfinite(plan).all():
        raise ValueError("synthetic smoke plan must be finite 6x2")
    offset = np.array([0.25, 0.0], dtype=np.float32)
    candidates = np.stack((plan, plan + offset, plan - offset), axis=0)
    scores = np.array([0.0, -0.1, -0.1], dtype=np.float32)
    return {
        "trajectory": plan.copy(),
        "scores": scores[:1].copy(),
        "candidate_trajectories": candidates,
        "candidate_scores": scores,
        "selected_index": np.asarray(0, dtype=np.int64),
        "score_margin": 0.1,
    }


_CAMERA_NAMES = frozenset(
    {
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    }
)


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"metric record must be an object at {path}:{line_number}")
            rows.append(record)
    if not rows:
        raise ValueError(f"metric stream is empty: {path}")
    return rows


def _join_events(path: Path, metric_rows: Sequence[Mapping[str, Any]]) -> Dict[int, list[Dict[str, Any]]]:
    """Strictly join the official runtime event sidecar to canonical world frames."""
    if not path.is_file():
        raise FileNotFoundError(path)
    metric_by_world = {int(row["carla_world_frame"]): row for row in metric_rows}
    if len(metric_by_world) != len(metric_rows):
        raise ValueError("metric stream contains duplicate CARLA world frames")
    joined: Dict[int, list[Dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid event JSON at {}:{}".format(path, line_number)) from exc
            if not isinstance(event, dict):
                raise ValueError("event row must be an object at {}:{}".format(path, line_number))
            world_frame = event.get("frame")
            if isinstance(world_frame, bool) or not isinstance(world_frame, int):
                raise ValueError("event row requires integer frame")
            metric = metric_by_world.get(world_frame)
            if metric is None:
                raise ValueError("event frame is absent from metric timeline: {}".format(world_frame))
            elapsed = event.get("carla_elapsed_seconds")
            if (not isinstance(elapsed, (int, float)) or not np.isfinite(elapsed)
                    or abs(float(elapsed) - float(metric["carla_elapsed_seconds"])) > 1e-5):
                raise ValueError("event and metric elapsed time differ at frame {}".format(world_frame))
            normalized = dict(event)
            normalized["carla_world_frame"] = normalized.pop("frame")
            joined.setdefault(world_frame, []).append(normalized)
    return joined


def _join_world_observer(path: Path, metric_rows: Sequence[Mapping[str, Any]]
                         ) -> Dict[int, Mapping[str, Any]]:
    """Join v1 or losslessly compacted v2 world facts to every callback."""
    world_rows = _read_jsonl(Path(path).resolve())
    metric_by_frame = {int(row["carla_world_frame"]): row for row in metric_rows}
    if len(metric_by_frame) != len(metric_rows):
        raise ValueError("metric world frames must be unique for world observer")
    versions = {row.get("schema_version") for row in world_rows}
    if len(versions) != 1 or next(iter(versions), None) not in {
            "carla_world_observation_v1", "carla_world_observation_v2"}:
        raise ValueError("unsupported or mixed CARLA world observer schema")
    version = next(iter(versions))
    traffic_static = None
    traffic_dynamic = None
    by_frame = {}
    for index, source_row in enumerate(world_rows):
        row = dict(source_row)
        frame = row.get("world_frame")
        step = row.get("agent_step")
        elapsed = row.get("carla_elapsed_seconds")
        if (isinstance(frame, bool) or not isinstance(frame, int)
                or frame in by_frame or frame not in metric_by_frame):
            raise ValueError("world observer frame is duplicate or absent from metric")
        metric = metric_by_frame[frame]
        if (step != metric.get("agent_step")
                or not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool)
                or not np.isfinite(elapsed)
                or abs(float(elapsed) - float(metric["carla_elapsed_seconds"])) > 1e-5):
            raise ValueError("world observer frame/step/time differs from metric")
        if index and (row.get("route_geometry") is not None
                      or row.get("map_reference") is not None):
            raise ValueError("route/map assets may only appear on first world row")
        if version == "carla_world_observation_v2":
            supplied_static = row.get("traffic_static")
            if index == 0:
                if supplied_static is not None and not isinstance(supplied_static, list):
                    raise ValueError("v2 traffic_static must be a list or unavailable")
                traffic_static = supplied_static
            elif supplied_static is not None:
                raise ValueError("v2 traffic_static may only appear on first world row")
            traffic = row.get("traffic_control")
            if traffic is None:
                traffic_dynamic = None
            else:
                if traffic_static is None:
                    raise ValueError("v2 traffic state requires first-row traffic_static")
                lights = traffic.get("lights") if isinstance(traffic, Mapping) else None
                encoding = traffic.get("encoding") if isinstance(traffic, Mapping) else None
                if not isinstance(lights, list) or encoding not in {"snapshot", "delta"}:
                    raise ValueError("v2 traffic control requires snapshot/delta lights")
                static_by_id = {
                    item.get("traffic_light_id"): item for item in traffic_static
                    if isinstance(item, Mapping)
                }
                if len(static_by_id) != len(traffic_static) or None in static_by_id:
                    raise ValueError("v2 traffic_static IDs must be present and unique")
                changes = {}
                for item in lights:
                    if not isinstance(item, Mapping) or item.get("traffic_light_id") in changes:
                        raise ValueError("v2 dynamic traffic IDs must be present and unique")
                    identity = item.get("traffic_light_id")
                    if identity not in static_by_id:
                        raise ValueError("v2 dynamic traffic ID is absent from static table")
                    changes[identity] = dict(item)
                if encoding == "snapshot":
                    if set(changes) != set(static_by_id):
                        raise ValueError("v2 traffic snapshot must cover every static light")
                    traffic_dynamic = changes
                else:
                    if traffic_dynamic is None:
                        raise ValueError("v2 traffic delta requires a preceding snapshot")
                    traffic_dynamic = dict(traffic_dynamic)
                    traffic_dynamic.update(changes)
                restored = []
                for identity, static in static_by_id.items():
                    dynamic = traffic_dynamic.get(identity)
                    if dynamic is None:
                        raise ValueError("v2 restored traffic state is incomplete")
                    item = dict(static)
                    item.update(dynamic)
                    restored.append(item)
                row["traffic_control"] = {
                    "world_frame": traffic.get("world_frame"), "lights": restored}
        by_frame[frame] = row
    if set(by_frame) != set(metric_by_frame):
        raise ValueError("world observer must cover every CARLA callback")
    return by_frame


def _git_commit(path: Path) -> str:
    try:
        value = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("cannot resolve git commit for {}".format(path)) from exc
    if len(value) != 40 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("invalid git commit for {}".format(path))
    return value


def _load_sensor_records(sensor_root: Path) -> Dict[int, Dict[str, Any]]:
    frames_path = sensor_root / "frames_v1.jsonl"
    if not frames_path.is_file():
        return {}
    records: Dict[int, Dict[str, Any]] = {}
    for record in _read_jsonl(frames_path):
        if "agent_step" not in record or "cameras" not in record:
            raise ValueError(f"sensor frame lacks agent_step/cameras: {frames_path}")
        step = int(record["agent_step"])
        if step in records:
            raise ValueError(f"duplicate sensor agent_step={step}: {frames_path}")
        cameras = record["cameras"]
        if not isinstance(cameras, Mapping) or frozenset(cameras) != _CAMERA_NAMES:
            observed = sorted(cameras) if isinstance(cameras, Mapping) else type(cameras).__name__
            raise ValueError(
                f"sensor frame agent_step={step} must contain exactly six cameras; observed={observed}"
            )
        records[step] = record
    return records


def _load_run_metadata(run_dir: Optional[Path]) -> Dict[str, Any]:
    if run_dir is None:
        return {}
    merged: Dict[str, Any] = {}
    for name in ("asset_metadata.json", "seed_manifest.json"):
        path = Path(run_dir) / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid run metadata: {path}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"run metadata must be an object: {path}")
        if name == "asset_metadata.json":
            merged.update(payload)
            merged["asset_schema_version"] = payload.get("schema_version")
            continue
        if payload.get("route_id") != merged.get("route_id"):
            raise ValueError("seed and asset metadata route_id differ")
        merged["seed_manifest_schema_version"] = payload.get("schema_version")
        for key, value in payload.items():
            if key in ("schema_version", "route_id"):
                continue
            if key in merged and merged[key] != value:
                raise ValueError(f"seed and asset metadata conflict on {key}")
            merged[key] = value
    plan_path = Path(run_dir).parent / "plan.json"
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        commit = plan.get("root_git_commit")
        if not isinstance(commit, str) or len(commit) not in (40, 64):
            raise ValueError("run plan lacks a committed launch Git SHA")
        merged["root_git_commit_at_launch"] = commit
    claim = Path(run_dir).parent / "claim.json"
    if claim.is_file():
        value = json.loads(claim.read_text(encoding="utf-8"))
        if value.get("schema_version") != "run_claim_v1" or not isinstance(value.get("identity"), dict):
            raise ValueError("invalid experiment claim for raw episode")
        merged["run_identity"] = value["identity"]
    return merged


def _camera_images(sensor_root: Path, sensor_record: Mapping[str, Any]) -> Dict[str, bytes]:
    images: Dict[str, bytes] = {}
    cameras = sensor_record["cameras"]
    assert isinstance(cameras, Mapping)
    for camera in sorted(_CAMERA_NAMES):
        info = cameras[camera]
        relative = info["path"] if isinstance(info, Mapping) else info
        image_path = sensor_root / str(relative)
        if not image_path.is_file():
            raise ValueError(f"sensor payload missing: {image_path}")
        encoded = image_path.read_bytes()
        with Image.open(BytesIO(encoded)) as image:
            if image.format != "JPEG" or min(image.size) < 64:
                raise ValueError("sensor tap JPEG has invalid format/resolution: {}".format(image_path))
            image.verify()
        images[camera] = encoded
    return images


def _image_root_images(image_root: Path, agent_step: int) -> Dict[str, np.ndarray]:
    frame_dir = image_root / f"{agent_step:08d}"
    images: Dict[str, np.ndarray] = {}
    for path in sorted(list(frame_dir.glob("*.jpg")) + list(frame_dir.glob("*.png"))):
        with Image.open(path) as image:
            images[path.stem] = np.asarray(image.convert("RGB"))
    return images


def _native_cache_path(cache_ref: str, results_dir: Path) -> Path:
    """Resolve one explicit results-relative reference without path guessing."""
    ref = Path(cache_ref)
    if (ref.is_absolute() or ".." in ref.parts or
            ref.parts[:2] != ("record", "native_cache_v1")):
        raise ValueError("native cache requires a record/native_cache_v1 relative path")
    root = Path(results_dir).resolve()
    path = root / ref
    if any(part.is_symlink() for part in (path, *path.parents) if part != root.parent):
        raise ValueError("native cache symlink is forbidden")
    path.resolve().relative_to(root)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _native_student_outputs(
    record: Mapping[str, Any], results_dir: Optional[Path],
) -> Optional[Dict[str, np.ndarray]]:
    """Resolve optional native cache into the existing student NPZ contract."""
    reference = record.get("student_outputs", record.get("reference_outputs"))
    cache_ref = record.get("native_cache_ref")
    # Ordinary compact features remain in timeline JSONL; do not create a new
    # student file for legacy frames that had no numeric reference output.
    if not isinstance(reference, Mapping) and cache_ref is None:
        return None
    outputs: Dict[str, np.ndarray] = {}
    if isinstance(reference, Mapping):
        for key, value in reference.items():
            array = np.asarray(value)
            if array.dtype != object and array.dtype.kind in "biuf":
                if array.dtype.kind != "f" or np.isfinite(array).all():
                    outputs[str(key)] = array
    if cache_ref is not None:
        if results_dir is None or not isinstance(cache_ref, str) or not cache_ref.strip():
            raise ValueError("native cache reference requires the experiment results directory")
        outputs.update(load_payload(_native_cache_path(cache_ref, results_dir)))
    if "planning_trajectory" not in outputs:
        plan = record.get("plan")
        if plan is not None:
            outputs["planning_trajectory"] = np.asarray(plan, dtype=np.float32)
    return outputs or None


def _copy_planner_asset(collector, outputs, record, results_dir):
    """Copy a referenced position tensor once into the immutable raw episode."""
    digest_array = outputs.get("planner_bev_pos_sha256") if outputs is not None else None
    if digest_array is None:
        return
    if digest_array.dtype != np.uint8 or digest_array.shape != (32,):
        raise ValueError("planner BEV position digest must be 32 uint8 bytes")
    digest = digest_array.tobytes().hex()
    assets = collector.metadata.setdefault("student", {}).setdefault("planner_assets", {})
    if digest in assets:
        return
    cache_path = _native_cache_path(record["native_cache_ref"], results_dir)
    from .native_capture import load_planner_pos
    position = load_planner_pos(cache_path.parent, digest_array)
    name = "bev_pos_{}.npy".format(digest)
    relative = "student/assets/" + name
    file_sha = collector.copy_asset(cache_path.parent / "assets" / name, relative)
    assets[digest] = {"path": relative, "sha256": file_sha,
                      "dtype": position.dtype.str, "shape": list(position.shape)}


def _source_metadata(
    metric_jsonl: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    route_id: str,
    episode_id: str,
    episode_role: str,
    sensor_root: Path,
    capture_mode: str,
    production_sensor: bool,
    run_dir: Optional[Path],
    project_seed: Optional[int],
) -> Dict[str, Any]:
    first = rows[0]
    state = first.get("state", {})
    if not isinstance(state, Mapping):
        state = {}
    run_metadata = _load_run_metadata(run_dir)
    if run_metadata.get("scenario_control_profile", "official_unmodified") != "official_unmodified":
        raise ValueError("collection uses retired modified scenario control")
    route_town = run_metadata.get("town") or run_metadata.get("map") or state.get("town") or "unknown"
    scenario_family = run_metadata.get("scenario_family") or "route_runtime"
    if capture_mode == "live_runtime_posthoc_writer":
        for key in ("checkpoint_sha256", "runner_variant", "project_seed", "route_source"):
            if not run_metadata.get(key) and run_metadata.get(key) != 0:
                raise ValueError("live run metadata missing {}".format(key))
        if run_metadata.get("route_id") != route_id:
            raise ValueError("live route metadata and metric route disagree")
    recorded_seed = run_metadata.get("project_seed")
    if recorded_seed is None and project_seed is None:
        raise ValueError("episode requires a recorded project seed or explicit --project-seed")
    if project_seed is not None and recorded_seed is not None and project_seed != recorded_seed:
        raise ValueError("explicit project seed differs from recorded run seed")
    seed = recorded_seed if recorded_seed is not None else project_seed
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 32:
        raise ValueError("episode project seed must be a uint32 integer")
    collector_commit = _git_commit(Path(__file__).resolve().parents[3])
    if capture_mode == "live_runtime_posthoc_writer":
        root_commit = run_metadata.get("root_git_commit_at_launch")
        if root_commit is None:
            raise ValueError("live raw requires the Git commit recorded at CARLA launch")
    else:
        root_commit = collector_commit
    source_namespace = str(first.get("evaluator_namespace", "b2d_proxy"))
    generator_version = str(first.get("generator_version", "unversioned_offline_metric"))
    metric_sha = hashlib.sha256(metric_jsonl.read_bytes()).hexdigest()
    checkpoint_sha = run_metadata.get("checkpoint_sha256", "unknown_offline_checkpoint")
    runner_variant = run_metadata.get("runner_variant", "unknown_offline_runner")
    variant_manifest = Path.cwd() / "protocol/manifests/uniad_variants.json"
    variant_sha = hashlib.sha256(variant_manifest.read_bytes()).hexdigest() if variant_manifest.is_file() else "unavailable_offline"
    from src.onsite_common.configuration.profiles import get_stage_profile
    stage_profile = get_stage_profile("validation", root=Path(__file__).resolve().parents[3])
    native_profile = str((run_metadata.get("capture") or {}).get("native_capture_profile", "compact"))
    metadata = {
        "identity": {
            "episode_id": episode_id,
            "episode_role": episode_role,
            "route_id": route_id,
            "scenario_family": scenario_family,
            "town": route_town,
            "map": route_town,
            "seed": seed,
        },
        "runtime": {
            "carla_version": "0.9.15",
            "map_version": route_town,
            "runtime_frequency": float(run_metadata.get("runtime_hz", stage_profile.runtime_hz)),
            "capture_frequency": float(run_metadata.get("heavy_hz", stage_profile.heavy_hz)),
            "start_time": float(rows[0]["carla_elapsed_seconds"]),
            "end_time": float(rows[-1]["carla_elapsed_seconds"]),
            "capture_mode": capture_mode,
            "source_metric_stream": str(metric_jsonl),
            "sensor_stream": str(sensor_root),
            "calibration_path": str(sensor_root / "calibration_v1.json"),
            "seed_provenance": ("recorded_run_manifest" if recorded_seed is not None
                                else "explicit_offline_reconstruction"),
        },
        "student": {
            "model_name": "uniad",
            "checkpoint_logical_name": str(run_metadata.get("checkpoint_path", "unknown_offline_checkpoint")),
            "checkpoint_sha256": checkpoint_sha,
            "runner_variant": runner_variant,
            "runner_manifest_sha256": variant_sha,
            "capture_profile": native_profile,
            "native_capture": {
                "schema_version": "native_cache_v1" if native_profile != "compact" else None,
                "diagnostics": native_profile in ("diagnostic", "diagnostic_planner"),
                "planner_replay": native_profile in ("planner_replay", "diagnostic_planner", "motion_planner_replay"),
                "motion_replay": native_profile in ("motion_planner_replay",),
            },
        },
        "teacher": {
            "teacher_version": "not_applicable" if production_sensor else "synthetic_plan_offset_smoke",
        },
        "evaluator": {"namespace": source_namespace, "version": "0"},
        "code": {
            "root_git_commit": root_commit,
            "collector_git_commit": collector_commit,
            "competition_commit": _git_commit(Path(__file__).resolve().parents[3] / "third_party/official/competition/onsite-train-test-integration"),
            "bench2drive_commit": _git_commit(Path(__file__).resolve().parents[3] / "third_party/upstream/Bench2Drive"),
            "bench2drivezoo_commit": _git_commit(Path(__file__).resolve().parents[3] / "third_party/upstream/Bench2DriveZoo"),
        },
        "schema": {
            "posttraining_schema": "posttraining_v1",
            "schema_version": "posttraining_v1",
            "evaluator_namespace": source_namespace,
            "generator_version": generator_version,
        },
        "privileged": {
            "training_only": True,
            "actor_state": {
                "available": False,
                "reason": "CARLA world observer not exposed by leaderboard metric stream",
            },
            "traffic_control": {
                "available": False,
                "reason": "CARLA world observer not exposed by leaderboard metric stream",
            },
            "route_geometry": {
                "available": False,
                "reason": "route geometry not present in metric stream",
            },
            "reference_outputs": {
                "available": native_profile != "compact",
                "profile": native_profile,
                "diagnostics": native_profile in ("diagnostic", "diagnostic_planner"),
                "planner_replay": native_profile in ("planner_replay", "diagnostic_planner", "motion_planner_replay"),
                "motion_replay": native_profile in ("motion_planner_replay",),
                "reason": None if native_profile != "compact" else "native capture profile is compact",
            },
        },
    }
    if "run_identity" in run_metadata:
        metadata["run_identity"] = run_metadata["run_identity"]
    metadata["source_metric_sha256"] = metric_sha
    return metadata


def _frame_with_explicit_timing(record: Mapping[str, Any]) -> Dict[str, Any]:
    frame = dict(record)
    if "carla_world_frame" not in frame and "world_frame" in record:
        frame["carla_world_frame"] = record["world_frame"]
    if "sensor_frame_ids" not in frame and "sensor_frames" in record:
        frame["sensor_frame_ids"] = record["sensor_frames"]
    frame["model_forward"] = record.get("model_forward", record.get("student_forward"))
    frame["heavy_capture_index"] = record.get("heavy_capture_index")
    frame["student_prediction_source_step"] = record.get("student_prediction_source_step")
    return frame


def _optional_capability(record: Mapping[str, Any], name: str) -> Optional[Mapping[str, Any]]:
    value = record.get(name)
    if isinstance(value, Mapping) and value.get("available") is not True:
        return None
    return value if isinstance(value, Mapping) else None



def _failure_evidence_source(episode_role, event_by_world, execution_terminal):
    if episode_role != "failure":
        return None
    if event_by_world:
        return "evaluator_event"
    if (isinstance(execution_terminal, Mapping)
            and execution_terminal.get("status") == "EARLY_STOP_BLOCKED"):
        return "verified_blocked_stop"
    raise ValueError("failure episode requires a joined runtime event or verified execution terminal")


def _select_training_rows(
    rows: Sequence[Mapping[str, Any]],
    takeover_frames: set[int],
    *,
    capture_mode: str,
    takeover_mode: Optional[str],
    synthetic_smoke: bool,
) -> list[Mapping[str, Any]]:
    if capture_mode == "live_runtime_posthoc_writer":
        if takeover_mode not in ("off", "teacher_2s"):
            raise ValueError("live collection requires its recorded takeover mode")
        if takeover_mode == "teacher_2s" and not synthetic_smoke and not takeover_frames:
            raise ValueError("live takeover collection produced no teacher-controlled frame")
        if takeover_mode == "off" and takeover_frames:
            raise ValueError("takeover-off collection contains teacher-controlled frames")
        if takeover_mode == "teacher_2s":
            selected = [
                row for row in rows
                if int(row.get("carla_world_frame", row.get("world_frame", -1)))
                in takeover_frames
            ]
        else:
            selected = list(rows)
    else:
        selected = list(rows)
    if not selected:
        raise ValueError("collection has no selected rows")
    return selected



def _verify_planning_cache_recovery(
    sources: Mapping[str, str], *, run_dir: Path, metric: Path,
    teacher: Path, world: Path, events: Path, raw_root: Path,
    metadata: Mapping[str, Any], takeover_mode: Optional[str],
) -> Dict[str, Any]:
    """Verify caller-pinned completed-run sources before any raw writes."""
    from datetime import datetime, timezone
    from src.onsite_common.experiments.identity import RunIdentity, RunPaths
    from src.onsite_common.experiments.seeds import (
        verify_process_seed_application, verify_teacher_seed_application)

    root, run = PROJECT_ROOT.resolve(), Path(run_dir).resolve()
    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("planning-cache recovery requires explicit source SHA-256 pins")
    for relative, digest in sources.items():
        if (not isinstance(relative, str) or Path(relative).is_absolute()
                or ".." in Path(relative).parts or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("invalid planning-cache recovery source path/SHA")
        path = root / relative
        path.resolve(strict=True).relative_to(root)
        if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
            raise ValueError("planning-cache recovery source must be an ordinary project file")
        if sha256_file(path) != digest:
            raise ValueError("planning-cache recovery source SHA mismatch: {}".format(relative))
    claim_path = run.parent / "claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    if claim.get("schema_version") != "run_claim_v1":
        raise ValueError("planning-cache recovery requires its original run claim")
    identity = RunIdentity(**claim["identity"])
    paths = RunPaths.for_identity(root, identity)
    if (paths.active_dir != run or paths.results_dir != metric.parent
            or paths.raw_root != raw_root or metadata.get("run_identity") != claim["identity"]
            or metadata["identity"]["episode_id"] != identity.experiment_id):
        raise ValueError("planning-cache recovery paths differ from the exact registered run")
    for name in ("active_dir", "results_dir", "raw_root", "raw_episode_dir"):
        if claim["paths"][name] != str(getattr(paths, name).relative_to(root)):
            raise ValueError("planning-cache recovery claim path mismatch: " + name)
    inputs_path = paths.results_dir / "competition_v1_inputs.json"
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    map_path = Path(inputs.get("official_result", {}).get("map_file", ""))
    if not map_path.is_absolute():
        raise ValueError("planning-cache recovery requires its registered absolute map file")
    map_path.resolve(strict=True).relative_to(paths.results_dir)
    asset = _load_run_metadata(run)
    checkpoint = Path(asset["checkpoint_path"])
    required = [claim_path, run.parent / "manifest.json", run.parent / "plan.json",
                run.parent / "resolved_config.json", metric, Path(teacher), Path(world),
                Path(events), paths.results_dir / "result.json", inputs_path, map_path,
                paths.report_dir / "closed_loop_scores/competition_v1.json", checkpoint]
    required.extend(run / name for name in (
        "run_manifest.json", "collection_request.json", "asset_metadata.json",
        "worker_exit.json", "seed_manifest.json", "applied_seeds.json",
        "teacher_seed_application.json", "takeover_policy_v1.json"))
    if any(str(path.relative_to(root)) not in sources for path in required):
        raise ValueError("planning-cache recovery lacks required original source SHA pins")
    original = json.loads((run / "collection_request.json").read_text(encoding="utf-8"))
    if (metric != paths.results_dir / "metric_info_v1.jsonl"
            or Path(teacher).resolve() != run / (original["profile"]["teacher_generator"] + "_shadow_v1.jsonl")
            or Path(world).resolve() != run / "carla_world_observer_v1.jsonl"
            or Path(events).resolve() != paths.results_dir / "event_timeline_v1.jsonl"):
        raise ValueError("planning-cache recovery streams differ from their registered experiment")
    manifest = json.loads((run.parent / "manifest.json").read_text(encoding="utf-8"))
    frozen = json.loads((run.parent / "resolved_config.json").read_text(encoding="utf-8"))
    plan = json.loads((run.parent / "plan.json").read_text(encoding="utf-8"))
    runtime_claim = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    resolved_sha = sources[str((run.parent / "resolved_config.json").relative_to(root))]
    if any(value.get("config_sha256") != resolved_sha
           for value in (claim, manifest, runtime_claim)):
        raise ValueError("planning-cache recovery config SHA missing or differs from resolved_config.json")
    if (original.get("route_id") != metadata["identity"]["route_id"]
            or original.get("episode_id") != identity.experiment_id
            or original.get("takeover_mode") != takeover_mode or takeover_mode != "teacher_2s"
            or original.get("teacher_shadow_mode") != "observe"
            or original.get("controller") != "uniad" or original.get("collect_data") is not True
            or frozen.get("teacher_version") != original.get("profile", {}).get("teacher_generator")
            or original.get("episode_role") != metadata["identity"]["episode_role"]
            or any(value.get("identity") != claim["identity"] for value in (manifest, frozen, plan, runtime_claim))
            or manifest.get("status") != "pass"
            or manifest.get("source_checkpoint_sha256") != asset["checkpoint_sha256"]
            or frozen.get("checkpoint_sha256") != asset["checkpoint_sha256"]
            or plan.get("checkpoint_sha256") != asset["checkpoint_sha256"]
            or sources[str(checkpoint.relative_to(root))] != asset["checkpoint_sha256"]
            or manifest.get("seed_manifest_sha256") != sources[str((run / "seed_manifest.json").relative_to(root))]
            or plan.get("resolved_config_sha256") != sources[str((run.parent / "resolved_config.json").relative_to(root))]
            or manifest.get("code_commit") != metadata["code"]["root_git_commit"]):
        raise ValueError("planning-cache recovery original identity/source/config differs")
    worker = json.loads((run / "worker_exit.json").read_text(encoding="utf-8"))
    result = json.loads((paths.results_dir / "result.json").read_text(encoding="utf-8"))
    records = result.get("_checkpoint", {}).get("records", [])
    if (worker.get("returncode") != 0 or result.get("entry_status") != "Finished"
            or result.get("eligible") is not True or len(records) != 1
            or records[0].get("status") != "Completed"):
        raise ValueError("planning-cache recovery requires a completed eligible worker")
    if (inputs.get("schema_version") != "official_competition_inputs_v1"
            or inputs.get("evaluator_namespace") != "competition_v1"
            or inputs.get("source_result") != str(paths.results_dir / "result.json")
            or inputs.get("raw_episode") != str(paths.raw_episode_dir)
            or inputs.get("eval_sha256") != sources[str((paths.results_dir / "result.json").relative_to(root))]
            or inputs.get("map_sha256") != sources[str(map_path.relative_to(root))]):
        raise ValueError("planning-cache recovery registered score/map source differs")
    applied = verify_process_seed_application(
        run / "seed_manifest.json", run / "applied_seeds.json",
        execution="planning_cache_recovery")
    verify_teacher_seed_application(run / "seed_manifest.json", run / "teacher_seed_application.json")
    unavailable = {"rgb": "sensor payloads are not restored in this planning-only recovery",
                   "native_replay": "compact planning features and actual commands only",
                   "original_raw_manifest_sha256": "original raw manifest is absent"}
    if "scenario_runner_rng_application" not in applied:
        unavailable["scenario_runner_rng_application"] = "not recorded by the original run"
    return {"schema_version": "completed_worker_planning_cache_recovery_v1",
            "available_for": "cached_planning_regression_v1",
            "actual_recovery_git_commit": metadata["code"]["collector_git_commit"],
            "reconstructed_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": dict(sources), "map_source": str(map_path.relative_to(root)),
            "original_raw_manifest_sha256": None,
            "unavailable": unavailable}


def build(
    metric_jsonl: Path,
    raw_root: Path,
    *,
    route_id: str = "smoke",
    episode_id: str,
    image_root: Optional[Path] = None,
    sensor_stream: Optional[Path] = None,
    synthetic_smoke: bool = False,
    teacher_shadow_stream: Optional[Path] = None,
    world_observer_stream: Optional[Path] = None,
    event_timeline: Optional[Path] = None,
    capture_mode: str = "offline_metric_reconstruction",
    takeover_mode: Optional[str] = None,
    run_dir: Optional[Path] = None,
    episode_role: str = "evaluation",
    project_seed: Optional[int] = None,
    terminal_reason: Optional[Path] = None,
    alignment_manifest: Optional[Path] = None,
    collect_supervision: bool = False,
    supervision_required: bool = False,
    planning_cache_recovery: Optional[Mapping[str, str]] = None,
) -> Path:
    """Join one metric stream and optional sensors, then finalize one episode.

    ``synthetic_smoke`` is explicit and only for tests. A versioned Teacher
    sidecar provides the selected control observations and target trajectory;
    each selected row carries only the active Teacher control and trajectory.
    ``planning_cache_recovery`` pins exact project-relative completed-run files
    to their SHA-256 values and restores only the compact planning cache.
    The returned path is immutable.
    """
    recovering = planning_cache_recovery is not None
    if recovering and (capture_mode != "live_runtime_posthoc_writer" or synthetic_smoke
                       or run_dir is None or teacher_shadow_stream is None
                       or world_observer_stream is None or event_timeline is None
                       or terminal_reason is not None or alignment_manifest is not None
                       or image_root is not None or collect_supervision or supervision_required):
        raise ValueError("planning-cache recovery requires original completed worker streams without sensor supervision")
    metric_jsonl = Path(metric_jsonl).resolve()
    raw_root = Path(raw_root).resolve()
    rows = _read_jsonl(metric_jsonl)
    if capture_mode == "live_runtime_posthoc_writer" and event_timeline is None:
        raise ValueError("live episode requires event_timeline_v1.jsonl")
    event_by_world = (_join_events(Path(event_timeline).resolve(), rows)
                      if event_timeline is not None else {})
    if synthetic_smoke or teacher_shadow_stream is None:
        if teacher_shadow_stream is not None:
            raise ValueError("synthetic smoke cannot consume a live Teacher shadow stream")
        shadow_by_world: Dict[int, Mapping[str, Any]] = {}
    else:
        shadow_rows, join_shadow_to_metric = _read_versioned_shadow_stream(teacher_shadow_stream)
        shadow_by_world = join_shadow_to_metric(shadow_rows, rows)
    takeover_frames = {
        int(frame) for frame, shadow in shadow_by_world.items()
        if shadow.get("control_authority") == "teacher"
    }
    selected_rows = _select_training_rows(
        rows, takeover_frames, capture_mode=capture_mode,
        takeover_mode=takeover_mode, synthetic_smoke=synthetic_smoke,
    )
    world_by_frame = (_join_world_observer(world_observer_stream, rows)
                      if world_observer_stream is not None else {})
    if (capture_mode == "live_runtime_posthoc_writer"
            and teacher_shadow_stream is not None
            and not synthetic_smoke and world_observer_stream is None):
        raise ValueError("live shadow collection requires CARLA world observer sidecar")
    sensor_root = Path(sensor_stream).resolve() if sensor_stream else (
        metric_jsonl.parent / "sensor_stream_v1"
    ).resolve()
    sensor_records = {} if recovering else _load_sensor_records(sensor_root)
    frames_path = sensor_root / "frames_v1.jsonl"
    production_sensor = not synthetic_smoke and not recovering
    if production_sensor and capture_mode == "live_runtime_posthoc_writer" and not frames_path.is_file():
        raise ValueError(
            "real sensor stream is required for production episode; use --synthetic-smoke only for synthetic artifacts"
        )
    metadata = _source_metadata(
        metric_jsonl,
        rows,
        route_id=route_id,
        episode_id=episode_id,
        episode_role=episode_role,
        sensor_root=sensor_root,
        capture_mode=capture_mode,
        production_sensor=production_sensor,
        run_dir=run_dir,
        project_seed=project_seed,
    )
    if recovering:
        metadata["runtime"]["planning_cache_recovery"] = _verify_planning_cache_recovery(
            planning_cache_recovery, run_dir=run_dir, metric=metric_jsonl,
            teacher=Path(teacher_shadow_stream), world=Path(world_observer_stream),
            events=Path(event_timeline), raw_root=raw_root, metadata=metadata,
            takeover_mode=takeover_mode)
        metadata["runtime"]["calibration_path"] = None
        metadata.setdefault("capture", {})["rgb_available"] = False
        for record in rows:
            feature = np.asarray(record.get("features", {}).get("compact_feature", {}).get(
                "planning_attn_256"), dtype=np.float32)
            if (record.get("native_cache_ref") is not None
                    or record.get("model_forward") is not True
                    or record.get("student_prediction_source_step") != record.get("agent_step")
                    or feature.shape != (256,) or not np.isfinite(feature).all()
                    or np.asarray(record.get("plan")).shape != (6, 2)
                    or not np.isfinite(np.asarray(record["plan"], dtype=np.float32)).all()):
                raise ValueError("planning-cache recovery requires authentic finite same-forward compact features")
    if (terminal_reason is None) != (alignment_manifest is None):
        raise ValueError("blocked-stop terminal reason and alignment ledger must be supplied together")
    if terminal_reason is not None:
        reason_path, ledger_path = Path(terminal_reason).resolve(), Path(alignment_manifest).resolve()
        terminal = json.loads(reason_path.read_text(encoding="utf-8"))
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if (terminal.get("status") != "EARLY_STOP_BLOCKED" or
                ledger.get("schema_version") != "early_stop_alignment_v1" or
                ledger.get("terminal_reason_sha256") != hashlib.sha256(reason_path.read_bytes()).hexdigest() or
                ledger.get("retained_last_agent_step") != int(rows[-1]["agent_step"]) or
                ledger.get("formal_score_available") is not False):
            raise ValueError("blocked-stop terminal and aligned metric identity differ")
        metadata["runtime"]["execution_terminal"] = {
            "status": "EARLY_STOP_BLOCKED",
            "reason": terminal["reason"],
            "terminal_carla_elapsed_seconds": terminal["carla_elapsed_seconds"],
            "retained_last_carla_elapsed_seconds": rows[-1]["carla_elapsed_seconds"],
            "whole_route_completed": False,
            "formal_score_available": False,
            "alignment_manifest_sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        }
    source = _failure_evidence_source(
        episode_role, event_by_world,
        metadata["runtime"].get("execution_terminal"))
    if source is not None:
        metadata["runtime"]["failure_evidence_source"] = source
    if capture_mode == "live_runtime_posthoc_writer":
        if run_dir is None:
            raise ValueError("live episode requires its experiment runtime directory")
        from src.onsite_common.experiments.seeds import verify_process_seed_application
        applied_path = Path(run_dir) / "applied_seeds.json"
        verify_process_seed_application(
            Path(run_dir) / "seed_manifest.json", applied_path,
            execution="planning_cache_recovery" if recovering else "closed_loop")
        metadata["runtime"]["applied_seeds_sha256"] = hashlib.sha256(
            applied_path.read_bytes()).hexdigest()
    teacher_version = None
    if shadow_by_world:
        versions = {str(value["teacher_version"]) for value in shadow_by_world.values()}
        if len(versions) != 1:
            raise ValueError("Teacher shadow sidecar contains multiple versions")
        teacher_version = next(iter(versions))
        if recovering:
            original = json.loads((Path(run_dir) / "collection_request.json").read_text(encoding="utf-8"))
            if teacher_version != original["profile"]["teacher_generator"]:
                raise ValueError("recovered Teacher stream differs from its recorded version")
    authorities = {str(value.get("control_authority"))
                   for value in shadow_by_world.values()
                   if value.get("control_authority") is not None}
    if not authorities.issubset({"student", "teacher"}):
        raise ValueError("Teacher sidecar has an unknown control authority")
    metadata["control_authority"] = (
        "teacher_takeover" if "teacher" in authorities else "student"
    )
    if not synthetic_smoke and teacher_version is not None:
        metadata["teacher"] = {"teacher_version": teacher_version}
        if capture_mode == "live_runtime_posthoc_writer" and run_dir is not None:
            from src.onsite_common.experiments.seeds import verify_teacher_seed_application
            application_path = Path(run_dir) / "teacher_seed_application.json"
            verify_teacher_seed_application(Path(run_dir) / "seed_manifest.json", application_path)
    if world_by_frame:
        first_world = world_by_frame[int(rows[0]["carla_world_frame"])]
        metadata["runtime"]["map_reference"] = first_world.get("map_reference")
        metadata["runtime"]["world_observer_schema"] = first_world["schema_version"]
        reference = metadata["runtime"]["map_reference"]
        project_root = PROJECT_ROOT
        require_official_map_reference(metadata, project_root=project_root)
        if recovering:
            recovery = metadata["runtime"]["planning_cache_recovery"]
            map_path = project_root / recovery["map_source"]
            if (recovery["source_sha256"][recovery["map_source"]] != reference["opendrive_sha256"]
                    or map_path.stat().st_size != reference["opendrive_bytes"]):
                raise ValueError("registered recovery map differs from actual world observer")
            stored = store_opendrive(raw_root, map_path.read_text(encoding="utf-8"))
            if stored["opendrive_sha256"] != reference["opendrive_sha256"]:
                raise ValueError("recovery OpenDRIVE bytes changed during storage")
        else:
            clone_opendrive_reference(
                project_root / "data/raw/posttraining_v1", raw_root, reference)
    else:
        project_root = PROJECT_ROOT
        if run_dir is not None and metric_jsonl.parent != Path(run_dir).resolve().parent / "results":
            raise ValueError("compact metric and map startup must belong to the same experiment")
        reference, opendrive = map_reference_from_startup(
            project_root, metric_jsonl.parent / "map_startup.json", metadata)
        metadata["runtime"]["map_reference"] = dict(reference)
        metadata["runtime"]["map_startup_sha256"] = sha256_file(metric_jsonl.parent / "map_startup.json")
        source_root = project_root / "data/raw/posttraining_v1"
        store_opendrive(source_root, opendrive)
        clone_opendrive_reference(source_root, raw_root, reference)
    collector = EpisodeCollector(raw_root, metadata, pre_event_seconds=0.0,
                                 post_event_seconds=2.0, planning_cache_recovery=recovering)
    try:
        if not world_by_frame:
            startup_sha = collector.copy_asset(metric_jsonl.parent / "map_startup.json",
                                               "provenance/map_startup.json")
            if startup_sha != metadata["runtime"]["map_startup_sha256"]:
                raise ValueError("actual map startup changed during capture")
        if capture_mode == "live_runtime_posthoc_writer" and not recovering:
            calibration = sensor_root / "calibration_v1.json"
            calibration_sha = collector.copy_asset(calibration, "calibration_v1.json")
            collector.metadata["runtime"].update({
                "calibration_path": "calibration_v1.json",
                "calibration_sha256": calibration_sha,
            })
        if capture_mode == "live_runtime_posthoc_writer":
            assert run_dir is not None
            provenance_names = ["seed_manifest.json", "applied_seeds.json"]
            if teacher_shadow_stream is not None:
                provenance_names.append("teacher_seed_application.json")
            takeover_policy = Path(run_dir) / "takeover_policy_v1.json"
            if takeover_frames and not takeover_policy.is_file():
                raise FileNotFoundError(
                    "takeover collection requires takeover_policy_v1.json")
            if takeover_policy.is_file():
                provenance_names.append(takeover_policy.name)
            for name in provenance_names:
                digest = collector.copy_asset(Path(run_dir) / name, "provenance/" + name)
                collector.metadata["runtime"][name.replace(".json", "_sha256")] = digest
                if name == "takeover_policy_v1.json":
                    collector.metadata.setdefault("capture", {}).update({
                        "takeover_policy": "provenance/" + name,
                        "takeover_policy_sha256": digest,
                    })
            if world_observer_stream is not None:
                world_schema = collector.metadata["runtime"]["world_observer_schema"]
                archive_relative = "provenance/{}.jsonl.zst".format(world_schema)
                source_sha, archive_sha = collector.archive_asset_zstd(
                    Path(world_observer_stream), archive_relative)
                collector.metadata["runtime"].update({
                    "world_observer_sha256": source_sha,
                    "world_observer_archive_path": archive_relative,
                    "world_observer_archive_sha256": archive_sha,
                })
            if terminal_reason is not None:
                collector.copy_asset(Path(terminal_reason), "provenance/early_stop_reason.json")
                collector.copy_asset(Path(alignment_manifest),
                                     "provenance/early_stop_alignment_v1.json")
                collector.copy_asset(metric_jsonl, "provenance/metric_aligned_prefix_v1.jsonl")
    except Exception:
        collector.abort()
        raise
    route_geometry_asset = next(
        (value.get("route_geometry") for value in world_by_frame.values()
         if isinstance(value.get("route_geometry"), Mapping)),
        None,
    )
    last_heavy_time = float("-inf")
    try:
        for record in selected_rows:
            try:
                step = int(record["agent_step"])
                timestamp = float(record["carla_elapsed_seconds"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("metric record requires numeric agent_step/carla_elapsed_seconds") from exc
            plan = np.asarray(record.get("plan"), dtype=np.float32)
            if plan.shape != (6, 2):
                raise ValueError(f"row agent_step={step} plan must be 6x2")
            images: Dict[str, Any] = {}
            sensor_record = sensor_records.get(step)
            if sensor_record is not None:
                images = _camera_images(sensor_root, sensor_record)
            elif image_root is not None:
                images = _image_root_images(Path(image_root), step)
            if not images and synthetic_smoke:
                images = {"CAM_FRONT": np.zeros((1, 1, 3), dtype=np.uint8)}
            heavy_due = timestamp - last_heavy_time + 1e-9 >= collector.heavy_period
            if production_sensor and heavy_due and frozenset(images) != _CAMERA_NAMES:
                raise ValueError(
                    f"production episode missing real six-camera payload at agent_step={step}"
                )
            state = record.get("state", {})
            if not isinstance(state, Mapping):
                state = {}
            location = state.get("location", [0.0, 0.0])
            if not isinstance(location, Sequence) or len(location) < 2:
                raise ValueError(f"state.location requires two coordinates at agent_step={step}")
            frame = _frame_with_explicit_timing(record)
            world_frame = frame.get("carla_world_frame")
            event = event_by_world.get(int(world_frame), []) if world_frame is not None else []
            teacher = synthetic_smoke_plan_offsets(plan) if synthetic_smoke else None
            shadow = shadow_by_world[int(world_frame)] if shadow_by_world else None
            if shadow is not None and frame.get("sensor_frame_ids") is None:
                frame["sensor_frame_ids"] = shadow["sensor_frame_ids"]
            world_observation = world_by_frame.get(int(world_frame)) if world_by_frame else None
            world_actor = (world_observation.get("actor_state")
                           if world_observation is not None else None)
            world_traffic = (world_observation.get("traffic_control")
                             if world_observation is not None else None)
            world_route = (world_observation.get("route_geometry")
                           if world_observation is not None else None)
            if route_geometry_asset is not None and collector._route_geometry is None:
                world_route = route_geometry_asset
            native_outputs = _native_student_outputs(record, metric_jsonl.parent)
            _copy_planner_asset(collector, native_outputs, record, metric_jsonl.parent)
            native_student_file = None
            native_reference = native_outputs
            if isinstance(record.get("native_cache_ref"), str):
                native_student_file = _native_cache_path(record["native_cache_ref"], metric_jsonl.parent)
                # The large replay tensors are copied once into the canonical raw
                # student file. EpisodeCollector adds only this small trajectory
                # field; compact profiles keep their legacy reference mapping.
                native_reference = {"planning_trajectory": native_outputs["planning_trajectory"]}
            # Runtime references belong to experiment results; raw keeps its own
            # immutable student file and planner assets.
            frame.pop("native_cache_ref", None)
            frame.pop("native_capture_profile", None)
            collector.observe(
                frame,
                images=images,
                privileged_gt={"ego_xy": [float(location[0]), float(location[1])]},
                teacher=teacher,
                teacher_shadow=shadow,
                event=event,
                actor_state=(world_actor if world_by_frame else
                             _optional_capability(record, "actor_state")),
                traffic_control=(world_traffic if world_by_frame else
                                 _optional_capability(record, "traffic_control")),
                route_geometry=(world_route if world_by_frame else
                                _optional_capability(record, "route_geometry")),
                reference_outputs=native_reference,
                native_student_file=native_student_file,
            )
            if heavy_due:
                last_heavy_time = timestamp
    except Exception:
        collector.abort()
        raise
    if recovering:
        collector.copy_asset(Path(event_timeline), "provenance/event_timeline_v1.jsonl")
        collector.metadata["runtime"]["planning_cache_recovery"].update({
            "source_forward_count": len(rows), "teacher_controlled_frame_count": len(takeover_frames),
            "selected_frame_count": len(selected_rows)})
    native_cache_root = metric_jsonl.parent / "record" / "native_cache_v1"
    native_cache_manifest_copied = False
    native_cache_manifest_sha = None
    if any(isinstance(item.get("native_cache_ref"), str) for item in selected_rows):
        manifest = native_cache_root / "manifest.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise FileNotFoundError("native capture manifest missing: {}".format(manifest))
        native_cache_manifest_sha = collector.copy_asset(
            manifest, "provenance/native_cache_manifest.json")
        collector.metadata.setdefault("student", {}).setdefault("native_capture", {}).update({
            "source_manifest": "provenance/native_cache_manifest.json",
            "source_manifest_sha256": native_cache_manifest_sha,
        })
        native_cache_manifest_copied = True
    try:
        if not recovering:
            collector.capture_model_inputs(
                selected_rows, [sensor_records[step] for step in
                                    (int(item["agent_step"]) for item in selected_rows)
                                    if step in sensor_records], sensor_root,
                require_complete=(
                    capture_mode == "live_runtime_posthoc_writer"
                    and not synthetic_smoke
                    and collector.metadata.get("student", {}).get("runner_variant") ==
                    "amp_mixed"))
        attached = False
        if collect_supervision:
            from .supervision.finalize import attach_supervision
            attached = attach_supervision(collector, sensor_root / "supervision_v1", selected_rows,
                                          Path(__file__).resolve().parents[3])
        if supervision_required and not attached:
            raise ValueError("required official supervision capture is missing")
        episode = collector.finalize()
        if native_cache_manifest_copied and not recovering:
            if native_cache_root.is_symlink():
                raise ValueError("native capture cache root became a symlink")
            shutil.rmtree(native_cache_root)
            (metric_jsonl.parent / "native_cache_retention.json").write_text(
                json.dumps({
                    "schema_version": "native_cache_retention_v1",
                    "status": "RETIRED_AFTER_RAW_IMPORT",
                    "raw_episode": str(episode),
                    "source_manifest_sha256": native_cache_manifest_sha,
                }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return episode
    except Exception:
        collector.abort()
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric_jsonl", type=Path)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("--route-id", default="smoke")
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--sensor-stream", type=Path)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--teacher-shadow-stream", type=Path,
                        help="versioned Teacher control sidecar for real collection")
    parser.add_argument("--world-observer-stream", type=Path,
                        help="20 Hz read-only CARLA actor/traffic/route sidecar")
    parser.add_argument("--event-timeline", type=Path,
                        help="runtime event_timeline_v1.jsonl joined by CARLA world frame")
    parser.add_argument(
        "--capture-mode",
        choices=("live_runtime_posthoc_writer", "offline_metric_reconstruction"),
        default="offline_metric_reconstruction",
    )
    parser.add_argument("--takeover-mode", choices=("off", "teacher_2s"),
                        help="recorded control mode; required for live capture")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--project-seed", type=int,
                        help="required for offline reconstruction without a recorded seed manifest")
    parser.add_argument("--episode-role", choices=("failure", "anchor", "evaluation"), default="evaluation")
    parser.add_argument("--terminal-reason", type=Path,
                        help="verified early_stop_reason.json for a censored closed-loop episode")
    parser.add_argument("--alignment-manifest", type=Path,
                        help="exact-byte bounded-tail alignment ledger for the censored episode")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    target = build(
        args.metric_jsonl,
        args.raw_root,
        route_id=args.route_id,
        episode_id=args.episode_id,
        image_root=args.image_root,
        sensor_stream=args.sensor_stream,
        synthetic_smoke=args.synthetic_smoke,
        teacher_shadow_stream=args.teacher_shadow_stream,
        world_observer_stream=args.world_observer_stream,
        event_timeline=args.event_timeline,
        capture_mode=args.capture_mode,
        takeover_mode=args.takeover_mode,
        run_dir=args.run_dir,
        episode_role=args.episode_role,
        project_seed=args.project_seed,
        terminal_reason=args.terminal_reason,
        alignment_manifest=args.alignment_manifest,
    )
    episode_meta = json.loads((target / "episode.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "status": "PASS", "episode": str(target),
        "capture_mode": args.capture_mode,
        "teacher_version": episode_meta.get("teacher", {}).get("teacher_version"),
        "control_authority": episode_meta.get("control_authority"),
        "manifest_status": json.loads((target / "manifest.json").read_text()).get("status"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
