"""Train an M1.5 UniAD regression branch with cached motion perturbations.

The script keeps the recorded Teacher takeover samples and adds deterministic
geometric perturbations derived from the motion_planner_replay boundary. The
environment term is an explicit future-actor clearance proxy; final acceptance
remains the official competition_v1 closed-loop score.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.onsite_common.configuration import ProjectConfig
from src.onsite_common.posttraining.engine.checkpoints import (
    CheckpointLineage, register_candidate, sha256_file)
from src.onsite_common.posttraining.v1.artifacts import write_json
from src.onsite_uniad.collection.native_capture import load_payload, load_planner_pos
from src.onsite_uniad.training.perturbation import (
    ChauffeurNetPerturbation, PerturbationKind)
from src.onsite_uniad.training.posttraining_adapter import UniADPostTrainingAdapter

ROOT = Path(__file__).resolve().parents[3]
# The perturbation experiment always starts from the official UniAD M0.
# Keeping the digest here prevents an old M1/M1.5 checkpoint from silently
# becoming the parent of a nominally reproducible ablation.
OFFICIAL_M0_SHA256 = "8c6fb898033ef62e0f20a45ff68d554c131c0b58ca405d57bb5bfa4af1f8dcb0"
SOURCE_MANIFEST_SCHEMA = "uniad_motion_perturbation_sources_v1"
DATASET_SCHEMA = "uniad_perturbation_dataset_v2"
KIND_CYCLE = (
    PerturbationKind.LATERAL,
    PerturbationKind.LONGITUDINAL,
    PerturbationKind.HEADING,
    PerturbationKind.COMBINED_POSE,
    PerturbationKind.STUDENT_RESIDUAL,
)
# This proxy deliberately avoids a fixed route-centerline penalty. Legal
# overtaking/borrowing can leave the centerline while remaining safe; the
# future actor geometry is the only environment-derived term.
ENVIRONMENT_PROXY_KIND = "offline_future_actor_clearance_v3"
ENVIRONMENT_PROXY_TERMS = (
    "future_actor_clearance",
)


def _resolve_official_m0_checkpoint(project: ProjectConfig,
                                    requested: Optional[Path]) -> Tuple[Path, str]:
    """Resolve and bind the one legal parent checkpoint for this experiment."""
    official = project.official_checkpoint("uniad").resolve(strict=True)
    candidate = (requested if requested is not None else official).resolve(strict=True)
    if candidate != official:
        raise ValueError(
            "perturbation training must start from the official UniAD M0 checkpoint; "
            "historical M1/M1.5 checkpoints are not accepted")
    digest = sha256_file(official)
    if digest != OFFICIAL_M0_SHA256:
        raise ValueError(
            "official UniAD M0 checkpoint SHA-256 drift: expected {}, got {}".format(
                OFFICIAL_M0_SHA256, digest))
    return official, digest


def _resolve_sequential_parent(requested: Optional[Path], *, stage: str) -> Tuple[Path, str]:
    """Resolve a registered M1 parent derived from the official UniAD M0."""
    if requested is None:
        raise ValueError(
            "{} requires --parent-checkpoint pointing to a registered M1 candidate".format(stage))
    checkpoint = requested.resolve(strict=True)
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise ValueError("{} parent checkpoint must be a regular file".format(stage))
    candidate_record = checkpoint.parent / "candidate.json"
    record = _json_file(candidate_record)
    lineage = record.get("lineage")
    if not isinstance(lineage, Mapping):
        raise ValueError("{} parent candidate has no lineage".format(stage))
    source_sha = str(lineage.get("source_checkpoint_sha256", ""))
    loss_source = str(lineage.get("loss_source", ""))
    if source_sha != OFFICIAL_M0_SHA256:
        raise ValueError(
            "{} parent must be derived from the official UniAD M0".format(stage))
    if stage == "paper_m2":
        paper_m1_parent = "paper_m1" in loss_source
        teacher_m1_parent = (
            loss_source.startswith("masked_imitation_mse")
            and lineage.get("trainable_scope") == "planning_head.reg_branch"
            and lineage.get("training_data_kind") == "real_closed_loop"
            and lineage.get("student_model") == "uniad"
        )
        if not (paper_m1_parent or teacher_m1_parent):
            raise ValueError(
                "paper_m2 parent must be a paper_m1 or pure Teacher-imitation "
                "planning_head.reg_branch candidate"
            )
    if stage == "paper_m1" and "imitation" not in loss_source:
        raise ValueError("paper_m1 parent must be a Teacher imitation candidate")
    digest = sha256_file(checkpoint)
    recorded_digest = str(record.get("checkpoint_sha256", ""))
    if recorded_digest and recorded_digest != digest:
        raise ValueError("{} parent checkpoint does not match candidate record".format(stage))
    return checkpoint, digest


def _resolve_paper_m1_parent(requested: Optional[Path]) -> Tuple[Path, str]:
    """Resolve an M1 candidate for the sequential ChauffeurNet M2 ablation."""
    return _resolve_sequential_parent(requested, stage="paper_m2")


def _episode_relative_path(episode: Path) -> Tuple[Path, Path]:
    """Resolve one immutable episode without guessing a historical path."""
    resolved = episode.resolve(strict=True)
    allowed_roots = (ROOT / "data/raw/posttraining_v1", ROOT / "data/posttraining/b")
    for allowed in allowed_roots:
        try:
            resolved.relative_to(allowed)
        except ValueError:
            continue
        return resolved.relative_to(ROOT), resolved
    raise ValueError("episode must be under data/raw/posttraining_v1 or data/posttraining/b")


def _json_file(path: Path) -> Mapping[str, object]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("manifest input must be a regular file: {}".format(path))
    value = json.loads(path.read_text())
    if not isinstance(value, Mapping):
        raise ValueError("manifest must contain a JSON object: {}".format(path))
    return value


def _source_cache_provenance(episode: Path, expected_checkpoint_sha256: Optional[str] = None) -> Dict[str, object]:
    """Verify the raw/native cache boundary and return portable provenance."""
    relative, episode = _episode_relative_path(episode)
    episode_json_path = episode / "episode.json"
    raw_manifest_path = episode / "manifest.json"
    native_manifest_path = episode / "provenance/native_cache_manifest.json"
    metadata = _json_file(episode_json_path)
    raw_manifest = _json_file(raw_manifest_path)
    native_manifest = _json_file(native_manifest_path)
    if raw_manifest.get("schema_version") != "posttraining_v1" or raw_manifest.get("status") != "complete":
        raise ValueError("motion source episode is not complete immutable raw: {}".format(episode))
    student = metadata.get("student", {})
    if (not isinstance(student, Mapping)
            or student.get("capture_profile") != "motion_planner_replay"
            or student.get("checkpoint_sha256") is None):
        raise ValueError("episode is not a motion_planner_replay source: {}".format(episode))
    source_checkpoint_sha256 = str(student["checkpoint_sha256"])
    if expected_checkpoint_sha256 is not None and source_checkpoint_sha256 != expected_checkpoint_sha256:
        raise ValueError(
            "native replay producer checkpoint does not match official M0: {} (expected {})".format(
                source_checkpoint_sha256, expected_checkpoint_sha256))
    boundaries = native_manifest.get("boundaries")
    required_boundaries = {
        "motion_replay": True, "motion_track_box_frame": "lidar", "planner_replay": True}
    if (native_manifest.get("schema_version") != "native_cache_v1"
            or native_manifest.get("capture_profile") != "motion_planner_replay"
            or not isinstance(boundaries, Mapping)
            or any(boundaries.get(key) != value for key, value in required_boundaries.items())):
        raise ValueError("native cache manifest is not the required motion/planner boundary: {}".format(native_manifest_path))
    if native_manifest.get("compression") != "none":
        raise ValueError("compressed motion cache is not accepted for native replay: {}".format(native_manifest_path))
    frames = native_manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("native cache manifest has no frame list: {}".format(native_manifest_path))
    frame_paths = {str(row.get("path")) for row in frames if isinstance(row, Mapping)}
    raw_files = raw_manifest.get("files")
    if not isinstance(raw_files, list):
        raise ValueError("raw manifest files must be a list: {}".format(raw_manifest_path))
    raw_entries = {str(row.get("file")): row for row in raw_files
                   if isinstance(row, Mapping) and row.get("file")}
    npz_files = sorted((episode / "student").glob("*.npz"))
    if not npz_files:
        raise ValueError("motion source episode has no selected NPZ frames: {}".format(episode))
    for path in npz_files:
        name = path.name
        if path.is_symlink() or not path.is_file():
            raise ValueError("motion cache frame must be a regular file: {}".format(path))
        if name not in frame_paths:
            raise ValueError("motion frame is absent from native cache manifest: {}".format(path))
        entry = raw_entries.get("student/" + name)
        if entry is None or int(entry.get("size", -1)) != path.stat().st_size:
            raise ValueError("motion frame is absent or size-unbound in raw manifest: {}".format(path))
    identity = metadata.get("identity", {})
    if (not isinstance(identity, Mapping) or not identity.get("episode_id")
            or not identity.get("route_id")):
        raise ValueError("episode identity/route_id is missing: {}".format(episode_json_path))
    return {
        "episode_path": str(relative),
        "episode_id": str(identity["episode_id"]),
        "route_id": str(identity["route_id"]),
        "capture_profile": student["capture_profile"],
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "episode_json_sha256": sha256_file(episode_json_path),
        "raw_manifest_sha256": sha256_file(raw_manifest_path),
        "native_cache_manifest": "provenance/native_cache_manifest.json",
        "native_cache_manifest_sha256": sha256_file(native_manifest_path),
        "native_cache_schema": native_manifest["schema_version"],
        "native_cache_frame_count": len(frames),
        "selected_npz_count": len(npz_files),
        "selected_npz": [],
    }


def _episode_manifest_inputs(
    episodes: Sequence[Path],
    manifest_path: Optional[Path],
    expected_checkpoint_sha256: Optional[str] = None,
) -> Tuple[List[Path], Optional[Dict[str, object]]]:
    """Resolve explicit CLI/source-manifest episodes and reject duplicates."""
    if manifest_path is not None and episodes:
        raise ValueError("--episode and --episode-manifest cannot be combined")
    source_manifest = None
    if manifest_path is not None:
        manifest_path = manifest_path.resolve(strict=True)
        manifest_path.relative_to(ROOT)
        source_manifest = dict(_json_file(manifest_path))
        if source_manifest.get("schema_version") != SOURCE_MANIFEST_SCHEMA:
            raise ValueError("unsupported perturbation source manifest schema")
        rows = source_manifest.get("episodes")
        if not isinstance(rows, list) or not rows:
            raise ValueError("source manifest episodes must be a nonempty list")
        episodes = [ROOT / str(row["path"]) for row in rows
                    if isinstance(row, Mapping) and isinstance(row.get("path"), str)]
        if len(episodes) != len(rows):
            raise ValueError("source manifest episode entries require path")
        source_manifest["path"] = str(manifest_path.relative_to(ROOT))
        source_manifest["sha256"] = sha256_file(manifest_path)
    if not episodes:
        raise ValueError("explicit --episode or --episode-manifest is required")
    resolved = []
    seen = set()
    for episode in episodes:
        _, path = _episode_relative_path(Path(episode))
        provenance = _source_cache_provenance(
            path, expected_checkpoint_sha256=expected_checkpoint_sha256)
        key = provenance["episode_id"]
        if key in seen:
            raise ValueError("duplicate perturbation episode: {}".format(key))
        seen.add(key)
        resolved.append(path)
    return resolved, source_manifest


def _resolve_phase_epochs(training_mode: str, epochs: int,
                          phase1_epochs: Optional[int], phase2_epochs: Optional[int]) -> Tuple[int, int]:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if training_mode in ("joint", "paper_m1", "paper_m2"):
        if phase1_epochs is not None or phase2_epochs is not None:
            raise ValueError("phase epoch options require --training-mode staged")
        return 0, epochs
    if training_mode != "staged":
        raise ValueError("unknown training mode: {}".format(training_mode))
    if phase1_epochs is None and phase2_epochs is None:
        phase1_epochs, phase2_epochs = epochs // 2, epochs - epochs // 2
    elif phase1_epochs is None:
        phase1_epochs = epochs - int(phase2_epochs)
    elif phase2_epochs is None:
        phase2_epochs = epochs - int(phase1_epochs)
    phase1_epochs, phase2_epochs = int(phase1_epochs), int(phase2_epochs)
    if phase1_epochs <= 0 or phase2_epochs <= 0 or phase1_epochs + phase2_epochs != epochs:
        raise ValueError("staged phase epochs must be positive and sum to epochs")
    return phase1_epochs, phase2_epochs


def _valid_teacher_rows(sample) -> np.ndarray:
    """Return finite, fully masked Teacher takeover rows only.

    A takeover episode can contain failed clips and explicit M0 anchor rows.
    They are never silently relabelled as Teacher supervision.  Invalid rows
    are filtered from the base objective and from perturbation generation.
    """
    if getattr(sample, "sample_role", None) != "teacher_takeover":
        raise ValueError("perturbation base data requires sample_role=teacher_takeover")
    anchor_mask = getattr(sample, "anchor_mask", None)
    if anchor_mask is not None and np.asarray(anchor_mask, dtype=bool).any():
        raise ValueError("M0 anchor rows cannot enter Teacher takeover perturbation training")
    features = np.asarray(sample.features)
    targets = np.asarray(sample.targets)
    masks = np.asarray(sample.masks)
    if (features.ndim != 2 or targets.ndim != 3 or masks.shape != targets.shape[:2]
            or len(features) != len(targets)):
        raise ValueError("Teacher takeover sample shapes are invalid")
    if masks.dtype != np.bool_:
        masks = masks.astype(bool)
    valid = masks.all(axis=1)
    valid &= np.isfinite(features).all(axis=1)
    valid &= np.isfinite(targets).all(axis=(1, 2))
    if not valid.any():
        raise ValueError("Teacher takeover episode has no valid fully-masked rows")
    return valid


@dataclass
class PerturbationExample:
    feature: np.ndarray
    target_native: np.ndarray
    target_forward_right: np.ndarray
    actor_xy: np.ndarray
    actor_radius: np.ndarray
    route_xy: np.ndarray
    sample_id: str
    kind: str
    source_path: str
    source_sha256: str
    perturbation: Mapping[str, object]
    target_route_progress: float = 0.0
    future_actor_xy: Optional[np.ndarray] = None
    future_actor_mask: Optional[np.ndarray] = None
    future_actor_radius: Optional[np.ndarray] = None


def _route_local(episode: Path, state: Mapping[str, object]) -> np.ndarray:
    route = np.load(episode / "route_geometry_v1.npz", allow_pickle=False)["waypoint_xyz"][:, :2]
    location = np.asarray(state["location"], dtype=np.float64)[:2]
    forward = np.asarray(state["forward_vector"], dtype=np.float64)[:2]
    right = np.asarray(state["right_vector"], dtype=np.float64)[:2]
    delta = route - location
    local = np.stack([delta @ forward, delta @ right], axis=1)
    if not np.isfinite(local).all():
        raise ValueError("route geometry contains nonfinite local points")
    return local.astype(np.float32)


def _route_progress(points: np.ndarray, route_xy: np.ndarray) -> np.ndarray:
    """Project points onto a local route polyline and return arc progress."""
    points = np.asarray(points, dtype=np.float64)
    route = np.asarray(route_xy, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(1, 2)
    if route.ndim != 2 or route.shape[0] < 2:
        return np.zeros(len(points), dtype=np.float32)
    segments = route[1:] - route[:-1]
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    safe = np.maximum(np.sum(segments * segments, axis=1), 1e-8)
    delta = points[:, None, :] - route[None, :-1, :]
    projection = np.clip(np.sum(delta * segments[None, :, :], axis=-1) / safe[None, :], 0.0, 1.0)
    projected = route[None, :-1, :] + projection[..., None] * segments[None, :, :]
    distance = np.sum((points[:, None, :] - projected) ** 2, axis=-1)
    selected = np.argmin(distance, axis=1)
    progress = cumulative[selected] + projection[np.arange(len(points)), selected] * lengths[selected]
    origin = int(np.argmin(np.sum(route * route, axis=1)))
    return (progress - cumulative[origin]).astype(np.float32)


def _load_future_actor_geometry(
    episode: Path,
    timeline: pd.DataFrame,
    index: int,
    horizon_seconds: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build future actor positions in the current ego forward/right frame.

    This uses immutable actor_state_stream_v1.parquet. Missing actor/time
    matches remain masked; no actor is extrapolated from a later observation.
    """
    stream = episode / "actor_state_stream_v1.parquet"
    if not stream.is_file():
        return (np.zeros((len(horizon_seconds), 0, 2), dtype=np.float32),
                np.zeros((len(horizon_seconds), 0), dtype=bool),
                np.zeros((0,), dtype=np.float32))
    required = {"agent_step", "carla_elapsed_seconds", "actor_id", "is_ego",
                "x", "y", "bbox_extent_x", "bbox_extent_y"}
    frame = pd.read_parquet(stream)
    if not required.issubset(frame.columns):
        missing = sorted(required - set(frame.columns))
        raise ValueError("actor state stream missing fields: {}".format(missing))
    row = timeline.iloc[index]
    now = float(row["carla_elapsed_seconds"])
    state = row["state"]
    location = np.asarray(state["location"], dtype=np.float64)[:2]
    forward = np.asarray(state["forward_vector"], dtype=np.float64)[:2]
    right = np.asarray(state["right_vector"], dtype=np.float64)[:2]
    current = frame[(frame["agent_step"] == int(row["agent_step"])) & (~frame["is_ego"].astype(bool))]
    if current.empty:
        return (np.zeros((len(horizon_seconds), 0, 2), dtype=np.float32),
                np.zeros((len(horizon_seconds), 0), dtype=bool),
                np.zeros((0,), dtype=np.float32))
    actor_ids = [int(value) for value in current["actor_id"].tolist()]
    actor_ids = list(dict.fromkeys(actor_ids))
    positions = np.zeros((len(horizon_seconds), len(actor_ids), 2), dtype=np.float32)
    masks = np.zeros((len(horizon_seconds), len(actor_ids)), dtype=bool)
    radii = np.zeros((len(actor_ids),), dtype=np.float32)
    grouped = {int(actor_id): values.sort_values("carla_elapsed_seconds")
               for actor_id, values in frame[~frame["is_ego"].astype(bool)].groupby("actor_id")}
    for actor_index, actor_id in enumerate(actor_ids):
        actor_now = current[current["actor_id"] == actor_id].iloc[0]
        extent_x = max(float(actor_now["bbox_extent_x"]), 0.1)
        extent_y = max(float(actor_now["bbox_extent_y"]), 0.1)
        radii[actor_index] = float(np.sqrt(extent_x * extent_x + extent_y * extent_y) + 0.6)
        values = grouped.get(actor_id)
        if values is None:
            continue
        times = values["carla_elapsed_seconds"].to_numpy(dtype=np.float64)
        for horizon_index, offset in enumerate(horizon_seconds):
            target = now + float(offset)
            position = int(np.searchsorted(times, target, side="left"))
            candidates = [value for value in (position - 1, position)
                          if 0 <= value < len(times)]
            if not candidates:
                continue
            selected = min(candidates, key=lambda value: abs(float(times[value]) - target))
            if abs(float(times[selected]) - target) > 0.026:
                continue
            actor = values.iloc[selected]
            delta = np.asarray([float(actor["x"]), float(actor["y"])], dtype=np.float64) - location
            positions[horizon_index, actor_index] = np.asarray(
                [float(delta @ forward), float(delta @ right)], dtype=np.float32)
            masks[horizon_index, actor_index] = True
    return positions, masks, radii


def _build_native_replay_heads(adapter: UniADPostTrainingAdapter):
    """Build frozen native MotionHead and PlanningHead for cache-bound replay."""
    from mmcv import Config
    from mmcv.models.builder import build_head
    config = Config.fromfile(str(adapter.native_config))
    motion_cfg = config.model.motion_head.copy()
    motion_cfg.anchor_info_path = str(adapter.root / "third_party/upstream/Bench2DriveZoo/data/others/b2d_motion_anchor_infos_mode6.pkl")
    motion = build_head(motion_cfg).eval()
    motion.load_state_dict({key[len("motion_head."):]: value for key, value in adapter.state.items()
                            if key.startswith("motion_head.")}, strict=True)
    planning = build_head(config.model.planning_head.copy()).eval()
    planning.load_state_dict({key[len("planning_head."):]: value for key, value in adapter.state.items()
                              if key.startswith("planning_head.")}, strict=True)
    feature = []
    planning.reg_branch.register_forward_pre_hook(lambda module, args: feature.append(args[0].detach().float().cpu()))
    return motion, planning, feature


def _native_replay_feature(motion, planning, feature_capture, payload, episode, augmenter,
                           spec, raw_teacher, route, actor_xy_right, actor_yaw_right,
                           device):
    """Replay MotionHead and PlanningHead after a geometric ego perturbation."""
    from mmcv.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
    def tensor(name, dtype=None):
        value = torch.from_numpy(np.asarray(payload[name]))
        return value.to(device=device, dtype=dtype) if dtype is not None else value.to(device)
    boxes = np.asarray(payload["motion_track_boxes"], dtype=np.float32).copy()
    labels = np.asarray(payload["motion_track_labels"], dtype=np.int64)
    bbox_index = np.asarray(payload["motion_track_bbox_index"], dtype=np.int64)
    mask = np.asarray(payload["motion_track_mask"], dtype=bool)
    if boxes.ndim != 2 or boxes.shape[1] < 7 or len(boxes) < 2:
        raise ValueError("cached MotionHead boxes must contain scene actors plus final SDC")
    if len(labels) != len(boxes) or len(bbox_index) != len(boxes):
        raise ValueError("cached MotionHead metadata does not bind boxes")
    if len(mask) != len(boxes) - 1:
        raise ValueError("cached MotionHead mask must bind preceding actor rows")
    if int(labels[-1]) != 0 or int(bbox_index[-1]) != 0:
        raise ValueError("cached MotionHead final row is not the native SDC row")
    transformed = augmenter.apply(spec, teacher_trajectory_xy=raw_teacher,
                                  route_xy=route, actor_xy=actor_xy_right,
                                  actor_yaw_rad=actor_yaw_right)
    if len(transformed.actor_xy) != len(boxes) - 1:
        raise ValueError("cached SDC row is not the final MotionHead box")
    boxes[:-1, 0] = transformed.actor_xy[:, 0]
    boxes[:-1, 1] = -transformed.actor_xy[:, 1]
    boxes[:-1, 6] = -transformed.actor_yaw_rad
    box_object = LiDARInstance3DBoxes(torch.from_numpy(boxes).to(device), box_dim=boxes.shape[1],
                                       origin=(0.5, 0.5, 0.0))
    entry = (box_object, tensor("motion_track_scores"), tensor("motion_track_labels", torch.long),
             tensor("motion_track_bbox_index", torch.long), tensor("motion_track_mask", torch.bool))
    with torch.inference_mode():
        motion_out = motion(tensor("planner_bev_embed", torch.float32),
                            tensor("motion_track_query", torch.float32),
                            tensor("motion_lane_query", torch.float32),
                            tensor("motion_lane_query_pos", torch.float32), [entry])
        planner_pos = torch.from_numpy(load_planner_pos(
            episode / "student", payload["planner_bev_pos_sha256"])).to(device=device, dtype=torch.float32)
        feature_capture.clear()
        planning(tensor("planner_bev_embed", torch.float32),
                 tensor("planner_occ_mask", torch.long) if bool(payload["planner_occ_mask_present"].item()) else None,
                 planner_pos, motion_out["traj_query"][:, :, -1], motion_out["track_query"][:, -1],
                 tensor("planner_command", torch.long).reshape(-1))
    if len(feature_capture) != 1:
        raise ValueError("native PlanningHead replay did not expose exactly one regression feature")
    return feature_capture[-1].reshape(-1).numpy().astype(np.float32), transformed


def _dry_run_one_frame(adapter: UniADPostTrainingAdapter, episode: Path) -> Dict[str, object]:
    """Validate one cached frame through the real native head boundary.

    The zero transform must reproduce the recorded planning attention feature;
    a nonzero transform must change that feature. This deliberately performs
    one MotionHead and PlanningHead replay only and never writes an artifact.
    """
    sample = adapter.read_episode(episode, adapter._project_training_data)
    timeline = pd.read_parquet(episode / "timeline.parquet")
    paths = sorted((episode / "student").glob("*.npz"))
    if not paths:
        raise ValueError("motion replay cache is empty: {}".format(episode))
    path = paths[0]
    step = int(path.stem)
    by_step = {int(value): index for index, value in enumerate(timeline["agent_step"])}
    if step not in by_step:
        raise ValueError("motion cache step is absent from timeline: {}".format(path))
    index = by_step[step]
    with np.load(path, allow_pickle=False) as values:
        payload = {key: np.asarray(values[key]) for key in values.files}
    boxes = np.asarray(payload["motion_track_boxes"], dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] < 7 or len(boxes) < 2:
        raise ValueError("motion cache must contain scene actors plus final SDC")
    raw_teacher = sample.targets[index, :, ::-1].astype(np.float32)
    state = timeline.iloc[index]["state"]
    waypoints = np.load(episode / "route_geometry_v1.npz", allow_pickle=False)["waypoint_xyz"][:, :2]
    location = np.asarray(state["location"], dtype=np.float64)[:2]
    forward = np.asarray(state["forward_vector"], dtype=np.float64)[:2]
    right = np.asarray(state["right_vector"], dtype=np.float64)[:2]
    delta = waypoints - location
    route = np.stack([delta @ forward, delta @ right], axis=1).astype(np.float32)
    actors = boxes[:-1, :2].copy()
    actors[:, 1] *= -1.0
    actor_yaw = -boxes[:-1, 6].copy()
    augmenter = ChauffeurNetPerturbation()
    zero = augmenter.make_spec(PerturbationKind.COMBINED_POSE, sample_id="dry-run-zero",
                               longitudinal_m=0.0, lateral_m=0.0, yaw_rad=0.0)
    lateral = augmenter.make_spec(PerturbationKind.LATERAL, sample_id="dry-run-lateral",
                                  lateral_m=0.25)
    motion_head, planning_head, feature_capture = _build_native_replay_heads(adapter)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    motion_head.to(device)
    planning_head.to(device)
    zero_feature, _ = _native_replay_feature(
        motion_head, planning_head, feature_capture, payload, episode, augmenter,
        zero, raw_teacher, route, actors, actor_yaw, device)
    perturbed_feature, perturbed = _native_replay_feature(
        motion_head, planning_head, feature_capture, payload, episode, augmenter,
        lateral, raw_teacher, route, actors, actor_yaw, device)
    recorded = np.asarray(sample.features[index], dtype=np.float32)
    parity_max_abs = float(np.max(np.abs(zero_feature - recorded)))
    response_max_abs = float(np.max(np.abs(perturbed_feature - zero_feature)))
    if parity_max_abs > 0.01:
        raise ValueError("native replay feature parity failed: max_abs={}".format(parity_max_abs))
    if response_max_abs <= 1e-7:
        raise ValueError("native replay feature did not respond to box perturbation")
    return {
        "status": "DRY_RUN_PASS",
        "episode_id": episode.name,
        "agent_step": step,
        "npz": str(path),
        "motion_track_query_shape": list(payload["motion_track_query"].shape),
        "motion_lane_query_shape": list(payload["motion_lane_query"].shape),
        "motion_track_boxes_shape": list(payload["motion_track_boxes"].shape),
        "motion_track_mask_shape": list(payload["motion_track_mask"].shape),
        "sdc_row": int(len(boxes) - 1),
        "feature_shape": list(zero_feature.shape),
        "recorded_feature_parity_max_abs": parity_max_abs,
        "perturbed_feature_response_max_abs": response_max_abs,
        "perturbation": perturbed.metadata,
        "replay": "cached MotionHead boundary -> perturbed LiDAR boxes -> PlanningHead attention input",
        "writes": False,
    }


def _load_examples(adapter: UniADPostTrainingAdapter, episodes: Sequence[Path],
                   project_seed: int, perturbations_per_frame: int,
                   paper_style: bool = False,
                   source_checkpoint_sha256: Optional[str] = None) -> Tuple[
                       np.ndarray, np.ndarray, List[PerturbationExample], Dict[str, object]]:
    augmenter = ChauffeurNetPerturbation()
    motion_head, planning_head, feature_capture = _build_native_replay_heads(adapter)
    replay_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    motion_head.to(replay_device)
    planning_head.to(replay_device)
    base_features, base_targets = [], []
    perturbations: List[PerturbationExample] = []
    source_summary = []
    for episode_index, episode in enumerate(episodes):
        cache_source = _source_cache_provenance(
            episode,
            expected_checkpoint_sha256=(
                source_checkpoint_sha256 or adapter.checkpoint_sha256))
        sample = adapter.read_episode(episode, adapter._project_training_data)
        if sample.sample_role != "teacher_takeover":
            raise ValueError(
                "perturbation training accepts Teacher takeover episodes only; "
                "M0 anchors are not supervision: {}".format(episode)
            )
        quality_mask = _valid_teacher_rows(sample)
        timeline = pd.read_parquet(episode / "timeline.parquet")
        by_step = {int(step): index for index, step in enumerate(timeline["agent_step"])}
        npz_files = sorted((episode / "student").glob("*.npz"))
        if not npz_files:
            raise ValueError("motion replay cache is empty: {}".format(episode))
        selected_npz = []
        base_features.append(sample.features[quality_mask])
        base_targets.append(sample.targets[quality_mask])
        route_count = 0
        for file_index, path in enumerate(npz_files):
            step = int(path.stem)
            if step not in by_step:
                raise ValueError("motion cache step is absent from timeline: {}".format(path))
            index = by_step[step]
            if not bool(quality_mask[index]):
                continue
            with np.load(path, allow_pickle=False) as values:
                payload = {key: np.asarray(values[key]) for key in values.files}
            source_digest = sha256_file(path)
            raw_manifest = _json_file(episode / "manifest.json")
            entries = {str(row.get("file")): row for row in raw_manifest["files"]
                       if isinstance(row, Mapping) and row.get("file")}
            bound = entries.get("student/" + path.name)
            if bound is None or source_digest != bound.get("sha256"):
                raise ValueError("motion cache frame SHA mismatch: {}".format(path))
            selected_npz.append({
                "path": str(path.relative_to(ROOT)),
                "sha256": source_digest,
                "size": path.stat().st_size,
                "agent_step": step,
            })
            raw_teacher = sample.targets[index, :, ::-1].astype(np.float32)
            state = timeline.iloc[index]["state"]
            route = _route_local(episode, state)
            native_boxes = np.asarray(payload["motion_track_boxes"], dtype=np.float32)
            if native_boxes.ndim != 2 or len(native_boxes) < 2:
                raise ValueError("motion cache must contain scene actors plus final SDC")
            actors = native_boxes[:-1, :2].copy()
            actors[:, 1] *= -1.0
            actor_yaw = -native_boxes[:-1, 6].copy()
            radius = (0.5 * np.sqrt(np.maximum(native_boxes[:-1, 3], 0.1) ** 2
                                     + np.maximum(native_boxes[:-1, 4], 0.1) ** 2) + 0.6).astype(np.float32)
            future_actor_source, future_actor_mask, future_actor_radius = _load_future_actor_geometry(
                episode, timeline, index)
            student_raw = None
            if "planning_trajectory" in payload:
                student_raw = np.asarray(payload["planning_trajectory"], dtype=np.float32)[:, ::-1]
            rng = np.random.default_rng(
                int(project_seed) + 1009 * (episode_index + 1) + 9176 * (file_index + 1))
            effective_per_frame = 1 if paper_style else perturbations_per_frame
            for perturbation_index in range(effective_per_frame):
                kind = (PerturbationKind.TRAJECTORY_MIDPOINT if paper_style
                        else KIND_CYCLE[perturbation_index % len(KIND_CYCLE)])
                sample_id = "{}:step={}:perturbation={}".format(
                    episode.name, step, perturbation_index)
                if paper_style:
                    midpoint = max(1, min(len(raw_teacher) - 2, len(raw_teacher) // 2))
                    spec = augmenter.sample(
                        PerturbationKind.TRAJECTORY_MIDPOINT, rng,
                        sample_id=sample_id, anchor_index=midpoint)
                elif kind == PerturbationKind.STUDENT_RESIDUAL:
                    if student_raw is None:
                        raise ValueError("motion cache lacks planning_trajectory: {}".format(path))
                    student_steps = np.linalg.norm(np.diff(student_raw, axis=0), axis=1)
                    teacher_steps = np.linalg.norm(np.diff(raw_teacher, axis=0), axis=1)
                    valid_anchor = np.flatnonzero((student_steps > 1e-8) & (teacher_steps > 1e-8))
                    if len(valid_anchor):
                        spec = augmenter.student_residual_spec(
                            raw_teacher, student_raw, sample_id=sample_id,
                            anchor_index=int(valid_anchor[0]), clip=True)
                    else:
                        residual = student_raw[0] - raw_teacher[0]
                        spec = augmenter.make_spec(
                            PerturbationKind.STUDENT_RESIDUAL,
                            longitudinal_m=float(residual[0]), lateral_m=float(residual[1]),
                            yaw_rad=0.0, sample_id=sample_id, anchor_index=0, clip=True)
                elif not paper_style:
                    spec = augmenter.sample(kind, rng, sample_id=sample_id)
                feature, result = _native_replay_feature(
                    motion_head, planning_head, feature_capture, payload, episode, augmenter,
                    spec, raw_teacher, route, actors, actor_yaw, replay_device)
                future_scene = augmenter.apply(
                    spec, teacher_trajectory_xy=raw_teacher, route_xy=route,
                    actor_xy=future_actor_source)
                target_forward_right = result.target_trajectory_xy.astype(np.float32)
                target_progress = float(_route_progress(
                    target_forward_right[-1], result.route_xy)[0])
                perturbations.append(PerturbationExample(
                    feature=feature,
                    target_native=target_forward_right[:, ::-1].copy(),
                    target_forward_right=target_forward_right.copy(),
                    actor_xy=result.actor_xy if result.actor_xy is not None else np.zeros((0, 2), np.float32),
                    actor_radius=radius.copy(),
                    route_xy=result.route_xy if result.route_xy is not None else np.zeros((0, 2), np.float32),
                    sample_id=sample_id, kind=spec.kind.value,
                    source_path=str(path.relative_to(ROOT)),
                    source_sha256=source_digest,
                    perturbation=dict(result.metadata),
                    target_route_progress=target_progress,
                    future_actor_xy=(future_scene.actor_xy.astype(np.float32)
                                     if future_scene.actor_xy is not None
                                     else np.zeros((6, 0, 2), np.float32)),
                    future_actor_mask=future_actor_mask.copy(),
                    future_actor_radius=future_actor_radius.copy()))
            route_count += 1
        cache_source["selected_npz"] = selected_npz
        cache_source["selected_npz_count"] = len(selected_npz)
        source_summary.append({
            "episode": str(episode.relative_to(ROOT)),
            "episode_id": episode.name,
            "route_id": str(sample.provenance["route_id"]),
            "teacher_frame_count": int(len(sample.features)),
            "teacher_quality_frame_count": int(quality_mask.sum()),
            "teacher_quality_gate": "all_six_teacher_points_valid",
            "motion_cache_frame_count": int(route_count),
            "cache_provenance": cache_source,
        })
    if not perturbations:
        raise ValueError("no valid motion perturbation examples were generated")
    return (
        np.concatenate(base_features).astype(np.float32),
        np.concatenate(base_targets).astype(np.float32),
        perturbations,
        {"sources": source_summary, "kind_cycle": [kind.value for kind in KIND_CYCLE]},
    )


def _perturbation_group_key(example: PerturbationExample) -> str:
    """Return a stable episode/route key for stratified perturbation sampling."""
    path = Path(str(example.source_path))
    parts = path.parts
    if "student" in parts:
        return "/".join(parts[:parts.index("student")])
    # Prepared legacy rows may omit the native student directory. Their
    # sample_id still starts with the immutable episode identity.
    return str(example.sample_id).split(":step=", 1)[0]


def _perturbation_counts_by_source(
    perturbations: Sequence[PerturbationExample],
) -> Dict[str, int]:
    counts = {}
    for example in perturbations:
        key = _perturbation_group_key(example)
        counts[key] = counts.get(key, 0) + 1
    return {key: counts[key] for key in sorted(counts)}


def _select_paper_perturbations(
    perturbations: Sequence[PerturbationExample],
    base_count: int,
    ratio: float,
    seed: int,
) -> List[PerturbationExample]:
    """Select a deterministic ratio while preserving every source route.

    The old global choice could allocate zero perturbations to a route.  The
    first pass reserves one row per route; the remaining budget is allocated
    proportionally to each route's candidate count using largest remainder,
    with a seeded tie break.  Existing prepared datasets remain readable; the
    contract applies whenever a dataset is generated from native caches.
    """
    if not 0.0 < float(ratio) <= 1.0:
        raise ValueError("paper perturbation ratio must be in (0, 1]")
    target_count = max(1, int(round(float(base_count) * float(ratio))))
    if target_count > len(perturbations):
        raise ValueError(
            "paper perturbation ratio requests {} samples but only {} exist".format(
                target_count, len(perturbations)))
    groups = {}
    for index, example in enumerate(perturbations):
        groups.setdefault(_perturbation_group_key(example), []).append(index)
    keys = sorted(groups)
    if target_count < len(keys):
        raise ValueError(
            "paper perturbation ratio requests {} samples but {} routes require coverage".format(
                target_count, len(keys)))
    rng = np.random.default_rng(int(seed) + 7919)
    allocation = {key: 1 for key in keys}
    remaining = target_count - len(keys)
    if remaining:
        capacities = {key: len(groups[key]) - 1 for key in keys}
        total_capacity = sum(capacities.values())
        if remaining > total_capacity:
            raise ValueError("paper perturbation route allocation exceeds candidate capacity")
        exact = {key: (remaining * capacities[key] / total_capacity)
                 for key in keys}
        extra = {key: min(capacities[key], int(np.floor(exact[key]))) for key in keys}
        assigned = sum(extra.values())
        order = list(keys)
        rng.shuffle(order)
        order.sort(key=lambda key: exact[key] - np.floor(exact[key]), reverse=True)
        for key in order:
            if assigned >= remaining:
                break
            if extra[key] < capacities[key]:
                extra[key] += 1
                assigned += 1
        allocation = {key: 1 + extra[key] for key in keys}
    selected_indices = []
    for key in keys:
        selected_indices.extend(rng.choice(groups[key], size=allocation[key], replace=False).tolist())
    selected_indices.sort()
    return [perturbations[int(index)] for index in selected_indices]


def _proxy_loss(pred_native: torch.Tensor, examples: Sequence[PerturbationExample],
                device: torch.device) -> torch.Tensor:
    """Differentiable native replay proxy over the local 3-second horizon.

    Actor clearance uses future actor states when available. Route geometry
    is retained in the cache for compatibility and provenance, but is not a
    loss term because legal overtaking can leave the route centerline.
    """

    pred_fr = pred_native[..., [1, 0]]
    losses = []
    for index, example in enumerate(examples):
        points = pred_fr[index]
        local_terms = []
        future = example.future_actor_xy
        future_mask = example.future_actor_mask
        future_radius = example.future_actor_radius
        if (future is not None and future_mask is not None
                and future_radius is not None and np.asarray(future).ndim == 3
                and len(future)):
            actors = torch.as_tensor(future, dtype=points.dtype, device=device)
            mask = torch.as_tensor(future_mask, dtype=torch.bool, device=device)
            radius = torch.as_tensor(future_radius, dtype=points.dtype, device=device)
            distance = torch.sqrt(((points[:, None, :] - actors) ** 2).sum(dim=-1) + 1e-6)
            clearance = torch.relu(radius[None, :] + 0.8 - distance).pow(2)
            local_terms.append((clearance * mask.to(clearance.dtype)).sum()
                               / mask.to(clearance.dtype).sum().clamp_min(1.0))
        elif len(example.actor_xy):
            actors = torch.as_tensor(example.actor_xy, dtype=points.dtype, device=device)
            radius = torch.as_tensor(example.actor_radius, dtype=points.dtype, device=device)
            distance = torch.sqrt(((points[:, None, :] - actors[None, :, :]) ** 2).sum(dim=-1) + 1e-6)
            local_terms.append(torch.relu(radius[None, :] + 0.8 - distance).pow(2).mean())
        if not local_terms:
            local_terms.append(points.sum() * 0.0)
        losses.append(torch.stack(local_terms).mean())
    return torch.stack(losses).mean() if losses else pred_native.sum() * 0.0


def _calibrate_environment_proxy_normalizer(
    model: nn.Module, perturbation_x: torch.Tensor,
    examples: Sequence[PerturbationExample], device: torch.device) -> float:
    """Calibrate the proxy to a dimensionless, order-one M2 loss.

    The paper's environment losses are normalized raster losses. Our native
    replay proxy is expressed in squared metres, so applying w_env=1 to its
    raw value would dominate imitation by construction. Calibrating once at
    the frozen M1 parent keeps the paper weight while preserving the
    teacher-alignment scale throughout the run.
    """
    model.eval()
    with torch.no_grad():
        prediction = model(perturbation_x).reshape(-1, 6, 2).cumsum(dim=1)
        initial_proxy = float(_proxy_loss(prediction, examples, device).detach())
    if not np.isfinite(initial_proxy):
        raise FloatingPointError("nonfinite initial environment proxy")
    return max(initial_proxy, 1.0)


def _trajectory_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((prediction - target) ** 2).mean()


def _objective_for_phase(training_mode: str, phase: str,
                         base_loss: torch.Tensor, proxy_loss: torch.Tensor,
                         proxy_weight: float,
                         perturbation_loss: Optional[torch.Tensor] = None,
                         perturbation_weight: float = 0.0) -> torch.Tensor:
    # The joint ablation combines Teacher takeover imitation, perturbed-motion
    # imitation, and the closed-loop proxy. Staged phase 2 deliberately omits
    # the Teacher graph but keeps the latter two terms.
    proxy_term = proxy_weight * proxy_loss
    if training_mode == "paper_m1" and phase == "paper_m1":
        if perturbation_loss is None:
            raise ValueError("paper_m1 requires perturbation imitation loss")
        return base_loss + perturbation_weight * perturbation_loss
    if training_mode == "paper_m2" and phase == "paper_m2":
        if perturbation_loss is None:
            raise ValueError("paper_m2 requires perturbation imitation loss")
        return base_loss + perturbation_weight * perturbation_loss + proxy_term
    if training_mode == "joint" and phase == "joint":
        if perturbation_loss is None:
            raise ValueError("joint requires perturbation imitation loss")
        return base_loss + perturbation_weight * perturbation_loss + proxy_term
    if training_mode == "staged" and phase == "teacher_only":
        return base_loss
    if training_mode == "staged" and phase == "perturbation_proxy":
        if perturbation_loss is None:
            raise ValueError("staged phase 2 requires perturbation imitation loss")
        return perturbation_weight * perturbation_loss + proxy_term
    raise ValueError("invalid training mode/phase: {}/{}".format(training_mode, phase))




def _model_from_m0(adapter: UniADPostTrainingAdapter) -> nn.Module:
    """Create the trainable regression branch from the official M0 state."""
    model = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 12))
    prefix = "planning_head.reg_branch."
    branch = {
        key[len(prefix):]: value.detach().clone()
        for key, value in adapter.state.items()
        if key.startswith(prefix)
    }
    expected = set(model.state_dict())
    if set(branch) != expected:
        raise ValueError("official M0 lacks the expected planning regression branch")
    model.load_state_dict(branch, strict=True)
    return model




def _save_dataset(root: Path, dataset_dir: Path, base_features: np.ndarray,
                  base_targets: np.ndarray, perturbations: Sequence[PerturbationExample],
                  details: Mapping[str, object], parent_checkpoint: Path) -> Path:
    if dataset_dir.exists():
        raise FileExistsError(dataset_dir)
    dataset_dir.mkdir(parents=True)
    max_actors = max((len(item.actor_xy) for item in perturbations), default=0)
    max_future_actors = max(
        ((np.asarray(item.future_actor_xy).shape[1]
          if item.future_actor_xy is not None and np.asarray(item.future_actor_xy).ndim == 3
          else 0) for item in perturbations), default=0)
    max_route = max((len(item.route_xy) for item in perturbations), default=0)
    count = len(perturbations)
    actor_xy = np.zeros((count, max_actors, 2), np.float32)
    actor_radius = np.zeros((count, max_actors), np.float32)
    actor_mask = np.zeros((count, max_actors), bool)
    route_xy = np.zeros((count, max_route, 2), np.float32)
    route_mask = np.zeros((count, max_route), bool)
    future_actor_xy = np.zeros((count, 6, max_future_actors, 2), np.float32)
    future_actor_mask = np.zeros((count, 6, max_future_actors), bool)
    future_actor_radius = np.zeros((count, max_future_actors), np.float32)
    target_route_progress = np.zeros((count,), np.float32)
    perturbation_features = []
    perturbation_targets = []
    rows = []
    for index, item in enumerate(perturbations):
        perturbation_features.append(item.feature)
        perturbation_targets.append(item.target_native)
        actor_xy[index, :len(item.actor_xy)] = item.actor_xy
        actor_radius[index, :len(item.actor_radius)] = item.actor_radius
        actor_mask[index, :len(item.actor_xy)] = True
        route_xy[index, :len(item.route_xy)] = item.route_xy
        route_mask[index, :len(item.route_xy)] = True
        if item.future_actor_xy is not None and np.asarray(item.future_actor_xy).ndim == 3:
            future = np.asarray(item.future_actor_xy, dtype=np.float32)
            mask = np.asarray(item.future_actor_mask, dtype=bool)
            future_actor_xy[index, :, :future.shape[1]] = future
            future_actor_mask[index, :, :future.shape[1]] = mask
            future_actor_radius[index, :future.shape[1]] = np.asarray(
                item.future_actor_radius, dtype=np.float32)
        target_route_progress[index] = float(item.target_route_progress)
        rows.append({
            "index": index, "sample_id": item.sample_id, "kind": item.kind,
            "source_path": item.source_path, "source_sha256": item.source_sha256,
            "perturbation": dict(item.perturbation),
        })
    arrays = dataset_dir / "arrays.npz"
    np.savez_compressed(
        arrays, base_features=base_features, base_targets=base_targets,
        perturbations_features=np.stack(perturbation_features).astype(np.float32),
        perturbation_targets=np.stack(perturbation_targets).astype(np.float32),
        actor_xy=actor_xy, actor_radius=actor_radius, actor_mask=actor_mask,
        route_xy=route_xy, route_mask=route_mask,
        future_actor_xy=future_actor_xy, future_actor_mask=future_actor_mask,
        future_actor_radius=future_actor_radius,
        target_route_progress=target_route_progress)
    (dataset_dir / "perturbations_index.json").write_text(
        json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    source_rows = list(details.get("sources", []))
    motion_cache_manifest = {
        "schema_version": SOURCE_MANIFEST_SCHEMA,
        "kind": "native_motion_planner_replay",
        "parent_checkpoint_sha256": sha256_file(parent_checkpoint),
        "sources": [dict(row.get("cache_provenance", {})) for row in source_rows],
    }
    motion_cache_path = dataset_dir / "motion_cache_manifest.json"
    write_json(motion_cache_path, motion_cache_manifest)
    manifest = {
        "schema_version": DATASET_SCHEMA,
        "parent_checkpoint": str(parent_checkpoint),
        "parent_checkpoint_sha256": sha256_file(parent_checkpoint),
        "base_teacher_sample_count": int(len(base_features)),
        "perturbations_sample_count": int(count),
        "max_actor_count": int(max_actors),
        "max_future_actor_count": int(max_future_actors),
        "max_route_count": int(max_route),
        "details": dict(details),
        "motion_cache_manifest": {
            "path": motion_cache_path.name,
            "sha256": sha256_file(motion_cache_path),
            "schema_version": SOURCE_MANIFEST_SCHEMA,
        },
        "proxy_loss": {
            "enabled": bool(details.get("proxy_enabled", True)),
            "kind": ENVIRONMENT_PROXY_KIND,
            "terms": list(ENVIRONMENT_PROXY_TERMS),
            "competition_v1_or_chauffeurnet_closed_loop": False,
            "collision_clearance_margin_m": 0.8,
            "future_actor_source": "actor_state_stream_v1.parquet",
        },
        "perturbation_supervision": {
            "kind": "trajectory_imitation",
            "target_array": "perturbation_targets",
            "paper_midpoint_smoothing": bool(
                details.get("paper_m1", False) or details.get("paper_m2", False)),
        },
        "arrays": {"path": arrays.name, "sha256": sha256_file(arrays)},
    }
    write_json(dataset_dir / "manifest.json", manifest)
    return dataset_dir / "manifest.json"


def _load_prepared_dataset(path: Path) -> Tuple[Path, np.ndarray, np.ndarray,
                                                   List[PerturbationExample], Dict[str, object]]:
    """Load an immutable perturbation dataset after verifying every stored hash."""
    manifest_path = path.resolve(strict=True)
    if manifest_path.is_dir():
        manifest_path = (manifest_path / "manifest.json").resolve(strict=True)
    try:
        manifest_path.relative_to(ROOT / "data/posttraining/b")
    except ValueError as error:
        raise ValueError("prepared dataset must stay under data/posttraining/b") from error
    manifest = _json_file(manifest_path)
    if manifest.get("schema_version") not in {DATASET_SCHEMA, "uniad_perturbation_dataset_v1"}:
        raise ValueError("unsupported prepared perturbation dataset schema")
    if str(manifest.get("parent_checkpoint_sha256")) != OFFICIAL_M0_SHA256:
        raise ValueError("prepared perturbation dataset is not bound to official M0")
    arrays_meta = manifest.get("arrays")
    if not isinstance(arrays_meta, Mapping) or not isinstance(arrays_meta.get("path"), str):
        raise ValueError("prepared dataset has no array manifest")
    arrays_path = (manifest_path.parent / str(arrays_meta["path"])).resolve(strict=True)
    if str(arrays_meta.get("sha256", "")) != sha256_file(arrays_path):
        raise ValueError("prepared dataset arrays SHA-256 mismatch")
    index_path = (manifest_path.parent / "perturbations_index.json").resolve(strict=True)
    value = json.loads(index_path.read_text())
    if not isinstance(value, list):
        raise ValueError("prepared perturbations index must be a JSON list")
    rows = value
    with np.load(arrays_path, allow_pickle=False) as values:
        required = {
            "base_features", "base_targets", "perturbations_features", "perturbation_targets",
            "actor_xy", "actor_radius", "actor_mask", "route_xy", "route_mask",
        }
        if not required.issubset(values.files):
            raise ValueError("prepared dataset arrays are missing required fields")
        base_features = np.asarray(values["base_features"], dtype=np.float32).copy()
        base_targets = np.asarray(values["base_targets"], dtype=np.float32).copy()
        perturbation_features = np.asarray(values["perturbations_features"], dtype=np.float32).copy()
        perturbation_targets = np.asarray(values["perturbation_targets"], dtype=np.float32).copy()
        actor_xy = np.asarray(values["actor_xy"], dtype=np.float32).copy()
        actor_radius = np.asarray(values["actor_radius"], dtype=np.float32).copy()
        actor_mask = np.asarray(values["actor_mask"], dtype=bool).copy()
        route_xy = np.asarray(values["route_xy"], dtype=np.float32).copy()
        route_mask = np.asarray(values["route_mask"], dtype=bool).copy()
        if {"future_actor_xy", "future_actor_mask", "future_actor_radius", "target_route_progress"}.issubset(values.files):
            future_actor_xy = np.asarray(values["future_actor_xy"], dtype=np.float32).copy()
            future_actor_mask = np.asarray(values["future_actor_mask"], dtype=bool).copy()
            future_actor_radius = np.asarray(values["future_actor_radius"], dtype=np.float32).copy()
            target_route_progress = np.asarray(values["target_route_progress"], dtype=np.float32).copy()
        else:
            future_actor_xy = np.zeros((len(perturbation_features), 0, 2), dtype=np.float32)
            future_actor_mask = np.zeros((len(perturbation_features), 0), dtype=bool)
            future_actor_radius = np.zeros((len(perturbation_features), 0), dtype=np.float32)
            target_route_progress = np.zeros((len(perturbation_features),), dtype=np.float32)
    if (base_features.ndim != 2 or base_targets.ndim != 3
            or len(base_features) != len(base_targets)
            or perturbation_features.ndim != 2 or perturbation_targets.ndim != 3
            or len(perturbation_features) != len(perturbation_targets)
            or len(rows) != len(perturbation_features)):
        raise ValueError("prepared dataset array shapes are inconsistent")
    count = len(perturbation_features)
    perturbations = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError("prepared perturbation row must be an object")
        target_native = perturbation_targets[index]
        if not np.isfinite(perturbation_features[index]).all() or not np.isfinite(target_native).all():
            raise ValueError("prepared perturbation arrays contain nonfinite values")
        actor_keep = actor_mask[index]
        route_keep = route_mask[index]
        future_keep = future_actor_mask[index]
        target_forward_right = target_native[:, ::-1].copy()
        perturbations.append(PerturbationExample(
            feature=perturbation_features[index], target_native=target_native,
            target_forward_right=target_forward_right,
            actor_xy=actor_xy[index][actor_keep], actor_radius=actor_radius[index][actor_keep],
            route_xy=route_xy[index][route_keep], sample_id=str(row.get("sample_id", index)),
            kind=str(row.get("kind", "prepared")), source_path=str(row.get("source_path", "")),
            source_sha256=str(row.get("source_sha256", "")),
            perturbation=dict(row.get("perturbation", {})),
            target_route_progress=float(target_route_progress[index]),
            future_actor_xy=future_actor_xy[index], future_actor_mask=future_keep,
            future_actor_radius=future_actor_radius[index]))
    details = dict(manifest.get("details", {}))
    details["reused_prepared_dataset"] = True
    return manifest_path, base_features, base_targets, perturbations, details


def _metrics(model: nn.Module, base_x: torch.Tensor, base_y: torch.Tensor,
             perturbation_x: torch.Tensor, perturbation_y: torch.Tensor,
             examples: Sequence[PerturbationExample],
             device: torch.device) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        base_pred = model(base_x).reshape(-1, 6, 2).cumsum(dim=1)
        perturbation_pred = model(perturbation_x).reshape(-1, 6, 2).cumsum(dim=1)
        base_ade = float((base_pred - base_y).norm(dim=-1).mean())
        perturbation_ade = float((perturbation_pred - perturbation_y).norm(dim=-1).mean())
    with torch.enable_grad():
        proxy = float(_proxy_loss(perturbation_pred, examples, device).detach())
    return {
        "base_ade_m": base_ade,
        "perturbation_ade_m": perturbation_ade,
        "offline_environment_proxy": proxy,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="m1p5-perturb-6605-6611-20261005-v1")
    parser.add_argument("--m0-checkpoint", type=Path, default=None,
                        help="optional explicit path; it must be the official UniAD M0")
    parser.add_argument("--parent-checkpoint", type=Path, default=None,
                        help="sequential M1 parent for paper_m1/paper_m2; it must be derived from M0")
    parser.add_argument("--episode", dest="episodes", type=Path, action="append",
                        help="one explicit raw motion_planner_replay episode; repeat for more episodes")
    parser.add_argument("--episode-manifest", type=Path,
                        help="explicit JSON source manifest with schema uniad_motion_perturbation_sources_v1")
    parser.add_argument("--prepared-dataset", type=Path,
                        help="reuse an existing hash-bound perturbation dataset instead of replaying native caches")
    parser.add_argument("--training-mode", choices=("joint", "staged", "paper_m1", "paper_m2"), default="joint",
                        help="joint proxy, staged proxy, ChauffeurNet M1, or M2 environment loss")
    parser.add_argument("--phase1-epochs", type=int,
                        help="staged Teacher-only epochs; defaults to half of --epochs")
    parser.add_argument("--phase2-epochs", type=int,
                        help="staged perturbation/proxy epochs; defaults to the remainder")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--perturbations-per-frame", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--perturbation-weight", type=float, default=1.0,
                        help="weight of perturbed-motion imitation in joint/staged modes")
    parser.add_argument("--proxy-weight", type=float, default=1.0,
                        help="weight of the offline geometry/dynamics proxy")
    parser.add_argument("--paper-perturbation-ratio", type=float, default=0.1,
                        help="paper_m1 perturbation/Teacher sample ratio; default 1:10")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.perturbations_per_frame <= 0:
        raise ValueError("epochs and perturbations-per-frame must be positive")
    if args.prepared_dataset is not None and args.episode_manifest is None:
        raise ValueError("--prepared-dataset requires --episode-manifest for source binding")
    if args.prepared_dataset is not None and args.episodes:
        raise ValueError("--prepared-dataset cannot be combined with --episode")
    if args.proxy_weight < 0 or args.perturbation_weight < 0:
        raise ValueError("proxy and perturbation weights must be nonnegative")
    if not 0.0 < args.paper_perturbation_ratio <= 1.0:
        raise ValueError("paper perturbation ratio must be in (0, 1]")
    phase1_epochs, phase2_epochs = _resolve_phase_epochs(
        args.training_mode, args.epochs, args.phase1_epochs, args.phase2_epochs)
    if args.training_mode in ("staged", "paper_m2") and args.proxy_weight <= 0:
        raise ValueError("{} mode requires a positive proxy-weight".format(args.training_mode))
    project = ProjectConfig.load(ROOT)
    if args.training_mode == "paper_m2":
        if args.m0_checkpoint is not None and args.parent_checkpoint is not None:
            raise ValueError("--m0-checkpoint and --parent-checkpoint cannot be combined")
        checkpoint, checkpoint_sha256 = _resolve_paper_m1_parent(
            args.parent_checkpoint)
    elif args.training_mode == "paper_m1" and args.parent_checkpoint is not None:
        if args.m0_checkpoint is not None:
            raise ValueError("--m0-checkpoint and --parent-checkpoint cannot be combined")
        checkpoint, checkpoint_sha256 = _resolve_sequential_parent(
            args.parent_checkpoint, stage="paper_m1")
    else:
        if args.parent_checkpoint is not None:
            raise ValueError("--parent-checkpoint requires --training-mode paper_m1 or paper_m2")
        checkpoint, checkpoint_sha256 = _resolve_official_m0_checkpoint(
            project, args.m0_checkpoint)
    native = ROOT / project.training.models["uniad"]["native_config"]
    adapter = UniADPostTrainingAdapter(ROOT, checkpoint, native, "regression")
    adapter._project_training_data = project.training.data
    # The cached motion/planner boundary is produced by official M0. For M2
    # the trainable regression parent is M1, but that parent does not alter
    # this pre-reg_branch feature boundary, so the immutable cache remains
    # correctly bound to the official M0 digest.
    source_cache_checkpoint_sha256 = (
        OFFICIAL_M0_SHA256
        if args.training_mode == "paper_m2"
        or (args.training_mode == "paper_m1" and args.parent_checkpoint is not None)
        else checkpoint_sha256)
    episodes, input_source_manifest = _episode_manifest_inputs(
        args.episodes or [], args.episode_manifest,
        expected_checkpoint_sha256=source_cache_checkpoint_sha256)
    if input_source_manifest is None:
        input_source_manifest = {
            "schema_version": SOURCE_MANIFEST_SCHEMA,
            "source": "explicit_cli_episode_arguments",
            "episodes": [{"path": str(episode.relative_to(ROOT))} for episode in episodes],
        }
    dataset_id = args.run_id + "-dataset"
    dataset_dir = ROOT / "data/posttraining/b/round-01/datasets" / dataset_id
    if args.dry_run:
        print(json.dumps(_dry_run_one_frame(adapter, episodes[0]), indent=2, sort_keys=True))
        return 0
    paper_style = args.training_mode in ("paper_m1", "paper_m2")
    if args.prepared_dataset is not None:
        dataset_manifest, base_features, base_targets, perturbations, details = _load_prepared_dataset(
            args.prepared_dataset)
        dataset_id = dataset_manifest.parent.name
        source_manifest_dataset_id = input_source_manifest.get("dataset_id")
        cached_dataset_id = details.get("input_source_manifest", {}).get("dataset_id")
        if source_manifest_dataset_id and cached_dataset_id and source_manifest_dataset_id != cached_dataset_id:
            raise ValueError("prepared dataset source manifest does not match --episode-manifest")
        generated_perturbations = int(details.get(
            "generated_perturbations_sample_count", len(perturbations)))
        if args.training_mode == "paper_m1" and not details.get("paper_m1"):
            raise ValueError("prepared dataset was not generated for paper_m1")
        if args.training_mode == "paper_m2" and not details.get("paper_m2"):
            raise ValueError("prepared dataset was not generated for paper_m2")
    else:
        base_features, base_targets, perturbations, details = _load_examples(
            adapter, episodes, project.project_seed, args.perturbations_per_frame,
            paper_style=paper_style,
            source_checkpoint_sha256=source_cache_checkpoint_sha256)
        generated_perturbations = len(perturbations)
        candidate_counts_by_source = _perturbation_counts_by_source(perturbations)
        if paper_style:
            perturbations = _select_paper_perturbations(
                perturbations, len(base_features), args.paper_perturbation_ratio,
                project.project_seed)
        details = {
            **details,
            "perturbation_selection": {
                "method": "seeded_route_stratified_largest_remainder_v1"
                if paper_style else "all_generated_candidates",
                "coverage_key": "source_episode",
                "minimum_per_route": 1 if paper_style else 0,
                "candidate_count_by_source_episode": candidate_counts_by_source,
                "selected_count_by_source_episode": _perturbation_counts_by_source(perturbations),
            },
            "paper_m1": args.training_mode == "paper_m1",
            "paper_m2": args.training_mode == "paper_m2",
            "proxy_enabled": args.training_mode == "paper_m2" or not paper_style,
            "generated_perturbations_sample_count": generated_perturbations,
            "selected_perturbations_sample_count": len(perturbations),
            "effective_perturbation_ratio": float(len(perturbations)) / float(len(base_features)),
        }
        dataset_parent_checkpoint = project.official_checkpoint("uniad").resolve(strict=True)
        dataset_manifest = _save_dataset(
            ROOT, dataset_dir, base_features, base_targets, perturbations, {
                **details,
                "training_parent_checkpoint": str(checkpoint),
                "training_parent_checkpoint_sha256": sha256_file(checkpoint),
                "perturbations_per_frame": (1 if paper_style else args.perturbations_per_frame),
                "paper_perturbation_ratio": args.paper_perturbation_ratio if paper_style else None,
                "project_seed": project.project_seed,
                "input_source_manifest": input_source_manifest,
                "native_replay": {
                    "motion_input": "cached motion_planner_replay boundary",
                    "box_origin": [0.5, 0.5, 0.0],
                    "sdc_row": "final motion_track_boxes row; mask covers preceding actor rows",
                    "planning_feature": "PlanningHead.attn_module output before reg_branch",
                    "exact_camera_replay": False,
                },
            }, dataset_parent_checkpoint)
    device_name = args.device or project.training.runtime["device"]
    device = torch.device(device_name)
    torch.set_num_threads(project.training.runtime["cpu_threads"])
    seed = int(project.project_seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _model_from_m0(adapter).to(device).eval()
    base_x = torch.as_tensor(base_features, dtype=torch.float32, device=device)
    base_y = torch.as_tensor(base_targets, dtype=torch.float32, device=device)
    perturbation_x = torch.as_tensor(
        np.stack([item.feature for item in perturbations]), dtype=torch.float32, device=device)
    perturbation_y = torch.as_tensor(
        np.stack([item.target_native for item in perturbations]),
        dtype=torch.float32, device=device)
    environment_proxy_enabled = (
        args.training_mode in ("joint", "paper_m2", "staged")
        and args.proxy_weight > 0.0
    )
    objective_components = {
        "base_teacher_imitation": {"enabled": True, "weight": 1.0},
        "perturbation_imitation": {
            "enabled": True,
            "weight": 0.1 if paper_style else args.perturbation_weight,
            "ratio": float(len(perturbations)) / float(len(base_features)),
        },
        "environment_proxy": {
            "enabled": environment_proxy_enabled,
            "weight": args.proxy_weight if environment_proxy_enabled else 0.0,
            "kind": ENVIRONMENT_PROXY_KIND,
            "terms": list(ENVIRONMENT_PROXY_TERMS),
        },
    }
    environment_loss_normalizer = 1.0
    if args.training_mode in ("joint", "paper_m2"):
        environment_loss_normalizer = _calibrate_environment_proxy_normalizer(
            model, perturbation_x, perturbations, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    run_dir = ROOT / "experiments/stage1/b" / args.run_id
    runtime = run_dir / "runtime"
    results_dir = run_dir / "results"
    report_dir = run_dir / "report"
    logs_dir = run_dir / "logs"
    for directory in (runtime, results_dir, report_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=False)
    seed_manifest = {
        "schema_version": "perturbation_training_seed_v1",
        "project_seed": project.project_seed,
        "training_seed": seed,
        "dataset_id": dataset_id,
        "source_checkpoint_sha256": sha256_file(checkpoint),
    }
    write_json(runtime / "seed_manifest.json", seed_manifest)
    config = {
        "run_id": args.run_id, "training_scope": "planning_head.reg_branch",
        "training_mode": args.training_mode,
        "epochs": args.epochs, "phase1_epochs": phase1_epochs, "phase2_epochs": phase2_epochs,
        "perturbations_per_frame": (1 if paper_style else args.perturbations_per_frame),
        "paper_perturbation_ratio": args.paper_perturbation_ratio if paper_style else None,
        "generated_perturbations_sample_count": generated_perturbations,
        "selected_perturbations_sample_count": len(perturbations),
        "effective_perturbation_ratio": float(len(perturbations)) / float(len(base_features)),
        "learning_rate": args.learning_rate,
        "perturbation_weight": args.perturbation_weight,
        "proxy_weight": 0.0 if args.training_mode == "paper_m1" else args.proxy_weight,
        "environment_proxy_enabled": environment_proxy_enabled,
        "objective_components": objective_components,
        "environment_loss_normalizer": environment_loss_normalizer,
        "device": device_name,
        "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": sha256_file(checkpoint),
        "dataset_manifest": str(dataset_manifest), "dataset_manifest_sha256": sha256_file(dataset_manifest),
    }
    write_json(runtime / "resolved_config.json", config)
    history = []
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        perturbation_loss = torch.zeros((), dtype=base_x.dtype, device=device)
        if args.training_mode == "staged" and epoch <= phase1_epochs:
            # Phase 1 deliberately builds a graph from Teacher takeover rows
            # only.  No perturbation forward or proxy term is evaluated.
            phase = "teacher_only"
            base_pred = model(base_x).reshape(-1, 6, 2).cumsum(dim=1)
            base_loss = _trajectory_loss(base_pred, base_y)
            proxy = base_loss.detach() * 0.0
        elif args.training_mode == "staged":
            # Phase 2 deliberately excludes the Teacher target graph, while
            # retaining perturbed-motion imitation and the proxy. Calibrate
            # the squared-metre proxy after phase 1, at the actual phase
            # boundary, so its scale cannot dominate by construction.
            phase = "perturbation_proxy"
            if epoch == phase1_epochs + 1:
                environment_loss_normalizer = _calibrate_environment_proxy_normalizer(
                    model, perturbation_x, perturbations, device)
                config["environment_loss_normalizer"] = environment_loss_normalizer
                write_json(runtime / "resolved_config.json", config, overwrite=True)
            base_loss = torch.zeros((), dtype=base_x.dtype, device=device)
            perturbation_pred = model(perturbation_x).reshape(-1, 6, 2).cumsum(dim=1)
            perturbation_loss = _trajectory_loss(perturbation_pred, perturbation_y)
            raw_proxy = _proxy_loss(perturbation_pred, perturbations, device)
            proxy = raw_proxy / environment_loss_normalizer
        elif args.training_mode in ("paper_m1", "paper_m2"):
            phase = args.training_mode
            base_pred = model(base_x).reshape(-1, 6, 2).cumsum(dim=1)
            perturbation_pred = model(perturbation_x).reshape(-1, 6, 2).cumsum(dim=1)
            base_loss = _trajectory_loss(base_pred, base_y)
            perturbation_loss = _trajectory_loss(perturbation_pred, perturbation_y)
            raw_proxy = (_proxy_loss(perturbation_pred, perturbations, device)
                         if args.training_mode == "paper_m2"
                         else base_loss.detach() * 0.0)
            proxy = (raw_proxy / environment_loss_normalizer
                     if args.training_mode == "paper_m2"
                     else raw_proxy)
        else:
            phase = "joint"
            base_pred = model(base_x).reshape(-1, 6, 2).cumsum(dim=1)
            perturbation_pred = model(perturbation_x).reshape(-1, 6, 2).cumsum(dim=1)
            base_loss = _trajectory_loss(base_pred, base_y)
            perturbation_loss = _trajectory_loss(perturbation_pred, perturbation_y)
            raw_proxy = _proxy_loss(perturbation_pred, perturbations, device)
            proxy = raw_proxy / environment_loss_normalizer
        loss = _objective_for_phase(
            args.training_mode, phase, base_loss, proxy,
            0.0 if args.training_mode == "paper_m1" else args.proxy_weight,
            perturbation_loss=perturbation_loss,
            # Paper-style perturbations use 1/10; joint/staged expose the weight.
            perturbation_weight=0.1 if paper_style else args.perturbation_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite M1.5 objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError("nonfinite M1.5 gradient")
        optimizer.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs or (phase == "perturbation_proxy" and epoch == phase1_epochs + 1):
            metrics = _metrics(
                model, base_x, base_y, perturbation_x, perturbation_y,
                perturbations, device)
            metrics.update({"epoch": epoch, "phase": phase, "training_mode": args.training_mode,
                            "environment_proxy_enabled": environment_proxy_enabled,
                            "objective_components": objective_components,
                            "loss": float(loss.detach()), "base_loss": float(base_loss.detach()),
                            "environment_loss": float(proxy.detach()),
                            "perturbation_loss": float(perturbation_loss.detach()),
                            "perturbation_weight": (0.1 if paper_style else args.perturbation_weight),
                            "environment_loss_normalizer": environment_loss_normalizer,
                            "gradient_norm": float(norm)})
            history.append(metrics)
            print(json.dumps(metrics, sort_keys=True), flush=True)
    final_metrics = _metrics(
        model, base_x, base_y, perturbation_x, perturbation_y,
        perturbations, device)
    final_metrics.update({"epochs": args.epochs, "phase1_epochs": phase1_epochs,
                          "phase2_epochs": phase2_epochs, "training_mode": args.training_mode,
                          "environment_proxy_enabled": environment_proxy_enabled,
                          "objective_components": objective_components,
                          "perturbation_weight": (0.1 if paper_style else args.perturbation_weight),
                          "environment_loss_normalizer": environment_loss_normalizer,
                          "elapsed_seconds": time.monotonic() - start,
                          "base_teacher_samples": len(base_features), "perturbations_samples": len(perturbations)})
    write_json(results_dir / "training.json", {"status": "PASS", "metrics": final_metrics, "history": history}, overwrite=True)
    temporary = runtime / "export.pth"
    audit = adapter.export(model.state_dict(), temporary, {
        "training_scope": "planning_head.reg_branch",
        "parent_checkpoint_sha256": sha256_file(checkpoint),
        "training_mode": args.training_mode,
        "phase1_epochs": phase1_epochs, "phase2_epochs": phase2_epochs,
        "training_method": (
            ("chauffeurnet_m2_midpoint_smoothed_trajectory_imitation_plus_environment_proxy"
             if args.training_mode == "paper_m2" else
             "chauffeurnet_m1_midpoint_smoothed_trajectory_imitation")
            if paper_style else
            "teacher_imitation_plus_cached_motion_geometric_perturbation_proxy"
        ),
        "epochs": args.epochs,
        "perturbations_per_frame": (1 if paper_style else args.perturbations_per_frame),
        "paper_perturbation_ratio": args.paper_perturbation_ratio if paper_style else None,
        "proxy_weight": 0.0 if args.training_mode == "paper_m1" else args.proxy_weight,
        "environment_proxy_enabled": environment_proxy_enabled,
        "objective_components": objective_components,
        "environment_loss_normalizer": environment_loss_normalizer,
    })
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    lineage = CheckpointLineage(
        source_checkpoint=str(checkpoint), source_checkpoint_sha256=sha256_file(checkpoint),
        data_manifest=str(dataset_manifest), data_manifest_sha256=sha256_file(dataset_manifest),
        config=str(runtime / "resolved_config.json"), config_sha256=sha256_file(runtime / "resolved_config.json"),
        seed_manifest=str(runtime / "seed_manifest.json"), seed_manifest_sha256=sha256_file(runtime / "seed_manifest.json"),
        code_commit=commit,
        loss_source=(
            ("teacher_takeover_plus_paper_midpoint_trajectory_imitation_{}_plus_{}_fixed_{}_epochs"
             .format(args.training_mode, ENVIRONMENT_PROXY_KIND, args.epochs))
            if args.training_mode == "paper_m2" else
            ("teacher_takeover_plus_paper_midpoint_trajectory_imitation_{}_fixed_{}_epochs"
             .format(args.training_mode, args.epochs))
            if paper_style else
            "teacher_takeover_base_plus_{}_{}_fixed_{}_epochs".format(
                ENVIRONMENT_PROXY_KIND, args.training_mode, args.epochs)
        ),
        trainable_scope="planning_head.reg_branch",
        # Paper perturbations are synthetic geometry; proxy mode remains
        # experimental and cannot be promoted without competition_v1 evidence.
        training_data_kind="synthetic" if paper_style else "proxy",
        dataset_batch_id=dataset_id, derived_dataset_id=dataset_id,
        student_model="uniad", strategy_version="cached_planning_regression_v1",
    )
    candidate = register_candidate(
        ROOT, temporary, model="uniad", stage="stage1", run_id=args.run_id, lineage=lineage)
    temporary.unlink()
    write_json(results_dir / "candidate.json", candidate, overwrite=True)
    write_json(results_dir / "weight_audit.json", audit, overwrite=True)
    write_json(report_dir / "summary.json", {
        "run_id": args.run_id, "candidate": candidate, "metrics": final_metrics,
        "dataset_manifest": str(dataset_manifest),
        "parent_m0": str(project.official_checkpoint("uniad").resolve(strict=True)),
        "training_parent_checkpoint": str(checkpoint),
        "training_parent_checkpoint_sha256": sha256_file(checkpoint),
        "environment_proxy_enabled": environment_proxy_enabled,
        "objective_components": objective_components,
    }, overwrite=True)
    print(json.dumps({
        "status": "PASS", "run_id": args.run_id, "candidate_record": candidate["record_path"],
        "checkpoint": candidate["checkpoint_path"], "dataset_manifest": str(dataset_manifest),
        "metrics": final_metrics,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
