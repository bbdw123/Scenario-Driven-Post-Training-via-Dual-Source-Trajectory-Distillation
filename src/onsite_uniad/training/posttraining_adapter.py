"""UniAD cached planning input, native target coordinates and checkpoint export."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.onsite_common.data_contract.raw.map_provenance import require_episode_official_map
from src.onsite_common.data_contract.raw.signal_evidence import stationary_transient_red_evidence
from src.onsite_common.posttraining.engine.checkpoints import sha256_file
from src.onsite_common.posttraining.v1.artifacts import is_within
from src.onsite_common.posttraining.v1.contracts import EpisodeSamples
from src.onsite_common.teacher.v4.control_backend.record import validate_controller_input
from src.onsite_uniad.collection.trajectory_control import execute_native
from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController

from src.onsite_uniad.collection.planning_features import (
    BOUNDARY, CACHE_SCHEMA, REG_PREFIX as PREFIX, REGRESSION_KEYS, TAIL_FEATURE,
    TAIL_KEYS, frozen_prefix_sha256, validate_boundary_vector)
from .planning_tail import NativePlanningTail, build_native_head, scope_keys

FEATURE = "planning_attn_256"


def command_targets(teachers):
    """Use exactly the six points executed at this frame, including clip ends."""
    schema_versions = set(teachers["schema_version"].astype(str))
    teacher_versions = set(teachers["teacher_version"].astype(str))
    allowed = {"teacher_v4_multimodal_shadow_observation_v2": "teacher_v4_multimodal", "teacher_v5_pdm_lite_shadow_observation_v1": "teacher_v5_pdm_lite"}
    if len(schema_versions) != 1 or len(teacher_versions) != 1:
        raise ValueError("training requires one selected Teacher shadow namespace per sample")
    schema = next(iter(schema_versions))
    if allowed.get(schema) != next(iter(teacher_versions)) or not (teachers["coordinate_frame"] == "carla_ego_x_forward_y_right").all():
        raise ValueError("training requires the current executed Teacher command contract")
    plans = np.asarray([np.stack([np.asarray(point, dtype=np.float32) for point in row]).tolist()
                        for row in teachers["trajectory_xy"]], dtype=np.float32)
    times = np.asarray([np.asarray(row, dtype=float).tolist()
                        for row in teachers["sample_times_seconds"]])
    if (plans.shape != (len(teachers), 6, 2) or not np.isfinite(plans).all()
            or times.shape != (len(teachers), 6)
            or not np.allclose(times, np.arange(1, 7) * .5, rtol=0, atol=1e-6)):
        raise ValueError("invalid six-point Teacher command/timebase")
    targets = plans[:, :, ::-1].copy()
    for index, (_, row) in enumerate(teachers.iterrows()):
        raw = row["controller_input"]
        inputs = validate_controller_input({
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in raw.items()})
        pid = PIDController()
        pid.turn_controller._window.clear()
        pid.turn_controller._window.extend(inputs["turn_errors"])
        pid.speed_controller._window.clear()
        pid.speed_controller._window.extend(inputs["speed_errors"])
        control, _ = execute_native(pid, targets[index], inputs["speed_mps"],
                                    inputs["navigation_target_right_forward"])
        if any(abs(control[name] - float(row["teacher_" + name])) > 1e-6
               for name in ("steer", "throttle", "brake")):
            raise ValueError("Teacher command does not reproduce recorded applied control")
    return targets, np.ones((len(teachers), 6), dtype=bool)


def _verified_inputs(episode: Path, *, sample_role: str, extra_names: Sequence[str] = ()):
    manifest_path = episode / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["schema_version"] != "posttraining_v1" or manifest["status"] != "complete"
            or manifest["episode_id"] != episode.name):
        raise ValueError("episode is not complete immutable raw")
    entries = {item["file"]: item for item in manifest["files"]}
    if len(entries) != len(manifest["files"]):
        raise ValueError("duplicate raw manifest entry")
    names = ["episode.json", "timeline.parquet", "events.parquet"]
    if sample_role == "teacher_takeover":
        names.append("teacher_observation.parquet")
    elif sample_role != "m0_anchor":
        raise ValueError("unknown post-training sample role: " + str(sample_role))
    names.extend(extra_names)
    verified = {}
    for name in names:
        path = episode / name
        path.resolve(strict=True).relative_to(episode.resolve())
        if path.is_symlink() or name not in entries:
            raise ValueError("unbound training input: " + name)
        actual = sha256_file(path)
        if actual != entries[name]["sha256"] or path.stat().st_size != entries[name]["size"]:
            raise ValueError("raw training input hash mismatch: " + name)
        verified[name] = actual
    verified["manifest.json"] = sha256_file(manifest_path)
    return verified


def _world_failure_evidence(episode: Path, metadata: Mapping, timeline: pd.DataFrame,
                            verified: Dict[str, str]) -> Optional[Dict[int, Mapping]]:
    """Verify/decode the full archive, including ticks outside Teacher authority."""
    keys = ("world_observer_archive_path", "world_observer_archive_sha256",
            "world_observer_sha256", "world_observer_schema")
    runtime = metadata.get("runtime", {})
    if not any(key in runtime for key in keys[:3]):
        return None
    if any(key not in runtime for key in keys):
        raise ValueError("incomplete world observer archive provenance")
    name = runtime["world_observer_archive_path"]
    expected_name = "provenance/{}.jsonl.zst".format(runtime["world_observer_schema"])
    if name != expected_name or runtime["world_observer_schema"] not in {
            "carla_world_observation_v1", "carla_world_observation_v2"}:
        raise ValueError("invalid world observer archive path/schema")
    if (episode / "provenance").is_symlink():
        raise ValueError("world observer archive provenance must not be a symlink")
    # Reuse the training input hash/size and containment gate for this asset.
    bound = _verified_inputs(episode, sample_role="teacher_takeover", extra_names=(name,))
    if bound[name] != runtime["world_observer_archive_sha256"]:
        raise ValueError("world observer archive SHA mismatch")
    source_sha = runtime["world_observer_sha256"]
    if (not isinstance(source_sha, str) or len(source_sha) != 64
            or any(value not in "0123456789abcdef" for value in source_sha)):
        raise ValueError("invalid world observer source SHA")
    # Use the same decoder as collection; do not implement another delta path.
    from src.onsite_uniad.collection.metric_adapter import _join_world_observer, _read_jsonl
    with tempfile.TemporaryDirectory(prefix="onsite-world-evidence-") as directory:
        decoded = Path(directory) / "world.jsonl"
        with decoded.open("wb") as output:
            result = subprocess.run(["/usr/bin/zstd", "-q", "-d", "-c", str(episode / name)],
                                    stdout=output, stderr=subprocess.PIPE)
        if result.returncode != 0:
            raise ValueError("world observer archive decompression failed")
        if sha256_file(decoded) != source_sha:
            raise ValueError("world observer source SHA mismatch")
        rows = _read_jsonl(decoded)
        if any(not isinstance(row, Mapping) for row in rows):
            raise ValueError("world observer rows must be objects")
        frame_ids = [row.get("world_frame") for row in rows]
        elapsed = [row.get("carla_elapsed_seconds") for row in rows]
        if (any(isinstance(frame, bool) or not isinstance(frame, int) for frame in frame_ids)
                or any(isinstance(value, bool) or not isinstance(value, (float, int))
                       or not np.isfinite(value) for value in elapsed)
                or (np.diff(frame_ids) <= 0).any() or (np.diff(elapsed) <= 0).any()):
            raise ValueError("invalid world observer frame/time ordering")
        if {row.get("schema_version") for row in rows} != {runtime["world_observer_schema"]}:
            raise ValueError("world observer archive schema differs from metadata")
        metric_identity = [{"carla_world_frame": row["world_frame"],
                            "agent_step": row.get("agent_step"),
                            "carla_elapsed_seconds": row["carla_elapsed_seconds"]} for row in rows]
        world = _join_world_observer(decoded, metric_identity)
    for row in timeline.to_dict("records"):
        observed = world.get(int(row["carla_world_frame"]))
        if (observed is None or observed["agent_step"] != row["agent_step"]
                or abs(observed["carla_elapsed_seconds"] - row["carla_elapsed_seconds"]) > 1e-5):
            raise ValueError("world observer archive differs from selected training timeline")
    verified[name] = bound[name]
    return world


def _clip_ranges(times, clips):
    ranges = {}
    for clip in dict.fromkeys(clips):
        selected = np.asarray([name == clip for name in clips])
        ranges[clip] = (times[selected].min(), times[selected].max())
    return ranges


def failed_teacher_clips(events, times, clips, world_by_frame=None, *, exempted_events=None):
    """Reject failures, allowing only independently verified stationary transients.

    Optional world evidence must come from the hash-verified full raw archive.
    Datasets without that evidence keep the original conservative filter.
    """
    bad_events = events[events["event_type"].str.contains(
        "COLLISION|OUTSIDE_LANE|OFFROAD|OFF_ROAD|VEHICLE_BLOCKED|ROUTE_TIMEOUT|TRAFFIC_LIGHT_INFRACTION", regex=True)]
    ranges = _clip_ranges(times, clips)
    failures = []
    for _, event in bad_events.iterrows():
        if not any(first <= event["carla_elapsed_seconds"] <= last
                   for first, last in ranges.values()):
            continue
        proof = (stationary_transient_red_evidence(event, world_by_frame)
                 if world_by_frame is not None else None)
        if proof is None:
            failures.append(event)
        elif exempted_events is not None:
            exempted_events.append(proof)
    rejected = {}
    for clip, (first, last) in ranges.items():
        reasons = [event["event_type"] for event in failures
                   if first <= event["carla_elapsed_seconds"] <= last]
        if reasons:
            rejected[clip] = sorted(set(reasons))
    return rejected


class UniADPostTrainingAdapter:
    def __init__(self, root: Path, checkpoint: Path, native_config: Path,
                 scope: str = "regression", cache_manifest: Optional[Path] = None,
                 cache_coverage: str = "complete"):
        self.root = root.resolve(strict=True)
        self.checkpoint = checkpoint.resolve(strict=True)
        self.checkpoint.relative_to(self.root)
        self.native_config = native_config.resolve(strict=True)
        self.native_config.relative_to(self.root)
        self.checkpoint_sha256 = sha256_file(self.checkpoint)
        self.payload = torch.load(str(self.checkpoint), map_location="cpu")
        self.state = self.payload["state_dict"]
        if {k for k in self.state if k.startswith(PREFIX)} != REGRESSION_KEYS:
            raise ValueError("checkpoint is not the expected native UniAD regression branch")
        self.scope = scope
        self.allowed_keys = scope_keys(scope)
        if scope == "planning_tail" and not TAIL_KEYS.issubset(self.state):
            raise ValueError("source checkpoint lacks native planning tail tensors")
        self._prefix_sha256 = None
        self.cache_manifest = cache_manifest
        if cache_coverage not in ("complete", "available-only"):
            raise ValueError("unknown cache coverage policy")
        if cache_coverage == "available-only" and cache_manifest is None:
            raise ValueError("available-only coverage requires explicit derived cache manifest")
        self.cache_coverage = cache_coverage
        self._cache = None
        self._verified_sources: Dict[str, str] = {}
        self._feature_sources: Dict[str, Path] = {}

    def bind_feature_sources(self, snapshots):
        """Resolve old-round producer weights from explicit frozen pool records."""
        for snapshot in snapshots:
            path = (self.root / snapshot["path"]).resolve(strict=True)
            path.relative_to(self.root / "data/posttraining/b")
            if sha256_file(path) != snapshot["sha256"]:
                raise ValueError("round pool changed before feature validation")
            pool = json.loads(path.read_text())
            source = (self.root / pool["source_checkpoint"]).resolve(strict=True)
            source.relative_to(self.root / "data/posttraining/b")
            digest = pool["source_checkpoint_sha256"]
            if sha256_file(source) != digest:
                raise ValueError("round source checkpoint hash mismatch")
            self._feature_sources[digest] = source

    @property
    def prefix_sha256(self):
        if self._prefix_sha256 is None:
            self._prefix_sha256 = frozen_prefix_sha256(self.state)
        return self._prefix_sha256

    def feature_contract(self):
        return {"schema_version": CACHE_SCHEMA, "boundary": BOUNDARY,
                "prefix_sha256": self.prefix_sha256,
                "native_config_sha256": sha256_file(self.native_config),
                "dropout_mode": "eval"}

    def build_model(self):
        # Native modules are constructed on CPU and then loaded from source.
        # Keep this throwaway initialization out of the seeded CPU sampler;
        # devices=[] leaves the existing CUDA training RNG untouched.
        with torch.random.fork_rng(devices=[]):
            if self.scope == "planning_tail":
                return NativePlanningTail(build_native_head(self.native_config, self.state))
            from mmcv import Config
            native = Config.fromfile(str(self.native_config))
            head = native.model.planning_head
            if head["planning_steps"] != 6 or head["embed_dims"] != 256:
                raise ValueError("unsupported native planning head dimensions")
            model = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 12))
            model.load_state_dict({k[len(PREFIX):]: v for k, v in self.state.items()
                                   if k in REGRESSION_KEYS}, strict=True)
            return model

    def verify_feature_checkpoint(self, student: Mapping):
        expected = student["checkpoint_sha256"]
        if expected == self.checkpoint_sha256:
            return
        checkpoint = self._feature_sources.get(expected)
        if checkpoint is None:
            checkpoint = Path(student["checkpoint_logical_name"]).resolve(strict=True)
            checkpoint.relative_to(self.root)
        if str(checkpoint) in self._verified_sources:
            if self._verified_sources[str(checkpoint)] != expected:
                raise ValueError("feature checkpoint identity changed")
            return
        if sha256_file(checkpoint) != expected:
            raise ValueError("feature producer checkpoint SHA mismatch")
        previous = torch.load(str(checkpoint), map_location="cpu")["state_dict"]
        if set(previous) != set(self.state) or any(
                not torch.equal(previous[k], self.state[k]) for k in self.state
                if k not in self.allowed_keys):
            raise ValueError("cached feature producer differs in frozen upstream weights")
        del previous
        self._verified_sources[str(checkpoint)] = expected

    def read_episode(self, episode: Path, data_config: Mapping) -> EpisodeSamples:
        episode = episode.resolve(strict=True)
        if not (is_within(episode, self.root / "data/raw/posttraining_v1")
                or is_within(episode, self.root / "data/posttraining/b")):
            raise ValueError("episode is outside collected raw and accepted round pools")
        require_episode_official_map(episode, project_root=self.root)
        metadata = json.loads((episode / "episode.json").read_text())
        identity = metadata["run_identity"]
        episode_role = metadata.get("identity", {}).get("episode_role")
        authority = metadata.get("control_authority")
        if authority == "student" and episode_role == "anchor":
            sample_role = "m0_anchor"
        elif authority in ("teacher_takeover", "teacher"):
            sample_role = "teacher_takeover"
        else:
            raise ValueError("raw episode has unsupported control authority/role")
        verified = _verified_inputs(episode, sample_role=sample_role)
        if (metadata["identity"]["episode_id"] != episode.name
                or identity["experiment_id"] != episode.name):
            raise ValueError("raw episode identity mismatch")
        if data_config["target_steps"] != 6 or data_config["target_interval_seconds"] != 0.5:
            raise ValueError("UniAD requires six half-second trajectory targets")
        allowed_authorities = data_config.get("accepted_control_authorities")
        if allowed_authorities is None:
            configured = data_config.get("control_authority")
            allowed_authorities = [configured] if configured else []
        if (identity["model"] != "uniad" or identity["source"] != data_config["source"]
                or authority not in allowed_authorities):
            raise ValueError("training requires the selected model/source/control authority")
        if sample_role == "m0_anchor" and metadata.get("teacher", {}).get("teacher_version") != "not_applicable":
            raise ValueError("M0 anchor must not claim a Teacher version")
        self.verify_feature_checkpoint(metadata["student"])
        timeline = pd.read_parquet(episode / "timeline.parquet")
        teachers = (pd.read_parquet(episode / "teacher_observation.parquet")
                    if sample_role == "teacher_takeover" else None)
        frames = timeline["carla_world_frame"].to_numpy(dtype=np.int64)
        times = timeline["carla_elapsed_seconds"].to_numpy(dtype=np.float64)
        if (len(set(frames)) != len(frames) or not np.isfinite(times).all()
                or (np.diff(frames) <= 0).any() or (np.diff(times) <= 0).any()):
            raise ValueError("invalid timeline frame/time ordering")
        try:
            ego_speed_mps = np.asarray(
                [float(state["speed"]) for state in timeline["state"]],
                dtype=np.float32,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("timeline state lacks ego speed") from exc
        if (ego_speed_mps.shape != (len(frames),)
                or not np.isfinite(ego_speed_mps).all()
                or (ego_speed_mps < 0).any()):
            raise ValueError("timeline ego speed is missing, nonfinite or negative")
        aligned = None
        if sample_role == "teacher_takeover":
            if teachers["world_frame"].duplicated().any():
                raise ValueError("duplicate Teacher observation")
            teacher_rows = teachers.set_index("world_frame")
            if set(teacher_rows.index) != set(frames):
                raise ValueError("Teacher/timeline coverage mismatch")
            aligned = teacher_rows.loc[frames]
            if (not (aligned["control_authority"] == "teacher").all()
                    or not (aligned["teacher_version"] == metadata["teacher"]["teacher_version"]).all()
                    or not np.allclose(aligned["carla_elapsed_seconds"], times, rtol=0, atol=1e-5)
                    or not np.array_equal(aligned["agent_step"], timeline["agent_step"])):
                raise ValueError("Teacher authority or frame identity mismatch")
        if (not timeline["model_forward"].all()
                or not np.array_equal(timeline["student_prediction_source_step"], timeline["agent_step"])):
            raise ValueError("feature row is not an exact online forward")
        features = np.asarray([row["compact_feature"][FEATURE] for row in timeline["features"]], dtype=np.float32)
        if features.shape != (len(frames), 256) or not np.isfinite(features).all():
            raise ValueError("missing or nonfinite planning_attn_256")
        boundary = None
        cache_provenance = None
        compact = [row["compact_feature"] for row in timeline["features"]]
        if all(TAIL_FEATURE in row for row in compact):
            vectors = []
            for row, frame, elapsed, step, native_state in zip(
                    compact, frames, times, timeline["agent_step"], timeline["state"]):
                source = row.get("planning_tail_source")
                precision = native_state.get("uniad_precision")
                if precision not in ("fp32", "tf32", "amp_mixed", "amp_fp16"):
                    raise ValueError("native cache requires same-frame recorded precision")
                self.validate_cache_source(source, metadata["student"], frame, elapsed, step,
                                           precision=precision)
                vectors.append(validate_boundary_vector(row[TAIL_FEATURE], source["dtype"]))
            if len({str(vector.dtype) for vector in vectors}) != 1:
                raise ValueError("native cache cannot silently mix/cast producer dtypes")
            boundary = np.stack(vectors)
            cache_provenance = {"kind": "native_online_same_forward_pre_hook",
                                "feature_contract": self.feature_contract(),
                                "dtype": str(boundary.dtype)}
        if sample_role == "teacher_takeover":
            targets, masks = command_targets(aligned)
        else:
            # Native UniAD already records [right, forward] planning points in
            # timeline.plan. Keep this exact representation; unlike Teacher
            # rows it must not pass through command_targets or be relabelled as
            # a control command.
            native = [np.stack([np.asarray(point, dtype=np.float32) for point in value])
                      for value in timeline["plan"]]
            targets = np.asarray(native, dtype=np.float32)
            if targets.shape != (len(frames), 6, 2) or not np.isfinite(targets).all():
                raise ValueError("M0 anchor timeline plan must have finite shape N x 6 x 2")
            masks = np.ones((len(frames), 6), dtype=bool)
        # Clip boundaries group outcome rejection; they never remove a known
        # same-frame commanded point or require a future Teacher takeover.
        breaks = np.r_[True, (np.diff(frames) != 1)
                       | (np.abs(np.diff(times) - data_config["capture_interval_seconds"]) > 1e-4)]
        clips = [str(episode.name) + ":" + str(index) for index in np.cumsum(breaks)]
        events = pd.read_parquet(episode / "events.parquet")
        exempted_events = []
        red_events = events[events["event_type"].isin(
            ["TRAFFIC_LIGHT_INFRACTION", "TrafficEventType.TRAFFIC_LIGHT_INFRACTION"])]
        has_teacher_red = any(
            first <= elapsed <= last
            for elapsed in red_events["carla_elapsed_seconds"]
            for first, last in _clip_ranges(times, clips).values())
        world = (_world_failure_evidence(episode, metadata, timeline, verified)
                 if sample_role == "teacher_takeover" and has_teacher_red else None)
        rejected = (failed_teacher_clips(events, times, clips, world,
                                        exempted_events=exempted_events)
                    if sample_role == "teacher_takeover" else {})
        for clip in rejected:
            masks[np.asarray([name == clip for name in clips])] = False
        anchor_mask = np.full(len(frames), sample_role == "m0_anchor", dtype=bool)
        anchor_targets = targets.copy() if sample_role == "m0_anchor" else None
        provenance = {
            "episode": str(episode), "episode_id": episode.name, "run_identity": identity,
            "route_id": str(metadata["identity"]["route_id"]),
            "teacher_version": metadata["teacher"]["teacher_version"],
            "sample_role": sample_role, "control_authority": authority,
            "target_source": ("native_timeline_plan" if sample_role == "m0_anchor"
                               else "executed_teacher_six_point_command"),
            "feature_checkpoint": metadata["student"], "input_sha256": verified,
            "raw_frames": len(frames), "valid_command_counts": masks.sum(axis=0).tolist(),
            "excluded_teacher_failure_frames": int((~masks.any(axis=1)).sum()),
            "rejected_teacher_clips": rejected,
            "verified_stationary_signal_transients": exempted_events,
        }
        sample = EpisodeSamples(
            features, targets, masks, frames, times, clips, provenance, ego_speed_mps,
            sample_role=sample_role, anchor_targets=anchor_targets, anchor_mask=anchor_mask,
            boundary_features=boundary)
        if cache_provenance is not None:
            sample.provenance["planning_cache"] = cache_provenance
        if self.cache_manifest is not None:
            from .planning_cache import apply_derived_cache
            sample = apply_derived_cache(self, sample, timeline)
        elif self.scope == "planning_tail" and boundary is None:
            raise ValueError("planning_tail requires authentic pre-norm2 cache; old y cannot recover v")
        return sample

    def validate_cache_source(self, source, student, frame, elapsed, step, *, precision=None):
        shape = np.asarray(source.get("shape")) if isinstance(source, Mapping) else np.asarray(None)
        if (not isinstance(source, Mapping) or source.get("schema_version") != CACHE_SCHEMA
                or source.get("boundary") != BOUNDARY
                or shape.dtype.kind not in ("i", "u") or not np.array_equal(shape, [1, 1, 256])
                or any(isinstance(source.get(key), bool) or not isinstance(source.get(key), (int, np.integer))
                       for key in ("agent_step", "world_frame"))
                or isinstance(source.get("elapsed_seconds"), bool)
                or not isinstance(source.get("elapsed_seconds"), (int, float, np.number))
                or source.get("checkpoint_sha256") != student["checkpoint_sha256"]
                or source.get("prefix_sha256") != self.prefix_sha256
                or source.get("native_config_sha256") != sha256_file(self.native_config)
                or source.get("agent_step") != step or source.get("world_frame") != frame
                or abs(float(source.get("elapsed_seconds", float("nan"))) - elapsed) > 1e-5
                or not np.isfinite(source.get("elapsed_seconds", float("nan")))
                or source.get("forward_source") != "native_online_same_forward_pre_hook"
                or source.get("precision") not in ("fp32", "tf32", "amp_mixed", "amp_fp16")
                or (precision is not None and source.get("precision") != precision)):
            raise ValueError("native planning cache source/boundary/forward identity mismatch")

    def validate_dataset(self, data, manifest):
        if self.scope == "planning_tail" and data.boundary_features is None:
            raise ValueError("planning_tail dataset is missing authentic pre-norm2 cache")
        if data.boundary_features is not None:
            if manifest.get("boundary_contract") != self.feature_contract():
                raise ValueError("prepared native cache prefix/config/boundary mismatch")
            for source in manifest["sources"]:
                cache = source.get("planning_cache")
                if not isinstance(cache, Mapping) or cache.get("feature_contract") != self.feature_contract():
                    raise ValueError("prepared cache has unbound source provenance")
                if cache.get("kind") == "native_head_only_parity":
                    from .planning_cache import load_cache
                    load_cache(self, Path(cache["manifest"]), cache["manifest_sha256"])
                elif cache.get("kind") != "native_online_same_forward_pre_hook":
                    raise ValueError("unknown native planning cache provenance")

    def export(self, branch_state, path: Path, metadata: Mapping):
        native = ({PREFIX + key: value for key, value in branch_state.items()}
                  if self.scope == "regression" else
                  {NativePlanningTail.native_key(key): value for key, value in branch_state.items()})
        if set(native) != self.allowed_keys:
            raise ValueError("unexpected trained parameters")
        state = dict(self.state)
        for full, tensor in native.items():
            if (tensor.shape != state[full].shape or tensor.dtype != state[full].dtype
                    or not torch.isfinite(tensor).all()):
                raise ValueError("invalid native checkpoint tensor")
            state[full] = tensor.detach().cpu().clone()
        changed = [key for key in state if not torch.equal(state[key], self.state[key])]
        if not changed or not set(changed).issubset(self.allowed_keys):
            raise ValueError("checkpoint changed outside the permitted native scope")
        if path.exists():
            raise FileExistsError(path)
        torch.save({"state_dict": state, "meta": dict(metadata)}, str(path))
        reloaded = torch.load(str(path), map_location="cpu")["state_dict"]
        if set(reloaded) != set(state) or any(not torch.equal(state[k], reloaded[k]) for k in state):
            raise ValueError("exported native checkpoint failed exact reload")
        return {"changed_tensors": sorted(changed), "frozen_tensor_count": len(state) - len(self.allowed_keys),
                "native_checkpoint_keys": len(state), "native_config_sha256": sha256_file(self.native_config),
                "training_scope": self.scope, "cache_boundary": BOUNDARY if self.scope == "planning_tail" else FEATURE,
                "trainable_tensor_count": len(self.allowed_keys),
                "trainable_scalar_count": sum(state[key].numel() for key in self.allowed_keys),
                "allowed_tensors": sorted(self.allowed_keys), "dropout_mode": "eval"}
