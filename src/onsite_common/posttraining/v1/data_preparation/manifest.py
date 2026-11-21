"""Build one hash-bound dataset from explicitly selected completed takeovers."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil
from typing import Sequence

from ....data_contract.raw.map_provenance import require_episode_official_map
from ....configuration.training import validate_route_weights

import numpy as np

from ..artifacts import is_within, load_json, sha256_file, write_json, write_parquet
from ..contracts import TrainingData


_TARGET_INTERVAL_SECONDS = 0.5
_STATIONARY_COMMAND_SPEED_MPS = 0.1
_STATIONARY_EGO_SPEED_MPS = 0.1
_MAX_STATIONARY_SAMPLES_PER_RUN = 40
_SELECTION_POLICY_NAME = "bounded_stationary_interventions_v2"


def _selection_indices(sample) -> np.ndarray:
    """Keep motion and bound only measured stationary command runs.

    Takeover collection can contain long lawful waits for traffic or a signal.
    A command alone cannot identify redundant rows: the vehicle may still be
    moving while the Teacher is braking. A row is eligible for thinning only
    when both the first commanded point and the measured ego speed are below
    the stationary threshold. Retain a deterministic two-second envelope in
    each contiguous eligible run within one actual takeover clip, including its
    endpoints. Moving, braking,
    and restart rows are never removed by this policy.
    """
    valid = sample.masks.any(axis=1)
    # M0 anchor replay is a normal-driving retention set. Keep every valid
    # captured frame; stationary thinning is only for redundant takeover
    # interventions and must not silently remove the user's anchor coverage.
    if getattr(sample, "sample_role", "teacher_takeover") == "m0_anchor":
        return np.flatnonzero(valid)
    ego_speed = np.asarray(sample.ego_speed_mps, dtype=np.float64)
    if (ego_speed.shape != (len(valid),)
            or not np.isfinite(ego_speed).all()
            or (ego_speed < 0).any()):
        raise ValueError("episode sample has invalid ego_speed_mps")
    displacement = np.linalg.norm(sample.targets[:, 0, :2], axis=1)
    command_speed = displacement / _TARGET_INTERVAL_SECONDS
    stationary = valid & (command_speed <= _STATIONARY_COMMAND_SPEED_MPS) \
        & (ego_speed <= _STATIONARY_EGO_SPEED_MPS)
    keep = valid.copy()
    index = 0
    while index < len(stationary):
        if not stationary[index]:
            index += 1
            continue
        end = index + 1
        while (end < len(stationary) and stationary[end]
               and sample.clips[end] == sample.clips[end - 1]):
            end += 1
        if end - index > _MAX_STATIONARY_SAMPLES_PER_RUN:
            keep[index:end] = False
            selected = np.linspace(
                index, end - 1, _MAX_STATIONARY_SAMPLES_PER_RUN, dtype=np.int64)
            keep[selected] = True
        index = end
    return np.flatnonzero(keep)


def prepare_dataset(adapter, episodes: Sequence[Path], current_episodes: Sequence[Path],
                    output: Path, config, training_round_index: int, pool_snapshots=None,
                    episode_selection=None):
    if (isinstance(training_round_index, bool) or not isinstance(training_round_index, int)
            or training_round_index <= 0):
        raise ValueError("training round index must be a positive integer")
    episodes = [p.resolve(strict=True) for p in episodes]
    current = {str(p.resolve(strict=True)) for p in current_episodes}
    if len(set(episodes)) != len(episodes) or not current or not current.issubset({str(p) for p in episodes}):
        raise ValueError("episodes must be unique and include the explicit current round")
    if output.exists():
        raise FileExistsError(output)
    for episode in episodes:
        require_episode_official_map(episode, project_root=adapter.root)
    samples = [adapter.read_episode(path, config.data) for path in episodes]
    sources = []
    for sample, episode in zip(samples, episodes):
        metadata = load_json(episode / "episode.json")
        route = metadata.get("identity", {}).get("route_id")
        if not isinstance(route, str) or not route or route != route.strip():
            raise ValueError("episode requires an explicit route ID")
        source = dict(sample.provenance)
        episode_id = source.get("episode_id")
        if (not isinstance(episode_id, str) or not episode_id
                or episode_id != metadata.get("identity", {}).get("episode_id")):
            raise ValueError("sample episode ID differs from its episode identity")
        if source.get("route_id", route) != route:
            raise ValueError("sample route differs from its episode identity")
        sources.append(dict(source, route_id=route))
    if episode_selection is not None:
        selected_ids = episode_selection["selected_episode_ids"]
        actual_ids = [sample.provenance["episode_id"] for sample in samples]
        if actual_ids != selected_ids:
            raise ValueError("episode selection order does not match prepared samples")
        current_ids = set(episode_selection["current_episode_ids"])
        expected_roles = episode_selection.get("expected_roles", {})
        for sample in samples:
            episode_id = sample.provenance["episode_id"]
            if expected_roles.get(episode_id, "teacher_takeover") != sample.sample_role:
                raise ValueError("episode selection role differs from raw episode: " + episode_id)
        if not current_ids.issubset(set(actual_ids)):
            raise ValueError("episode selection current set is not included")
    boundary = []
    has_boundary = all(sample.boundary_features is not None for sample in samples)
    if (any(sample.boundary_features is not None for sample in samples) and not has_boundary
            and getattr(adapter, "scope", "regression") != "regression"):
        raise ValueError("cannot mix missing native boundary cache into a paired dataset")
    if has_boundary and len({sample.boundary_features.dtype for sample in samples}) != 1:
        raise ValueError("native boundary caches must preserve one producer dtype across episodes")
    features, targets, masks, current_masks = [], [], [], []
    anchor_targets, anchor_masks, sample_roles, records = [], [], [], []
    selected_counts = {}
    new_episode_ids = []
    new_episode_sample_count = 0
    for sample in samples:
        selected = _selection_indices(sample)
        features.append(sample.features[selected])
        if has_boundary:
            boundary.append(sample.boundary_features[selected])
        targets.append(sample.targets[selected])
        masks.append(sample.masks[selected])
        role = sample.sample_role
        if role not in ("teacher_takeover", "m0_anchor"):
            raise ValueError("unknown post-training sample role: " + str(role))
        if sample.anchor_targets is None:
            selected_anchor_targets = np.zeros_like(sample.targets[selected])
        else:
            selected_anchor_targets = sample.anchor_targets[selected]
        if sample.anchor_mask is None:
            selected_anchor_mask = np.full(len(selected), role == "m0_anchor", dtype=bool)
        else:
            selected_anchor_mask = sample.anchor_mask[selected]
        anchor_targets.append(selected_anchor_targets)
        anchor_masks.append(selected_anchor_mask)
        sample_roles.append(np.full(len(selected), role, dtype="U32"))
        is_current = sample.provenance["episode"] in current
        current_masks.append(np.full(len(selected), is_current, dtype=bool))
        if is_current:
            new_episode_ids.append(sample.provenance["episode_id"])
            new_episode_sample_count += len(selected)
        selected_counts[sample.provenance["episode_id"]] = len(selected)
        for i in selected:
            records.append({
                "episode_id": sample.provenance["episode_id"],
                "world_frame": int(sample.frames[i]), "time": float(sample.times[i]),
                "clip": sample.clips[i],
                "valid_command_points": int(sample.masks[i].sum()),
                "sample_role": role,
                "anchor_target": bool(sample.anchor_mask[i]) if sample.anchor_mask is not None else role == "m0_anchor",
            })
    data = TrainingData(
        np.concatenate(features), np.concatenate(targets), np.concatenate(masks),
        np.concatenate(current_masks), np.concatenate(anchor_targets),
        np.concatenate(anchor_masks), np.concatenate(sample_roles),
        boundary_features=np.concatenate(boundary) if has_boundary else None)
    if not new_episode_sample_count:
        reasons = {sample.provenance["episode_id"]: {
            "valid_command_counts": sample.masks.sum(axis=0).tolist(),
            "rejected_teacher_clips": sample.provenance.get("rejected_teacher_clips", {})}
            for sample in samples if sample.provenance["episode"] in current}
        raise ValueError("current round has no usable Teacher command targets: {}".format(reasons))
    data.validate()
    output.mkdir(parents=True)
    array_path = output / "samples.npz"
    extra = {"boundary_features": data.boundary_features} if has_boundary else {}
    np.savez_compressed(
        array_path, **extra, features=data.features, targets=data.targets, masks=data.masks,
        current_mask=data.current_mask, anchor_targets=data.anchor_targets,
        anchor_mask=data.anchor_mask, sample_roles=data.sample_roles)
    index_path = output / "samples.parquet"
    write_parquet(index_path, records)
    frozen_pools = []
    frozen_selection = None
    if episode_selection is not None:
        source = (adapter.root / episode_selection["source_path"]).resolve(strict=True)
        source.relative_to(adapter.root)
        if sha256_file(source) != episode_selection["source_sha256"]:
            raise ValueError("episode selection changed during dataset preparation")
        destination = output / "episode_selection.json"
        shutil.copyfile(source, destination)
        if sha256_file(destination) != episode_selection["source_sha256"]:
            raise ValueError("episode selection copy mismatch")
        frozen_selection = {
            "schema_version": episode_selection["schema_version"],
            "source_path": episode_selection["source_path"],
            "source_sha256": episode_selection["source_sha256"],
            "snapshot": destination.name,
            "selected_episode_ids": list(episode_selection["selected_episode_ids"]),
            "current_episode_ids": list(episode_selection["current_episode_ids"]),
        }
    for snapshot in pool_snapshots or []:
        source = adapter.root / snapshot["path"]
        if sha256_file(source) != snapshot["sha256"]:
            raise ValueError("round pool changed during dataset preparation")
        destination = output / "pool_snapshots" / (source.parent.name + ".json")
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, destination)
        if sha256_file(destination) != snapshot["sha256"]:
            raise ValueError("round pool snapshot copy mismatch")
        frozen_pools.append({**snapshot, "snapshot": str(destination.relative_to(output))})
    manifest = {
        "schema_version": "cached_takeover_dataset_v7" if has_boundary else "cached_takeover_dataset_v6",
        "pool_snapshots": frozen_pools,
        "episode_selection": frozen_selection,
        "training_round_index": training_round_index,
        "new_episode_ids": new_episode_ids,
        "sample_count": len(data.features),
        "new_episode_sample_count": new_episode_sample_count,
        "sample_role_counts": {role: int(np.sum(data.sample_roles == role))
                               for role in ("teacher_takeover", "m0_anchor")},
        "anchor_sample_count": int(data.anchor_mask.sum()),
        "source_checkpoint": str(adapter.checkpoint),
        "source_checkpoint_sha256": adapter.checkpoint_sha256,
        "native_config_sha256": sha256_file(adapter.native_config),
        "strategy_version": config.strategy_version,
        "data_config": dict(config.data),
        "target_source": "executed_teacher_six_point_command_or_m0_native_timeline_plan",
        "target_coordinate_frame": "uniad_planning_right_forward",
        "selection_policy": {
            "name": _SELECTION_POLICY_NAME,
            "stationary_command_speed_mps": _STATIONARY_COMMAND_SPEED_MPS,
            "stationary_ego_speed_mps": _STATIONARY_EGO_SPEED_MPS,
            "max_stationary_samples_per_run": _MAX_STATIONARY_SAMPLES_PER_RUN,
            "selected_samples_by_episode": selected_counts,
        },
        "feature": "planning_head.attn_module_output",
        "sources": sources,
        "arrays": {"path": array_path.name, "sha256": sha256_file(array_path)},
        "index": {"path": index_path.name, "sha256": sha256_file(index_path)},
    }
    if has_boundary:
        manifest["boundary_contract"] = adapter.feature_contract()
        manifest["cache_coverage"] = getattr(adapter, "cache_coverage", "complete")
    write_json(output / "manifest.json", manifest)
    return manifest


def _sample_routes(path: Path, manifest, data: TrainingData) -> np.ndarray:
    """Join frozen index rows to explicit origins without regrouping arrays."""
    import pandas as pd

    index = pd.read_parquet(path.parent / manifest["index"]["path"])
    if "episode_id" not in index or len(index) != len(data.features):
        raise ValueError("prepared index must bind one episode per array row")
    source_by_id = {source["episode_id"]: source for source in manifest["sources"]}
    ids = index["episode_id"].tolist()
    if any(not isinstance(episode_id, str) or episode_id not in source_by_id for episode_id in ids):
        raise ValueError("prepared index references an unknown source episode")
    actual_counts = index["episode_id"].value_counts().to_dict()
    expected_counts = manifest["selection_policy"]["selected_samples_by_episode"]
    if set(expected_counts) != set(source_by_id) or any(
            actual_counts.get(episode_id, 0) != count for episode_id, count in expected_counts.items()):
        raise ValueError("prepared index episode counts differ from frozen selection")
    expected_current = np.asarray([episode_id in manifest["new_episode_ids"] for episode_id in ids])
    if not np.array_equal(expected_current, data.current_mask):
        raise ValueError("prepared index current membership differs from arrays")
    roles = np.asarray([source_by_id[episode_id].get("sample_role", "teacher_takeover") for episode_id in ids])
    if not np.array_equal(roles, data.sample_roles):
        raise ValueError("prepared source roles differ from array order")
    if "sample_role" in index and not np.array_equal(index["sample_role"].to_numpy(), roles):
        raise ValueError("prepared index roles differ from arrays")
    if "anchor_target" in index and not np.array_equal(index["anchor_target"].to_numpy(), data.anchor_mask):
        raise ValueError("prepared index anchor membership differs from arrays")
    if "valid_command_points" not in index or not np.array_equal(
            index["valid_command_points"].to_numpy(), data.masks.sum(axis=1)):
        raise ValueError("prepared index command coverage differs from arrays")
    if "world_frame" not in index or index.duplicated(["episode_id", "world_frame"]).any():
        raise ValueError("prepared index has missing or duplicate frame identities")
    return np.asarray([source_by_id[episode_id]["route_id"] for episode_id in ids], dtype=str)


def load_dataset(path: Path, adapter, config, *, allow_frozen_upstream=False):
    manifest = load_json(path)
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("prepared dataset requires actual episode origins")
    for source in sources:
        episode = Path(source["episode"]).resolve(strict=True)
        if not (is_within(episode, adapter.root / "data/raw/posttraining_v1")
                or is_within(episode, adapter.root / "data/posttraining/b")):
            raise ValueError("prepared episode escaped accepted data roots")
        require_episode_official_map(episode, project_root=adapter.root)
        expected_metadata_sha = source.get("input_sha256", {}).get("episode.json")
        if expected_metadata_sha != sha256_file(episode / "episode.json"):
            raise ValueError("prepared episode metadata hash differs from its frozen origin")
        metadata = load_json(episode / "episode.json")
        episode_id = source.get("episode_id")
        if (not isinstance(episode_id, str) or not episode_id
                or episode_id != metadata.get("identity", {}).get("episode_id")):
            raise ValueError("prepared episode ID differs from its hash-bound episode identity")
        route = source.get("route_id")
        if not isinstance(route, str) or not route or route != route.strip():
            raise ValueError("prepared source requires an explicit route ID")
        if route != metadata.get("identity", {}).get("route_id"):
            raise ValueError("prepared route differs from its hash-bound episode identity")
    policy = manifest.get("selection_policy")
    if (not isinstance(policy, dict)
            or policy.get("name") != _SELECTION_POLICY_NAME
            or policy.get("stationary_command_speed_mps") != _STATIONARY_COMMAND_SPEED_MPS
            or policy.get("stationary_ego_speed_mps") != _STATIONARY_EGO_SPEED_MPS
            or policy.get("max_stationary_samples_per_run") != _MAX_STATIONARY_SAMPLES_PER_RUN):
        raise ValueError("prepared dataset has an unsupported selection policy")
    source_checkpoint_matches = manifest["source_checkpoint_sha256"] == adapter.checkpoint_sha256
    if (manifest["schema_version"] not in ("cached_takeover_dataset_v5", "cached_takeover_dataset_v6", "cached_takeover_dataset_v7")
            or manifest["target_source"] not in (
                "executed_teacher_six_point_command",
                "executed_teacher_six_point_command_or_m0_native_timeline_plan")
            or manifest["target_coordinate_frame"] != "uniad_planning_right_forward"
            or (not source_checkpoint_matches and not allow_frozen_upstream)
            or manifest["native_config_sha256"] != sha256_file(adapter.native_config)
            or manifest["strategy_version"] != config.strategy_version
            or manifest["data_config"] != dict(config.data)):
        raise ValueError("prepared dataset does not match the training inputs")
    round_index = manifest.get("training_round_index")
    if (isinstance(round_index, bool) or not isinstance(round_index, int)
            or round_index <= 0):
        raise ValueError("prepared dataset has an invalid training round")
    source_ids = [source["episode_id"] for source in manifest["sources"]]
    new_ids = manifest.get("new_episode_ids")
    selected_counts = policy["selected_samples_by_episode"]
    if (len(source_ids) != len(set(source_ids)) or not isinstance(new_ids, list)
            or not new_ids or len(new_ids) != len(set(new_ids))
            or not set(new_ids).issubset(source_ids)
            or manifest.get("new_episode_sample_count") != sum(
                selected_counts[episode_id] for episode_id in new_ids)
            or manifest["new_episode_sample_count"] <= 0):
        raise ValueError("prepared dataset has inconsistent round membership")
    selection = manifest.get("episode_selection")
    if selection is not None:
        frozen = (path.parent / selection["snapshot"]).resolve(strict=True)
        if sha256_file(frozen) != selection["source_sha256"]:
            raise ValueError("episode selection snapshot hash mismatch")
        payload = load_json(frozen)
        selected_ids = [entry["episode_id"] for entry in payload["episodes"]]
        if (payload.get("schema_version") != selection["schema_version"]
                or selected_ids != selection["selected_episode_ids"]
                or payload.get("selected_episode_ids") not in (None, selected_ids)
                or payload.get("current_episode_ids") != selection["current_episode_ids"]):
            raise ValueError("episode selection snapshot content mismatch")
        source_ids = [source["episode_id"] for source in manifest["sources"]]
        if source_ids != selection["selected_episode_ids"]:
            raise ValueError("prepared sources differ from episode selection")
        if manifest["new_episode_ids"] != selection["current_episode_ids"]:
            raise ValueError("prepared current set differs from episode selection")
    for snapshot in manifest.get("pool_snapshots", []):
        frozen = (path.parent / snapshot["snapshot"]).resolve(strict=True)
        frozen.relative_to(path.parent.resolve())
        if sha256_file(frozen) != snapshot["sha256"]:
            raise ValueError("prepared round pool snapshot hash mismatch")
    for key in ("arrays", "index"):
        source = path.parent / manifest[key]["path"]
        source.resolve(strict=True).relative_to(path.parent.resolve())
        if sha256_file(source) != manifest[key]["sha256"]:
            raise ValueError("prepared dataset hash mismatch: " + key)
    for source in manifest["sources"]:
        raw_manifest = Path(source["episode"]) / "manifest.json"
        resolved = raw_manifest.resolve(strict=True)
        if not (is_within(resolved, adapter.root / "data/raw/posttraining_v1")
                or is_within(resolved, adapter.root / "data/posttraining/b")):
            raise ValueError("prepared raw manifest escaped accepted data roots")
        if sha256_file(raw_manifest) != source["input_sha256"]["manifest.json"]:
            raise ValueError("raw manifest changed after preparation")
        metadata = load_json(raw_manifest.parent / "episode.json")
        if not source_checkpoint_matches and allow_frozen_upstream:
            student = metadata.get("student")
            if not isinstance(student, dict):
                raise ValueError("frozen-upstream reuse requires recorded feature checkpoint provenance")
            adapter.verify_feature_checkpoint(student)
        role = source.get("sample_role", "teacher_takeover")
        if role == "m0_anchor":
            if (source.get("teacher_version") != "not_applicable"
                    or metadata.get("control_authority") != "student"
                    or metadata.get("identity", {}).get("episode_role") != "anchor"):
                raise ValueError("dataset M0 anchor provenance differs from raw episode")
        elif role == "teacher_takeover":
            if source["teacher_version"] != metadata["teacher"]["teacher_version"]:
                raise ValueError("dataset Teacher provenance differs from raw episode")
        else:
            raise ValueError("dataset has unknown sample role: " + str(role))
    with np.load(path.parent / manifest["arrays"]["path"], allow_pickle=False) as arrays:
        if manifest["schema_version"] in ("cached_takeover_dataset_v6", "cached_takeover_dataset_v7"):
            required = {"features", "targets", "masks", "current_mask",
                        "anchor_targets", "anchor_mask", "sample_roles"}
            if not required.issubset(arrays.files):
                raise ValueError("prepared dataset is missing explicit sample-role arrays")
            data = TrainingData(
                arrays["features"], arrays["targets"], arrays["masks"],
                arrays["current_mask"], arrays["anchor_targets"],
                arrays["anchor_mask"], arrays["sample_roles"],
                boundary_features=arrays["boundary_features"] if manifest["schema_version"] == "cached_takeover_dataset_v7" else None)
        else:
            data = TrainingData(
                arrays["features"], arrays["targets"], arrays["masks"],
                arrays["current_mask"], np.zeros_like(arrays["targets"]),
                np.zeros(len(arrays["features"]), dtype=bool),
                np.full(len(arrays["features"]), "teacher_takeover", dtype="U32"))
    data.validate()
    if manifest["schema_version"] in ("cached_takeover_dataset_v6", "cached_takeover_dataset_v7"):
        expected_anchor_count = int(manifest.get("anchor_sample_count", -1))
        if expected_anchor_count != int(data.anchor_mask.sum()):
            raise ValueError("prepared anchor sample count mismatch")
        role_counts = manifest.get("sample_role_counts", {})
        if any(int(role_counts.get(role, -1)) != int(np.sum(data.sample_roles == role))
               for role in ("teacher_takeover", "m0_anchor")):
            raise ValueError("prepared sample role counts mismatch")
    if (len(data.features) != manifest["sample_count"]
            or int(data.current_mask.sum()) != manifest["new_episode_sample_count"]):
        raise ValueError("prepared sample count mismatch")
    data = replace(data, route_ids=_sample_routes(path, manifest, data))
    data.validate()
    if hasattr(adapter, "validate_dataset"):
        adapter.validate_dataset(data, manifest)
    imitation = getattr(config, "imitation", {})
    validate_route_weights(imitation.get("route_weights", {}), data.route_ids.tolist())
    return data, manifest
