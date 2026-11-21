"""Explicit, immutable head-only recovery from hash-bound full planning inputs."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch

from src.onsite_common.posttraining.v1.artifacts import load_json, sha256_file, write_json
from src.onsite_common.posttraining.v1.data_preparation.manifest import load_dataset
from src.onsite_uniad.collection.native_capture import load_payload, load_planner_pos
from src.onsite_uniad.collection.planning_features import (
    CACHE_SCHEMA, PlanningFeatureCapture)
from .planning_tail import NativePlanningTail, build_native_head

# Recorded AMP quantities are compared at their native half precision. The
# float32 fit is also measured separately; it is not called bitwise AMP parity.
PARITY_LIMITS = {"attention_max_abs": 0.004, "recorded_plan_max_abs_m": 0.03,
                 "suffix_max_abs_m": 0.002, "fit_fp32_max_abs_m": 0.03}


def _bound_file(episode, name, entries):
    path = episode / name
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != episode.parent):
        raise ValueError("native cache input symlink is forbidden")
    path.resolve(strict=True).relative_to(episode.resolve())
    entry = entries.get(name)
    if (entry is None or path.stat().st_size != entry["size"]
            or sha256_file(path) != entry["sha256"]):
        raise ValueError("native cache input hash/size mismatch: " + name)
    return path


def derive_cache(adapter, dataset: Path, config, output: Path, device: str):
    """Read selected real full inputs once; save only v256 and source evidence."""
    if output.exists():
        raise FileExistsError(output)
    import inspect
    code_inputs = [Path(__file__), Path(__file__).with_name("planning_tail.py"),
                   Path(__file__).with_name("posttraining_adapter.py"),
                   adapter.root / "src/onsite_uniad/collection/planning_features.py",
                   adapter.root / "third_party/upstream/Bench2DriveZoo/mmcv/models/dense_heads/planning_head.py",
                   Path(inspect.getfile(torch.nn.TransformerDecoderLayer))]
    code_provenance = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(adapter.root), text=True).strip(),
        "worktree_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=str(adapter.root), text=True),
        "source_sha256": {str(path): sha256_file(path) for path in code_inputs},
        "purpose": "offline_head_parity_and_small_cache_derivation"}
    data, frozen = load_dataset(dataset, adapter, config)
    index = pd.read_parquet(dataset.parent / frozen["index"]["path"])
    sources = {source["episode_id"]: source for source in frozen["sources"]}
    head = build_native_head(adapter.native_config, adapter.state).eval().to(device)
    tail = NativePlanningTail(head).eval().to(device)
    capture = PlanningFeatureCapture({})
    increments = []
    handles = [head.attn_module.layers[2].norm2.register_forward_pre_hook(capture.capture_norm2),
               head.attn_module.register_forward_hook(capture.capture_attention),
               head.reg_branch.register_forward_hook(lambda m, a, y: increments.append(y.detach().clone()))]
    vectors, rows, uncovered = [], [], []
    episode_inputs = {}
    maxima = {key: 0.0 for key in PARITY_LIMITS}
    previous_flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        for episode_id, selected in index.groupby("episode_id", sort=False):
            origin = sources[episode_id]
            episode = Path(origin["episode"])
            adapter.verify_feature_checkpoint(origin["feature_checkpoint"])
            metadata = load_json(episode / "episode.json")
            entries = {entry["file"]: entry for entry in load_json(episode / "manifest.json")["files"]}
            timeline = pd.read_parquet(_bound_file(episode, "timeline.parquet", entries)).set_index("carla_world_frame")
            episode_inputs[episode_id] = {"episode": str(episode),
                "raw_manifest_sha256": sha256_file(episode / "manifest.json"),
                "checkpoint_sha256": metadata["student"]["checkpoint_sha256"]}
            for row_id, row in selected.iterrows():
                frame = int(row["world_frame"])
                native_row = timeline.loc[frame]
                step = int(native_row["agent_step"])
                # The raw writer's numeric filename is an explicit contract;
                # only files registered in this exact manifest can be consumed.
                name = "student/{:08d}.npz".format(step)
                if name not in entries:
                    uncovered.append({"episode_id": episode_id, "world_frame": frame,
                                      "reason": "no_registered_full_planning_input"})
                    continue
                path = _bound_file(episode, name, entries)
                payload = load_payload(path)
                required = {"planner_bev_embed", "planner_sdc_traj_query", "planner_sdc_track_query",
                            "planner_command", "planner_bev_pos_sha256", "planner_occ_mask_present"}
                if not required.issubset(payload):
                    uncovered.append({"episode_id": episode_id, "world_frame": frame,
                                      "reason": "registered_cache_lacks_full_planning_inputs"})
                    continue
                precision = native_row["state"].get("uniad_precision")
                if precision not in ("amp_mixed", "amp_fp16", "tf32", "fp32"):
                    raise ValueError("head recovery requires recorded native precision")
                if precision in ("amp_mixed", "amp_fp16") and not device.startswith("cuda"):
                    raise ValueError("recorded CUDA AMP head recovery requires a CUDA device")
                if (not native_row["model_forward"] or native_row["student_prediction_source_step"] != step
                        or abs(float(row["time"]) - native_row["carla_elapsed_seconds"]) > 1e-5
                        or row["sample_role"] != "teacher_takeover"):
                    raise ValueError("head recovery frame/forward/role mismatch")
                pos_digest = payload["planner_bev_pos_sha256"].tobytes().hex()
                asset = metadata["student"]["planner_assets"][pos_digest]
                pos_path = _bound_file(episode, asset["path"], entries)
                if sha256_file(pos_path) != asset["sha256"]:
                    raise ValueError("planner position source SHA mismatch")
                position = load_planner_pos(episode / "student", payload["planner_bev_pos_sha256"])
                to_tensor = lambda value: torch.from_numpy(value).to(device)
                args = [to_tensor(payload["planner_bev_embed"]),
                        to_tensor(payload["planner_occ_mask"]) if payload["planner_occ_mask_present"].item() else None,
                        to_tensor(position), to_tensor(payload["planner_sdc_traj_query"]),
                        to_tensor(payload["planner_sdc_track_query"]),
                        to_tensor(payload["planner_command"].reshape(1))]
                torch.backends.cuda.matmul.allow_tf32 = precision != "fp32"
                torch.backends.cudnn.allow_tf32 = precision != "fp32"
                capture.begin_frame()
                increments.clear()
                context = torch.autocast("cuda", dtype=torch.float16) if precision in ("amp_mixed", "amp_fp16") else nullcontext()
                with torch.inference_mode(), context:
                    result = head(*args)["sdc_traj"][0]
                    v = np.asarray(capture.vector, dtype=capture.dtype)
                    if len(increments) != 1:
                        raise ValueError("head recovery did not capture one native regression forward")
                    # Native head computes cumsum under autocast and assigns it
                    # back into the original regression-output dtype in place.
                    suffix = tail(to_tensor(v[None])).reshape(1, 6, 2)
                    suffix[..., :2] = torch.cumsum(suffix[..., :2], dim=1)
                    native_plan = increments[0].reshape(1, 6, 2)
                    native_plan[..., :2] = torch.cumsum(native_plan[..., :2], dim=1)
                    suffix, native_plan = suffix[0], native_plan[0]
                original_y = np.asarray(native_row["features"]["compact_feature"]["planning_attn_256"], np.float32)
                with torch.no_grad():
                    fit_plan = tail(to_tensor(v[None]).float()).reshape(1, 6, 2).cumsum(1)[0]
                    baseline = head.reg_branch(to_tensor(original_y[None])).reshape(1, 6, 2).cumsum(1)[0]
                errors = {
                    "attention_max_abs": float(np.max(np.abs(np.asarray(capture.attention) - original_y))),
                    "recorded_plan_max_abs_m": float(np.max(np.abs(result.cpu().float().numpy() - np.stack([np.asarray(point, np.float32) for point in native_row["plan"]])))),
                    "suffix_max_abs_m": float((suffix - native_plan).abs().max()),
                    "fit_fp32_max_abs_m": float((fit_plan - baseline).abs().max()),
                }
                if any(not np.isfinite(value) or value > PARITY_LIMITS[key] for key, value in errors.items()):
                    raise ValueError("real native head parity failed for {} frame {}: {}".format(episode_id, frame, errors))
                for key in maxima:
                    maxima[key] = max(maxima[key], errors[key])
                vectors.append(v)
                rows.append({"episode_id": episode_id, "world_frame": frame, "agent_step": step,
                             "time": float(row["time"]), "dataset_row": int(row_id),
                             "dtype": capture.dtype, "precision": precision,
                             "input": name, "input_sha256": entries[name]["sha256"],
                             "position": asset["path"], "position_sha256": asset["sha256"],
                             "parity": errors})
        if not vectors:
            raise ValueError("dataset has no verified full planning inputs; online small-cache collection is required")
        if len({str(v.dtype) for v in vectors}) != 1:
            raise ValueError("native boundary cache cannot silently mix/cast producer dtypes")
        if any(sha256_file(Path(path)) != digest for path, digest in code_provenance["source_sha256"].items()):
            raise RuntimeError("native head derivation code changed during this verification")
        output.mkdir(parents=True)
        arrays = output / "boundary.npz"
        np.savez_compressed(arrays, boundary_features=np.stack(vectors))
        result = {"schema_version": CACHE_SCHEMA, "kind": "native_head_only_parity",
            "feature_contract": adapter.feature_contract(), "producer_checkpoint_sha256": adapter.checkpoint_sha256,
            "source_dataset": str(dataset), "source_dataset_sha256": sha256_file(dataset),
            "source_inputs": episode_inputs, "frames": rows, "sample_count": len(rows),
            "uncovered": uncovered, "parity_limits": PARITY_LIMITS, "parity_maxima": maxima,
            "dtype": str(vectors[0].dtype), "shape": [1, 1, 256],
            "device": device, "torch_version": torch.__version__, "code_provenance": code_provenance,
            "forward_source": "native_head_only_from_hash_bound_recorded_inputs",
            "arrays": {"path": arrays.name, "sha256": sha256_file(arrays)},
            "status": "PASS", "coverage": "partial" if uncovered else "complete"}
        write_json(output / "manifest.json", result)
        return result
    finally:
        for handle in handles:
            handle.remove()
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous_flags


def load_cache(adapter, path: Path, expected_sha=None):
    if path.is_symlink():
        raise ValueError("derived cache manifest symlink is forbidden")
    path = path.resolve(strict=True)
    path.relative_to(adapter.root / "data/posttraining/b")
    digest = sha256_file(path)
    if expected_sha is not None and expected_sha != digest:
        raise ValueError("derived cache manifest SHA mismatch")
    if adapter._cache is not None and adapter._cache[0] == (str(path), digest):
        return adapter._cache[1:]
    manifest = load_json(path)
    if (manifest.get("schema_version") != CACHE_SCHEMA or manifest.get("kind") != "native_head_only_parity"
            or manifest.get("feature_contract") != adapter.feature_contract()
            or manifest.get("status") != "PASS" or manifest.get("shape") != [1, 1, 256]
            or manifest.get("parity_limits") != PARITY_LIMITS):
        raise ValueError("derived cache native source/boundary/parity mismatch")
    provenance = manifest.get("code_provenance")
    if (not isinstance(provenance, dict) or not provenance.get("source_sha256")
            or not isinstance(provenance.get("worktree_status"), str)
            or not isinstance(provenance.get("git_commit"), str)):
        raise ValueError("derived cache requires actual code source provenance")
    dataset = Path(manifest["source_dataset"])
    dataset.resolve(strict=True).relative_to(adapter.root / "data/posttraining/b")
    if sha256_file(dataset) != manifest["source_dataset_sha256"]:
        raise ValueError("derived cache source dataset changed")
    source_dataset = load_json(dataset)
    source_checkpoint = Path(source_dataset["source_checkpoint"])
    source_checkpoint.resolve(strict=True).relative_to(adapter.root)
    if (source_dataset["source_checkpoint_sha256"] != manifest["producer_checkpoint_sha256"]
            or sha256_file(source_checkpoint) != manifest["producer_checkpoint_sha256"]):
        raise ValueError("derived cache original producer checkpoint identity mismatch")
    array_path = path.parent / manifest["arrays"]["path"]
    array_path.resolve(strict=True).relative_to(path.parent)
    if array_path.is_symlink() or sha256_file(array_path) != manifest["arrays"]["sha256"]:
        raise ValueError("derived cache arrays SHA mismatch")
    with np.load(array_path, allow_pickle=False) as values:
        vectors = values["boundary_features"]
    rows = manifest["frames"]
    if (vectors.shape != (len(rows), 256) or len(rows) != manifest["sample_count"]
            or vectors.dtype.name != manifest["dtype"] or vectors.dtype.name not in ("float32", "float16")
            or not np.isfinite(vectors).all()):
        raise ValueError("invalid derived native cache shape/dtype")
    if any(row["episode_id"] not in manifest["source_inputs"]
           or isinstance(row["world_frame"], bool) or not isinstance(row["world_frame"], int)
           or isinstance(row["agent_step"], bool) or not isinstance(row["agent_step"], int)
           or not np.isfinite(row["time"]) or row["dtype"] != manifest["dtype"]
           or row["precision"] not in ("fp32", "tf32", "amp_mixed", "amp_fp16") for row in rows):
        raise ValueError("invalid derived cache source/frame identity")
    positions = {(row["episode_id"], row["world_frame"]): i for i, row in enumerate(rows)}
    if len(positions) != len(rows):
        raise ValueError("duplicate derived cache frame")
    for episode_id, source in manifest["source_inputs"].items():
        episode = Path(source["episode"])
        episode.resolve(strict=True).relative_to(adapter.root / "data/posttraining/b")
        if sha256_file(episode / "manifest.json") != source["raw_manifest_sha256"]:
            raise ValueError("derived cache raw source changed")
        entries = {entry["file"]: entry for entry in load_json(episode / "manifest.json")["files"]}
        for row in rows:
            if row["episode_id"] == episode_id:
                if (entries[row["input"]]["sha256"] != row["input_sha256"]
                        or entries[row["position"]]["sha256"] != row["position_sha256"]
                        or any(not np.isfinite(row["parity"][key]) or row["parity"][key] > limit
                               for key, limit in PARITY_LIMITS.items())):
                    raise ValueError("derived cache raw/parity binding mismatch")
    adapter._cache = ((str(path), digest), manifest, vectors, positions)
    return manifest, vectors, positions


def apply_derived_cache(adapter, sample, timeline):
    manifest, values, positions = load_cache(adapter, adapter.cache_manifest)
    episode_id = sample.provenance["episode_id"]
    selected, vectors = [], []
    for i, (frame, elapsed, step) in enumerate(zip(sample.frames, sample.times, timeline["agent_step"])):
        row_id = positions.get((episode_id, int(frame)))
        if row_id is None:
            if adapter.cache_coverage == "complete" and sample.masks[i].any():
                raise ValueError("derived cache missing selected native frame; use explicit available-only coverage or collect")
            continue
        row = manifest["frames"][row_id]
        if row["agent_step"] != step or abs(row["time"] - elapsed) > 1e-5:
            raise ValueError("derived cache forward identity differs from raw timeline")
        selected.append(i)
        vectors.append(values[row_id])
    selected = np.asarray(selected, dtype=np.int64)
    provenance = dict(sample.provenance, planning_cache={
        "kind": "native_head_only_parity", "feature_contract": manifest["feature_contract"],
        "manifest": str(adapter.cache_manifest.resolve()), "manifest_sha256": sha256_file(adapter.cache_manifest),
        "coverage_policy": adapter.cache_coverage, "original_episode_frames": len(sample.frames),
        "included_episode_frames": len(selected)})
    return replace(sample, features=sample.features[selected], targets=sample.targets[selected],
        masks=sample.masks[selected], frames=sample.frames[selected], times=sample.times[selected],
        clips=[sample.clips[i] for i in selected], provenance=provenance, ego_speed_mps=sample.ego_speed_mps[selected],
        anchor_targets=sample.anchor_targets[selected] if sample.anchor_targets is not None else None,
        anchor_mask=sample.anchor_mask[selected] if sample.anchor_mask is not None else None,
        boundary_features=np.stack(vectors) if vectors else np.empty((0, 256), values.dtype))
