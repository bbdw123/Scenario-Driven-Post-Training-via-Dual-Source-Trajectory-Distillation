"""Canonical cached native planning imitation orchestration."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import time

import torch

from src.onsite_common.experiments.identity import RunIdentity, RunPaths
from src.onsite_common.experiments.seeds import seed_runtime, verify_process_seed_application
from src.onsite_common.posttraining.engine.checkpoints import CheckpointLineage, register_candidate
from .artifacts import sha256_file, write_json
from .data_preparation.manifest import load_dataset
from .pool import pool_dir
from .trainer import CachedTrainer


def train(project, adapter, dataset: Path, run_id: str, seed, device: str, *, allow_frozen_upstream=False):
    """Run the configured fixed imitation budget and export one candidate."""
    data, manifest = load_dataset(dataset, adapter, project.training,
                                  allow_frozen_upstream=allow_frozen_upstream)
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(project.root), text=True)
    if dirty.strip():
        raise RuntimeError("commit verified source changes before training")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(project.root), text=True).strip()
    identity = RunIdentity.create(
        "stage1", project.training.data["source"], "posttraining_uniad",
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "uniad", run_id, 0, batch_id=run_id)
    paths = RunPaths.for_identity(project.root, identity)
    scope = getattr(adapter, "scope", "regression")
    paths.reserve(project.bundle_sha256(), "cached_planning_" + scope)
    for directory in (paths.results_dir, paths.logs_dir, paths.report_dir):
        directory.mkdir(exist_ok=True)
    print("experiment_dir=" + str(paths.experiment_dir), flush=True)
    seed_path = paths.active_dir / "seed_manifest.json"
    write_json(seed_path, seed)
    applied = seed_runtime(seed)
    applied_path = paths.active_dir / "applied_seeds.json"
    write_json(applied_path, {
        "schema_version": "applied_seeds_v1", "seed_manifest": str(seed_path),
        "python_hash_seed": int(os.environ["PYTHONHASHSEED"]), "process_rng": applied,
        "traffic_manager_application": "not_applicable_training",
        "torch_determinism": {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}})
    verify_process_seed_application(seed_path, applied_path, execution="training")
    config_path = paths.record_dir / "resolved_config.json"
    distill_weight = project.training.optimizer["m0_output_distill_weight"]
    trainable_scope = "planning_head.reg_branch" if scope == "regression" else "planning_head.native_tail_12"
    boundary_contract = adapter.feature_contract() if scope == "planning_tail" else None
    loss_source = "masked_imitation_mse_fixed_{}_epochs".format(
        project.training.imitation["max_epochs"])
    if project.training.imitation["route_weights"]:
        loss_source += "_route_weighted"
    if distill_weight > 0:
        loss_source += "_m0_output_distill"
    write_json(config_path, {
        "config_sources": list(project.config_records()),
        "config_bundle_sha256": project.bundle_sha256(),
        "training": project.training_config, "device": device,
        "checkpoint": str(adapter.checkpoint), "checkpoint_sha256": adapter.checkpoint_sha256,
        "dataset_manifest": str(dataset), "dataset_manifest_sha256": sha256_file(dataset),
        "dataset_source_checkpoint_sha256": manifest["source_checkpoint_sha256"],
        "reuse_frozen_upstream": bool(allow_frozen_upstream),
        "training_round_index": manifest["training_round_index"],
        "seed_manifest": str(seed_path), "seed_manifest_sha256": sha256_file(seed_path),
        "new_episode_ids": manifest["new_episode_ids"], "code_commit": commit,
        "native_config_sha256": sha256_file(adapter.native_config),
        "trainable_scope": trainable_scope,
        "boundary_contract": boundary_contract, "dropout_mode": "eval",
        "feature_reuse": (
            "exact_cached_feature_with_verified_frozen_upstream_reuse"
            if allow_frozen_upstream and scope == "regression"
            else ("exact_online_attention_output_with_frozen_upstream"
                  if scope == "regression" else "manifest_bound_native_pre_norm2")),
        "strategy": loss_source,
    })
    started = time.monotonic()
    trainer = CachedTrainer(adapter.build_model(), data, project.training, paths.results_dir, device)
    results = {"initial": trainer.evaluate(), "candidates": {}, "sample_count": len(data.features),
               "experiment_dir": str(paths.experiment_dir),
               "scope": scope, "boundary_contract": boundary_contract, "dropout_mode": "eval", "student_evaluation": "pending",
               "training_phases": ["imitation"],
               "route_weights": dict(project.training.imitation["route_weights"])}
    try:
        state, metrics = trainer.fit_phase("imitation")
        temporary = paths.active_dir / "export.pth"
        audit = adapter.export(state, temporary, {
            "training_experiment": identity.experiment_id, "phase": "imitation",
            "source_checkpoint_sha256": adapter.checkpoint_sha256,
            "training_scope": trainable_scope,
            "boundary_contract": boundary_contract, "dropout_mode": "eval",
            "epochs": metrics["epochs"], "training_phases": ["imitation"],
            "route_weights": metrics["route_weights"],
            "effective_route_weights": metrics["effective_route_weights"]})
        lineage = CheckpointLineage(
            source_checkpoint=str(adapter.checkpoint), source_checkpoint_sha256=adapter.checkpoint_sha256,
            data_manifest=str(dataset), data_manifest_sha256=sha256_file(dataset),
            config=str(config_path), config_sha256=sha256_file(config_path),
            seed_manifest=str(seed_path), seed_manifest_sha256=sha256_file(seed_path),
            code_commit=commit, loss_source=loss_source,
            trainable_scope=trainable_scope, training_data_kind="real_closed_loop",
            dataset_batch_id=dataset.parent.name, derived_dataset_id=dataset.parent.name,
            student_model="uniad", strategy_version=project.training.strategy_version)
        candidate = register_candidate(project.root, temporary, model="uniad", stage="stage1",
                                       run_id=run_id + "-imitation", lineage=lineage)
        temporary.unlink()
        round_checkpoint = (pool_dir(project.root, manifest["training_round_index"])
                            / "checkpoints" / run_id / "imitation.pth")
        round_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        os.link(candidate["checkpoint_path"], round_checkpoint)
        if sha256_file(round_checkpoint) != candidate["checkpoint_sha256"]:
            raise RuntimeError("round checkpoint hash mismatch")
        results["candidates"]["imitation"] = {"metrics": metrics, "weight_audit": audit,
                                                "registration": candidate,
                                                "round_checkpoint": str(round_checkpoint)}
        write_json(paths.results_dir / "training.json", results, overwrite=True)
        expected_epochs = project.training.imitation["max_epochs"]
        if not metrics["completed"] or metrics["epochs"] != expected_epochs:
            results.update(status="INCOMPLETE", reason="fixed imitation epoch fit did not complete")
            write_json(paths.results_dir / "training.json", results, overwrite=True)
            raise RuntimeError(results["reason"])
        if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(project.root), text=True).strip() != commit:
            raise RuntimeError("training code changed during this run")
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=str(project.root), text=True).strip():
            raise RuntimeError("training source changed during this run")
        results.update(status="PASS", elapsed_seconds=time.monotonic() - started,
                       optimizer_steps=trainer.steps)
        write_json(paths.results_dir / "training.json", results, overwrite=True)
        write_json(paths.results_dir / "progress.json", {
            "status": "PASS", "completed_steps": trainer.steps,
            "epochs": expected_epochs,
            "elapsed_seconds": results["elapsed_seconds"], "metrics": trainer.evaluate(),
            "training_phases": ["imitation"]}, overwrite=True)
        final_sha = results["candidates"]["imitation"]["registration"]["checkpoint_sha256"]
        paths.finalize(code_commit=commit, seed_manifest_sha256=sha256_file(seed_path),
                       source_checkpoint_sha256=adapter.checkpoint_sha256,
                       output_checkpoint_sha256=final_sha,
                       raw_episode_ids=tuple(source["episode_id"] for source in manifest["sources"]),
                       dataset_manifest_sha256=sha256_file(dataset),
                       result_paths=(paths.results_dir / "training.json",), status="pass")
    except Exception as error:
        write_json(paths.results_dir / "progress.json", {
            "status": "FAIL", "pid": os.getpid(), "error": repr(error),
            "completed_steps": trainer.steps, "training_phases": ["imitation"]}, overwrite=True)
        raise
    return results
