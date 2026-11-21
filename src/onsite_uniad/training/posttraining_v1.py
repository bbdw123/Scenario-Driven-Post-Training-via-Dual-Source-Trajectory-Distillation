"""Prepare and train UniAD from recorded Teacher takeover planning features."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--mode", choices=("pool-add", "prepare", "train", "full", "derive-cache", "world-on-rails"), default="full")
    value.add_argument("--episode", type=Path,
                       help="one completed B raw episode to admit with --mode pool-add")
    value.add_argument("--round-index", type=int,
                       help="positive training round number recorded in the dataset manifest")
    value.add_argument("--dataset-id", help="immutable prepared dataset identity")
    value.add_argument("--training-scope", choices=("regression", "planning_tail"),
                       help="native four-tensor regression or twelve-tensor small-cache planning tail")
    value.add_argument("--cache-id", help="new immutable round-local cache identity for --mode derive-cache")
    value.add_argument("--cache-manifest", type=Path,
                       help="explicit verified head-only cache to use during dataset preparation")
    value.add_argument("--rails-spec", type=Path,
                       help="explicit world_on_rails_run_v1 binding for pre-CARLA validation")
    value.add_argument("--cache-coverage", choices=("complete", "available-only"), default="complete",
                       help="explicitly allow a paired dataset restricted to verified recovered frames")
    value.add_argument("--training-seed-id",
                       help="shared descriptive training RNG identity; defaults to dataset ID, using project seed")
    value.add_argument("--run-id", help="new immutable training/candidate identity")
    value.add_argument("--checkpoint", type=Path, help="defaults to the configured official UniAD checkpoint")
    value.add_argument("--device", help="defaults to training.yaml")
    value.add_argument("--epochs", type=int,
                       help="explicit fixed imitation budget for a short offline experiment")
    value.add_argument("--batch-size", type=int, default=8,
                       help="World-on-Rails verified frame batch size (1-32)")
    value.add_argument("--updates-per-batch", type=int, default=1,
                       help="World-on-Rails optimizer updates per rollout batch (1-4)")
    value.add_argument("--learning-rate", type=float,
                       help="explicit imitation learning rate override")
    value.add_argument("--anchor-weight", type=float,
                       help="explicit M0 anchor loss weight override")
    value.add_argument("--m0-output-distill-weight", type=float,
                       help="explicit deterministic M0 output-proximity loss weight")
    value.add_argument("--route-weight", action="append", metavar="ROUTE=WEIGHT",
                       help="repeatable Teacher imitation route weight; unspecified routes keep weight 1")
    value.add_argument("--selection-manifest", type=Path,
                       help="explicit hash-bound episode subset under the round selections directory")
    value.add_argument("--reuse-frozen-upstream", action="store_true",
                       help="explicitly reuse a cached dataset when its recorded frozen upstream matches the training checkpoint")
    value.add_argument("--dry-run", action="store_true")
    return value


def _route_weight_overrides(values):
    """Parse each explicit override once; duplicate route keys are errors."""
    from src.onsite_common.configuration.training import validate_route_weights
    weights = {}
    for value in values or []:
        if value.count("=") != 1:
            raise ValueError("--route-weight requires ROUTE=WEIGHT")
        route, number = value.split("=")
        if route in weights:
            raise ValueError("duplicate --route-weight for " + route)
        try:
            weight = float(number)
        except ValueError as error:
            raise ValueError("--route-weight requires a numeric weight") from error
        weights.update(validate_route_weights({route: weight}))
    return weights


def _training_seed_manifest(project_seed: int, dataset_id: str,
                            seed_identity=None, overrides=None):
    """Derive every RNG stream from the project seed and recorded identity."""
    from src.onsite_common.experiments.identity import validate_id
    from src.onsite_common.experiments.seeds import build_seed_manifest
    identity = dataset_id if seed_identity is None else seed_identity
    validate_id(identity)
    if seed_identity is not None and identity.isdecimal():
        raise ValueError("--training-seed-id requires a descriptive identity, not a numeric seed")
    manifest = build_seed_manifest(
        project_seed, "posttraining_" + identity, 0,
        config={"seed": {"project_seed": project_seed},
                "training_overrides": overrides or {}})
    manifest["training_seed_identity"] = identity
    manifest["training_seed_identity_source"] = "dataset_id" if seed_identity is None else "explicit_cli"
    return manifest


def _run_world_on_rails(args):
    if args.rails_spec is None:
        raise ValueError("--mode world-on-rails requires --rails-spec")
    from src.onsite_uniad.training.world_model_adapter import (
        validate_world_on_rails_spec, validate_world_on_rails_budget,
        run_world_on_rails,
    )
    evidence = validate_world_on_rails_spec(ROOT, args.rails_spec)
    epochs, batch_size, updates_per_batch = validate_world_on_rails_budget(
        epochs=1 if args.epochs is None else args.epochs,
        batch_size=args.batch_size,
        updates_per_batch=args.updates_per_batch)
    if args.dry_run:
        print(json.dumps({
            "status": "VALIDATED_DRY_RUN",
            "mode": "world-on-rails",
            "evidence": evidence,
            "carla_started": False,
            "world_rollout_executed": False,
        }, indent=2, sort_keys=True))
        return 0
    if args.checkpoint is None:
        raise ValueError("--mode world-on-rails requires an explicit --checkpoint")
    if args.run_id is None:
        raise ValueError("--mode world-on-rails requires an explicit --run-id")
    from src.onsite_common.configuration import ProjectConfig
    project = ProjectConfig.load(ROOT)
    native_config = ROOT / project.training.models["uniad"]["native_config"]
    checkpoint = args.checkpoint.resolve(strict=True)
    result = run_world_on_rails(
        ROOT, args.rails_spec, checkpoint, native_config,
        device=args.device or project.training.runtime["device"],
        run_id=args.run_id, epochs=epochs, batch_size=batch_size,
        updates_per_batch=updates_per_batch)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


def main():
    args = parser().parse_args()
    if args.mode == "world-on-rails":
        return _run_world_on_rails(args)
    from src.onsite_common.configuration import ProjectConfig
    from src.onsite_common.configuration.training import TrainingConfig
    from src.onsite_common.experiments.identity import validate_id
    project = ProjectConfig.load(ROOT)
    route_overrides = _route_weight_overrides(args.route_weight)
    if args.mode == "derive-cache":
        if not args.cache_id or args.run_id or args.cache_manifest or args.training_scope not in (None, "regression"):
            raise ValueError("derive-cache needs new --cache-id and a frozen regression dataset, without training")
        validate_id(args.cache_id)
    elif args.cache_id:
        raise ValueError("--cache-id is only valid for derive-cache")
    if args.cache_manifest and args.mode not in ("prepare", "full"):
        raise ValueError("--cache-manifest is only valid for explicit dataset preparation")
    if args.cache_coverage != "complete" and args.cache_manifest is None:
        raise ValueError("available-only coverage requires an explicit --cache-manifest")
    if args.reuse_frozen_upstream and args.mode not in ("train", "full"):
        raise ValueError("--reuse-frozen-upstream is only valid for train/full")
    if args.mode == "pool-add" and args.training_scope is not None:
        raise ValueError("training scope does not alter pool admission")
    if route_overrides and args.mode == "pool-add":
        raise ValueError("route weights apply to training, not pool admission")
    override = {"epochs": args.epochs, "learning_rate": args.learning_rate,
                "anchor_weight": args.anchor_weight,
                "m0_output_distill_weight": args.m0_output_distill_weight}
    if args.route_weight is not None:
        override["route_weights"] = route_overrides
    if any(value is not None for value in override.values()) or args.training_scope is not None:
        if args.epochs is not None and args.epochs <= 0:
            raise ValueError("--epochs must be positive")
        if args.learning_rate is not None and args.learning_rate <= 0:
            raise ValueError("--learning-rate must be positive")
        if args.anchor_weight is not None and args.anchor_weight < 0:
            raise ValueError("--anchor-weight must be nonnegative")
        if args.m0_output_distill_weight is not None and args.m0_output_distill_weight < 0:
            raise ValueError("--m0-output-distill-weight must be nonnegative")
        training_payload = deepcopy(project.training_config)
        if args.training_scope is not None:
            model = training_payload["model"]["uniad"]
            model["training_scope"] = args.training_scope
            model["trainable_prefix"] = "planning_head.reg_branch" if args.training_scope == "regression" else "planning_head"
            model["dropout_mode"] = "eval"
        if args.epochs is not None:
            training_payload["imitation"]["min_epochs"] = args.epochs
            training_payload["imitation"]["max_epochs"] = args.epochs
        if args.learning_rate is not None:
            training_payload["imitation"]["learning_rate"] = args.learning_rate
        if args.anchor_weight is not None:
            training_payload["optimizer"]["m0_anchor_weight"] = args.anchor_weight
        if args.m0_output_distill_weight is not None:
            training_payload["optimizer"]["m0_output_distill_weight"] = args.m0_output_distill_weight
        if args.route_weight is not None:
            existing = training_payload["imitation"].get("route_weights", {})
            training_payload["imitation"]["route_weights"] = dict(existing, **route_overrides)
        training = TrainingConfig.from_mapping(
            training_payload, project.training.source_path, allow_epoch_override=True)
        project = replace(project, training=training, training_config=training_payload)
    if args.dataset_id:
        validate_id(args.dataset_id)
    if args.run_id:
        validate_id(args.run_id)
        if len(args.run_id) > 80:
            raise ValueError("run ID is too long")
    if args.mode in ("train", "full") and not args.run_id:
        raise ValueError("training requires a new --run-id")
    if args.selection_manifest and args.mode == "pool-add":
        raise ValueError("episode selection is only valid for dataset preparation/training")
    if args.training_seed_id is not None and args.mode == "pool-add":
        raise ValueError("training seed identity is only valid for dataset preparation/training")
    if args.mode == "pool-add":
        if not args.episode or args.dataset_id or args.run_id:
            raise ValueError("pool admission needs one --episode and no dataset/run ID")
    elif not args.dataset_id or args.episode:
        raise ValueError("training preparation uses a dataset ID and round pools, not explicit episodes")
    if args.round_index is None or args.round_index <= 0:
        raise ValueError("every post-training command requires a positive --round-index")
    if args.round_index and args.round_index > 1 and not args.checkpoint:
        raise ValueError("later rounds require an explicit source-model --checkpoint")
    from src.onsite_common.posttraining.v1.pool import pool_dir
    output = pool_dir(ROOT, args.round_index) / "datasets" / args.dataset_id if args.dataset_id else None
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else project.official_checkpoint("uniad")
    device = args.device or project.training.runtime["device"]
    native = project.training.models["uniad"]
    scope = native.get("training_scope", "regression")
    cache_output = pool_dir(ROOT, args.round_index) / "caches" / args.cache_id if args.cache_id else None
    from src.onsite_common.posttraining.v1.pool import pool_path
    seed = None if args.mode == "pool-add" else _training_seed_manifest(
        project.project_seed, args.dataset_id, args.training_seed_id, override)
    if args.dry_run and args.mode != "pool-add":
        if args.mode == "train" and project.training.imitation["route_weights"]:
            from src.onsite_common.posttraining.v1.artifacts import load_json
            from src.onsite_common.configuration.training import validate_route_weights
            frozen = load_json(output / "manifest.json")
            validate_route_weights(project.training.imitation["route_weights"],
                                   [source["route_id"] for source in frozen["sources"]])
        print(json.dumps({
            "status": "DRY_RUN", "mode": args.mode, "checkpoint": str(checkpoint),
            "output": str(output) if output else None, "run_id": args.run_id, "device": device,
            "episode": str(args.episode) if args.episode else None,
            "selection_manifest": str(args.selection_manifest) if args.selection_manifest else None,
            "round_pool": str(pool_path(ROOT, args.round_index)) if args.round_index else None,
            "training_round_index": args.round_index, "seed_manifest": seed,
            "training_scope": scope, "dropout_mode": "eval", "cache_output": str(cache_output) if cache_output else None,
            "reuse_frozen_upstream": bool(args.reuse_frozen_upstream),
            "cache_manifest": str(args.cache_manifest) if args.cache_manifest else None,
            "cache_coverage": args.cache_coverage,
            "config_sources": list(project.config_records()),
            "config_bundle_sha256": project.bundle_sha256(), "training": project.training_config,
        }, indent=2))
        return 0
    if args.mode == "pool-add":
        from src.onsite_uniad.training.posttraining_adapter import UniADPostTrainingAdapter
        from src.onsite_common.posttraining.v1.pool import append_episode
        from src.onsite_uniad.training.takeover_video import render_pool_episode
        adapter = UniADPostTrainingAdapter(ROOT, checkpoint, ROOT / native["native_config"])
        print(json.dumps(append_episode(ROOT, adapter, project.training, args.round_index, args.episode,
                                        video_renderer=render_pool_episode,
                                        dry_run=args.dry_run),
                         indent=2, sort_keys=True))
        return 0
    from src.onsite_common.experiments.seeds import require_interpreter_hash_seed
    require_interpreter_hash_seed(
        seed, [sys.executable, "-m", "src.onsite_uniad.training.posttraining_v1"] + sys.argv[1:])
    import torch
    torch.set_num_threads(project.training.runtime["cpu_threads"])
    from src.onsite_uniad.training.posttraining_adapter import UniADPostTrainingAdapter
    adapter = UniADPostTrainingAdapter(ROOT, checkpoint, ROOT / native["native_config"],
                                       scope, args.cache_manifest, args.cache_coverage)
    if args.mode == "derive-cache":
        from src.onsite_uniad.training.planning_cache import derive_cache
        result = derive_cache(adapter, output / "manifest.json", project.training, cache_output, device)
        print(json.dumps({"cache_manifest": str(cache_output / "manifest.json"),
                          "sample_count": result["sample_count"], "coverage": result["coverage"],
                          "parity_maxima": result["parity_maxima"]}, indent=2))
        return 0
    if args.mode in ("prepare", "full"):
        from src.onsite_common.posttraining.v1.data_preparation.manifest import prepare_dataset
        from src.onsite_common.posttraining.v1.pool import (
            load_episode_selection, round_episodes)
        selection = None
        if args.selection_manifest:
            from src.onsite_common.posttraining.v1.pool import read_pool
            from src.onsite_common.posttraining.v1.artifacts import sha256_file
            episodes, current, selection = load_episode_selection(
                ROOT, args.round_index, adapter.checkpoint_sha256, args.selection_manifest)
            snapshots = []
            for index in range(1, args.round_index + 1):
                pool = read_pool(ROOT, index)
                if index == args.round_index and pool["source_checkpoint_sha256"] != adapter.checkpoint_sha256:
                    raise ValueError("current pool anchor does not match the input checkpoint")
                path = pool_path(ROOT, index)
                snapshots.append({"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)})
        else:
            episodes, current, snapshots = round_episodes(ROOT, args.round_index, adapter.checkpoint_sha256)
        adapter.bind_feature_sources(snapshots)
        manifest = prepare_dataset(
            adapter, episodes, current, output, project.training,
            args.round_index, snapshots, selection)
        print(json.dumps({"prepared_dataset": str(output), "sample_count": manifest["sample_count"],
                          "new_episode_sample_count": manifest["new_episode_sample_count"],
                          "training_round_index": manifest["training_round_index"]}), flush=True)
    if args.mode in ("train", "full"):
        from src.onsite_common.posttraining.v1.pipeline import train
        result = train(project, adapter, output / "manifest.json", args.run_id, seed, device,
                       allow_frozen_upstream=args.reuse_frozen_upstream)
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
