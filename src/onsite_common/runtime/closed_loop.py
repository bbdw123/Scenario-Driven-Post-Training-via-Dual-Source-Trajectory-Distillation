"""One typed closed-loop command for stage, source, controller and capture choices.

All new evidence belongs to a single hierarchical experiment directory. CARLA
startup remains in the existing project worker/runtime shell scripts; this
module validates identity, assets, seeds and output ownership before launch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from src.onsite_common.collection.base import CollectionRequest
from src.onsite_common.data_contract.raw.episode import validate_episode_manifest
from src.onsite_common.data_contract.raw.map_assets import require_official_map_name, official_route_map
from src.onsite_common.configuration.profiles import get_stage_profile
from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.experiments.identity import RunIdentity, RunPaths, validate_id
from src.onsite_common.routes.route_pools import POOL_PATHS, load as load_pool
from src.onsite_common.posttraining.engine.checkpoints import sha256_file, verify_candidate

ROOT = Path(__file__).resolve().parents[3]


def _require_clean_git_snapshot(root: Path, *, expected_commit: Optional[str] = None) -> str:
    """Pin the same committed source before and after a real CARLA run."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(root), text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=str(root), text=True)
    if status.strip():
        raise RuntimeError("real closed-loop requires a clean committed Git snapshot")
    if expected_commit is not None and commit != expected_commit:
        raise RuntimeError("closed-loop Git HEAD changed during the run")
    return commit


def _route(xml: Path, route_id: str) -> Mapping[str, Any]:
    matches = [node for node in ET.parse(xml).getroot().findall(".//route")
               if node.get("id") == route_id]
    if len(matches) != 1:
        raise ValueError("route ID must occur exactly once in {}: {} matches={}".format(
            xml, route_id, len(matches)))
    route = matches[0]
    town = route.get("town")
    if not town:
        raise ValueError("route has no town: {}".format(route_id))
    scenarios = [item.get("type") for item in route.findall("./scenarios/scenario")]
    if not scenarios or any(not name for name in scenarios):
        raise ValueError("route has no valid scenario family: {}".format(route_id))
    return {"route_id": route_id, "town": town, "scenario_families": scenarios,
            "xml": str(xml), "xml_sha256": sha256_file(xml)}


def _semantic_scene(route: Mapping[str, Any], source: str, model: str) -> str:
    """Stable physical scene from the verified XML route and source/model."""
    route_id = str(route["route_id"])
    validate_id(route_id)
    if source not in ("b2d", "a", "b") or model not in ("uniad", "vad", "teacher"):
        raise ValueError("semantic scene requires a registered source and model")
    families = route.get("scenario_families")
    if not isinstance(families, list) or not families:
        raise ValueError("route has no scenario family for scene identity: {}".format(route_id))
    parts = []
    for family in families:
        if not isinstance(family, str) or not family.strip():
            raise ValueError("invalid scenario family for scene identity: {}".format(route_id))
        component = re.sub(r"[^A-Za-z0-9]+", "_", family).strip("_")
        if not component:
            raise ValueError("scenario family cannot form a scene component: {}".format(route_id))
        parts.append(component)
    scene = "{}_{}_{}_{}".format(source, model, route_id, "_".join(parts))
    if len(scene) > 96:
        raise ValueError("semantic scene component exceeds RunIdentity limit: {}".format(route_id))
    return validate_id(scene)


def _map_asset(root: Path, town: str, source: str = "b2d",
               route_id: Optional[str] = None) -> str:
    """Resolve the exact route map before allocating a run or starting CARLA."""
    from src.onsite_common.evaluation.official_inputs import _installed_xodr

    if source == "b":
        if route_id is None:
            raise ValueError("B route ID is required for official map selection")
        from src.onsite_common.runtime.route_input import official_b_spec
        official_b_spec(root)
        entry = official_route_map(root, route_id)
        if entry["town"] != town:
            raise ValueError("official B route Town differs from competition map manifest")
        asset = entry["asset"]
    else:
        asset = "/Game/ZhiLing/tongji_T/{}".format(town)
    require_official_map_name(asset)
    content = root / "third_party/runtime/carla/source/CARLA_0.9.15/Unreal/CarlaUE4/Content"
    map_path = (content / asset[len("/Game/"):]).with_suffix(".umap")
    if not map_path.is_file() or map_path.is_symlink():
        raise FileNotFoundError("required official competition map missing: " + str(map_path))
    _installed_xodr(root, asset, town)
    return asset


def _require_series_map_binding(root: Path, batch_id: Optional[str], source: str,
                                stage: str, route_id: str, binding: Mapping[str, Any]) -> None:
    """Validate a series child's map against the existing frozen batch request."""
    if batch_id is None:
        return
    request_path = root / "state/closed_loop_series" / validate_id(batch_id) / "request.json"
    if request_path.parent.is_symlink() or request_path.is_symlink():
        raise ValueError("frozen series map request must not be a symlink")
    if not request_path.exists():
        return  # A standalone run may use an explicit batch without a series.
    request = json.loads(request_path.read_text(encoding="utf-8"))
    progress_path = request_path.parent / "progress.json"
    if progress_path.is_symlink() or not progress_path.is_file():
        raise ValueError("frozen series map request lacks its progress ledger")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    request_sha = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if not isinstance(progress, Mapping) or progress.get("request_sha256") != request_sha:
        raise ValueError("frozen series map request SHA-256 differs from progress ledger")
    maps = request.get("map_bindings_by_route") if isinstance(request, Mapping) else None
    if (not isinstance(request, Mapping) or request.get("source") != source
            or request.get("stage") != stage or not isinstance(maps, Mapping)
            or maps.get(str(route_id)) != binding):
        raise ValueError("child map binding differs from the frozen series request: " + str(route_id))


def _require_series_teacher_binding(root: Path, batch_id: Optional[str], source: str,
                                    stage: str, route_id: str,
                                    selection: Mapping[str, Any]) -> None:
    """Reject a child whose resolved Teacher differs from the frozen series.

    A series may register route-specific Teacher bundles.  The parent freezes
    the resolved selection; each child resolves the current manifest again and
    must match it byte-for-byte before reserving an experiment.  Legacy series
    without this field remain readable and retain their original provenance.
    """
    if batch_id is None:
        return
    request_path = root / "state/closed_loop_series" / validate_id(batch_id) / "request.json"
    if request_path.parent.is_symlink() or request_path.is_symlink():
        raise ValueError("frozen series Teacher request must not be a symlink")
    if not request_path.exists():
        return
    request = json.loads(request_path.read_text(encoding="utf-8"))
    progress_path = request_path.parent / "progress.json"
    if progress_path.is_symlink() or not progress_path.is_file():
        raise ValueError("frozen series Teacher request lacks its progress ledger")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    request_sha = hashlib.sha256(json.dumps(
        request, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if not isinstance(progress, Mapping) or progress.get("request_sha256") != request_sha:
        raise ValueError("frozen series Teacher request SHA-256 differs from progress ledger")
    selections = request.get("teacher_selections_by_route") if isinstance(request, Mapping) else None
    if selections is None:
        return
    if (not isinstance(request, Mapping) or request.get("source") != source
            or request.get("stage") != stage or not isinstance(selections, Mapping)
            or selections.get(str(route_id)) != dict(selection)):
        raise ValueError("child Teacher selection differs from the frozen series request: " + str(route_id))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("validation", "stage1"), default="validation")
    parser.add_argument("--source", choices=("b2d", "a", "b"), required=True)
    parser.add_argument("--route-id", required=True)
    parser.add_argument("--scene",
                        help="series-pinned semantic scene; must match verified source/model/route family")
    parser.add_argument("--drive-mode", choices=("uniad", "teacher", "shadow"),
                        default="shadow", help="UniAD control, registered Teacher control, or UniAD with read-only Teacher")
    parser.add_argument("--purpose", help="experiment purpose; defaults to closed_loop_<drive-mode>")
    parser.add_argument("--teacher-version", help="registered Teacher controller; route profile manifest selects one when absent")
    parser.add_argument("--takeover-mode", choices=("off", "teacher_2s"), default="off",
                        help="four-trigger Teacher takeover collection with a fixed two-second duration")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--timestamp", help="UTC YYYYMMDDTHHMMSSZ; for exact reproducible scheduling")
    parser.add_argument("--batch-id", help="one shared collection batch under data/ and experiments/")
    parser.add_argument("--route-pool", choices=tuple(POOL_PATHS),
                        help="named Stage-1/B2D220 route pool for per-run provenance")
    parser.add_argument("--route-pool-sha256", help="optional exact series-pinned pool manifest SHA-256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--candidate-record", type=Path)
    parser.add_argument("--collect-data", dest="collect_data", action="store_true")
    parser.add_argument("--no-collect-data", dest="collect_data", action="store_false")
    parser.set_defaults(collect_data=None)
    parser.add_argument("--collect-supervision", action="store_true",
                        help="capture official depth/annotation supervision for task-head training")
    parser.add_argument("--capture-profile", choices=("compact", "diagnostic", "planner_replay", "diagnostic_planner", "motion_planner_replay"),
                        default=None, help="UniAD native capture profile; collected runs default to compact; planner_replay is explicit")
    parser.add_argument("--episode-role", choices=("failure", "anchor", "evaluation"),
                        default="evaluation",
                        help="semantic role of a collected raw episode; failure must be explicit")
    parser.add_argument("--variant", choices=("amp_mixed", "optimized_tf32", "original_fp32"))
    parser.add_argument("--blocked-game-seconds", type=int,
                        help="amp_mixed/optimized_tf32-only AgentBlockedTest game-time bound; collection.yaml default")
    parser.add_argument("--require-training-ready", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--tm-port", type=int)
    parser.add_argument("--carla-gpu", type=int)
    parser.add_argument("--model-gpu", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--finalize-existing", action="store_true",
                        help="validate and finalize an already collected experiment without CARLA")
    return parser


def _resolve_checkpoint(root: Path, configured: ProjectConfig,
                        requested: Optional[Path], candidate_record: Optional[Path]) -> Path:
    source = requested or configured.official_checkpoint("uniad")
    checkpoint = source if source.is_absolute() else root / source
    checkpoint = checkpoint.resolve()
    try:
        checkpoint.relative_to(root)
    except ValueError as exc:
        raise ValueError("checkpoint must stay inside the project") from exc
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if checkpoint != configured.official_checkpoint("uniad"):
        if candidate_record is None:
            raise ValueError("non-official checkpoint requires --candidate-record")
        record = verify_candidate(root, candidate_record)
        if Path(record["checkpoint_path"]).resolve() != checkpoint:
            raise ValueError("candidate record does not identify the selected checkpoint")
    elif candidate_record is not None:
        raise ValueError("official baseline must not be supplied as a trained candidate")
    return checkpoint


def _write_json_once(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(payload), stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected JSON object: {}".format(path))
    return value


def _recover_blocked_existing(paths: RunPaths, *, route_id: str,
                              checkpoint_sha: str, profile: Any,
                              episode_role: str, collect_supervision: bool) -> int:
    """Finalize a verified stopped route's complete observation prefix offline."""
    root = paths.root
    _require_clean_git_snapshot(root)
    plan = _read_object(paths.experiment_dir / "plan.json")
    if plan.get("scenario_control_profile", "official_unmodified") != "official_unmodified":
        raise ValueError("retired scenario adaptation cannot be finalized")
    takeover_mode = plan.get("takeover_mode")
    if takeover_mode not in ("off", "teacher_2s"):
        raise ValueError("existing launch plan lacks a valid takeover mode")
    reason = paths.results_dir / "early_stop_reason.json"
    if not reason.is_file():
        raise FileNotFoundError("blocked-stop source missing: {}".format(reason))
    result_file = paths.results_dir / "result.json"
    result = _read_object(result_file)
    if (result.get("entry_status") != "Started" or
            result.get("_checkpoint", {}).get("records") != []):
        raise ValueError("early-stopped evaluator has a final route record")
    seed_file = paths.active_dir / "seed_manifest.json"
    seed = _read_object(seed_file)
    if seed.get("route_id") != route_id:
        raise ValueError("early-stop seed route mismatch")
    from src.onsite_common.experiments.seeds import verify_process_seed_application
    verify_process_seed_application(seed_file, paths.active_dir / "applied_seeds.json",
                                    execution="closed_loop")
    raw_root = paths.raw_root
    raw = paths.raw_episode_dir
    if raw.exists():
        manifest = validate_episode_manifest(raw)
        metadata = _read_object(raw / "episode.json")
        if (manifest.get("episode_id") != paths.identity.experiment_id or
                metadata.get("runtime", {}).get("execution_terminal", {}).get("status") != "EARLY_STOP_BLOCKED"):
            raise ValueError("existing raw is not this verified blocked-stop episode")
        collection = _read_object(paths.active_dir / "raw_episode.json")
        if collection.get("episode") != str(raw):
            raise ValueError("existing raw collection record differs")
    else:
        from src.onsite_uniad.collection.collector import UniADCollector
        request = CollectionRequest(
            root=root, output_dir=paths.active_dir, route_id=route_id,
            repeat=paths.identity.repeat, profile=profile,
            raw_root=raw_root, episode_id=paths.identity.experiment_id,
            metric_jsonl=paths.results_dir / "metric_info_v1.jsonl",
            recovery_dir=paths.experiment_dir / "recovery",
            results_dir=paths.results_dir, logs_dir=paths.logs_dir,
            controller="uniad", teacher_shadow_mode="observe",
            takeover_mode=takeover_mode,
            episode_role=episode_role, collect_data=True,
            collect_supervision=collect_supervision,
        )
        collection = UniADCollector().collect(request, seed)
        if collection.get("route_status") != "EARLY_STOP_BLOCKED" or collection.get("episode") != str(raw):
            raise ValueError("offline blocked-stop collector did not finalize intended raw")
    from src.onsite_common.evaluation.closed_loop_scorecards import write_censored_closed_loop_scorecards
    scorecards = write_censored_closed_loop_scorecards(
        paths.report_dir, paths.results_dir, paths.identity.experiment_id,
        "shadow", "uniad")
    launch_commit = plan.get("root_git_commit")
    if not isinstance(launch_commit, str) or len(launch_commit) not in (40, 64):
        raise ValueError("early-stop launch Git commit missing")
    record = paths.finalize(
        code_commit=launch_commit, seed_manifest_sha256=sha256_file(seed_file),
        source_checkpoint_sha256=checkpoint_sha, output_checkpoint_sha256=None,
        raw_episode_ids=(paths.identity.experiment_id,), dataset_manifest_sha256=None,
        result_paths=(result_file, reason), status="pass",
    )
    summary = {
        "schema_version": "closed_loop_summary_v1", "status": "PASS",
        "experiment_id": paths.identity.experiment_id,
        "route_status": "EARLY_STOP_BLOCKED",
        "whole_route_completed": False,
        "official_score_state": "unavailable_incomplete_route",
        "official_score": None, "official_dimensions": None,
        "official_input_manifest": None,
        "closed_loop_scorecards": scorecards,
        "drive_mode": "shadow", "control_authority": "uniad",
        "collection": collection,
        "raw_episode": str(raw), "record": str(record),
        "finalization": "offline_verified_blocked_stop_recovery",
    }
    _write_json_once(paths.report_dir / "summary.json", summary)
    (paths.report_dir / "execution_error.json").unlink(missing_ok=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _finalize_existing(paths: RunPaths, *, resolved_config_sha: str, route_id: str,
                       route_xml: Path, checkpoint_sha: str, profile: Any,
                       episode_role: str, collect_supervision: bool) -> int:
    """Recover a completed owned worker's raw and paired scores without CARLA."""
    root = paths.root
    recovery_commit = _require_clean_git_snapshot(root)
    claim = _read_object(paths.claim_file)
    if claim.get("identity") != asdict(paths.identity) or claim.get("evaluator_namespace") != "b2d_proxy":
        raise ValueError("existing experiment claim does not match requested identity")
    snapshot = paths.experiment_dir / "resolved_config.json"
    if not snapshot.is_file() or sha256_file(snapshot) != claim.get("config_sha256") or (
            claim["config_sha256"] != resolved_config_sha):
        raise ValueError("existing resolved config does not match current request")
    plan = _read_object(paths.experiment_dir / "plan.json")
    if plan.get("scenario_control_profile", "official_unmodified") != "official_unmodified":
        raise ValueError("retired scenario adaptation cannot be finalized")
    if plan.get("identity") != asdict(paths.identity) or plan.get("root_git_commit") is None:
        raise ValueError("existing launch plan/commit identity mismatch")
    asset = _read_object(paths.active_dir / "asset_metadata.json")
    if (asset.get("route_id") != route_id or
            Path(str(asset.get("route_source", ""))).resolve() != route_xml or
            asset.get("checkpoint_sha256") != checkpoint_sha):
        raise ValueError("existing route or checkpoint differs from requested experiment")
    seed_file = paths.active_dir / "seed_manifest.json"
    seed = _read_object(seed_file)
    if seed.get("route_id") != route_id:
        raise ValueError("existing seed manifest route mismatch")
    result_file = paths.results_dir / "result.json"
    result = _read_object(result_file)
    records = result.get("_checkpoint", {}).get("records", [])
    if records == [] and (paths.results_dir / "early_stop_reason.json").is_file():
        return _recover_blocked_existing(
            paths, route_id=route_id, checkpoint_sha=checkpoint_sha,
            profile=profile, episode_role=episode_role,
            collect_supervision=collect_supervision)
    if (len(records) != 1 or result.get("entry_status") != "Finished" or
            result.get("eligible") is not True or
            not (records[0].get("status") in ("Completed", "Perfect") or
                 str(records[0].get("status", "")).startswith("Failed"))):
        raise ValueError("existing evaluator did not register a scored route")
    if plan.get("drive_mode") != "shadow" or plan.get("collect_data") is not True:
        raise ValueError("post-run raw recovery requires UniAD-controlled shadow capture")
    takeover_mode = plan.get("takeover_mode")
    if takeover_mode not in ("off", "teacher_2s"):
        raise ValueError("existing launch plan lacks a valid takeover mode")
    from src.onsite_uniad.collection.collector import UniADCollector
    raw = paths.raw_episode_dir
    if raw.exists():
        manifest = validate_episode_manifest(raw)
        if manifest.get("status") != "complete" or manifest.get("episode_id") != paths.identity.experiment_id:
            raise ValueError("existing raw episode is not this immutable completed route")
        collection = _read_object(paths.active_dir / "raw_episode.json")
        if collection.get("episode") != str(raw):
            raise ValueError("existing collection record differs from raw episode")
    else:
        request = CollectionRequest(
            root=root, output_dir=paths.active_dir, route_id=route_id,
            repeat=paths.identity.repeat, profile=profile, raw_root=paths.raw_root,
            episode_id=paths.identity.experiment_id,
            metric_jsonl=paths.results_dir / "metric_info_v1.jsonl",
            completed_worker_recovery=True,
            results_dir=paths.results_dir, logs_dir=paths.logs_dir,
            controller="uniad", teacher_shadow_mode="observe",
            takeover_mode=takeover_mode,
            episode_role=episode_role, collect_data=True,
            collect_supervision=collect_supervision,
        )
        collection = UniADCollector().collect(request, seed)
        if collection.get("episode") != str(raw):
            raise ValueError("recovered raw episode identity/path mismatch")
    from src.onsite_common.evaluation.official_inputs import evaluate_official_inputs
    official_inputs = evaluate_official_inputs(
        root, paths.results_dir, route_id, str(plan["route"]["town"]),
        plan["map_asset"], raw, "uniad")
    from src.onsite_common.evaluation.closed_loop_scorecards import write_closed_loop_scorecards
    scorecards = write_closed_loop_scorecards(
        paths.report_dir, paths.results_dir, paths.identity.experiment_id,
        "shadow", "uniad", official_inputs)
    official_file = (paths.results_dir / "competition_v1" /
                     (Path(official_inputs["scenario_dir"]).name + ".json"))
    _require_clean_git_snapshot(root, expected_commit=recovery_commit)
    record = paths.finalize(
        code_commit=recovery_commit, seed_manifest_sha256=sha256_file(seed_file),
        source_checkpoint_sha256=checkpoint_sha, output_checkpoint_sha256=None,
        raw_episode_ids=(paths.identity.experiment_id,), dataset_manifest_sha256=None,
        result_paths=(result_file, official_file), status="pass")
    summary = {
        "schema_version": "closed_loop_summary_v1", "status": "PASS",
        "experiment_id": paths.identity.experiment_id,
        "result_namespace": "b2d_proxy", "route_status": "Completed",
        "whole_route_completed": True,
        "official_score_state": "evaluated",
        "official_score": official_inputs["official_result"]["total_score"],
        "official_dimensions": official_inputs["official_result"]["scores"],
        "official_input_manifest": str(paths.results_dir / "competition_v1_inputs.json"),
        "closed_loop_scorecards": scorecards,
        "drive_mode": "shadow", "control_authority": "uniad",
        "teacher_version": plan["teacher_version"],
        "teacher_control_backend_version": plan["teacher_control_backend_version"],
        "teacher_candidate_generator_version": plan["teacher_candidate_generator_version"],
        "collection": collection,
        "finalization": "offline_recovery_from_verified_completed_worker",
        "simulator_launch_commit": plan["root_git_commit"],
        "recovery_code_commit": recovery_commit,
        "record": str(record),
    }
    _write_json_once(paths.report_dir / "summary.json", summary)
    error = paths.report_dir / "execution_error.json"
    if error.is_file():
        error.unlink()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    root = args.root.resolve()
    controller = "teacher" if args.drive_mode == "teacher" else "uniad"
    shadow_mode = "observe" if args.drive_mode == "shadow" else "off"
    collect_data = (args.drive_mode == "shadow" if args.collect_data is None
                    else args.collect_data)
    collect_supervision = bool(args.collect_supervision)
    if collect_supervision and not collect_data:
        raise ValueError("--collect-supervision requires --collect-data")
    if collect_supervision and controller == "teacher":
        raise ValueError("--collect-supervision requires a UniAD collector")
    if controller == "teacher" and (args.checkpoint or args.candidate_record or args.variant):
        raise ValueError("Teacher control does not accept a UniAD checkpoint, candidate or runner variant")
    if args.takeover_mode != "off" and args.drive_mode != "shadow":
        raise ValueError("takeover mode requires --drive-mode shadow")
    if args.takeover_mode != "off" and not collect_data:
        raise ValueError("takeover mode requires --collect-data")
    capture_profile = args.capture_profile or "compact"
    if capture_profile != "compact" and (not collect_data or controller != "uniad"):
        raise ValueError("native capture profiles require UniAD collection with --collect-data")
    if controller == "teacher" and args.finalize_existing:
        raise ValueError("Teacher evaluation has no raw episode to finalize")
    config = ProjectConfig.load(root)
    route_xml = config.require_route_xml(args.source)
    route = _route(route_xml, args.route_id)
    if args.route_pool_sha256 is not None and args.route_pool is None:
        raise ValueError("--route-pool-sha256 requires --route-pool")
    pool_record = None
    if args.route_pool is not None:
        if (args.stage, args.source) != ("stage1", "b2d"):
            raise ValueError("named route pools apply only to Stage-1 B2D220")
        pool, pool_path = load_pool(root, args.route_pool)
        pool_digest = sha256_file(pool_path)
        if args.route_pool_sha256 is not None and args.route_pool_sha256 != pool_digest:
            raise ValueError("series-pinned route pool SHA-256 differs from current manifest")
        matched = [row for role in ("train_seed", "iterative_validation", "frozen_holdout")
                   for row in pool["roles"][role] if row["route_id"] == args.route_id]
        if len(matched) != 1 or matched[0]["town"] != route["town"] or (
                [matched[0]["scenario_family"]] != route["scenario_families"]):
            raise ValueError("route ID/Town/family differs from named Stage-1 pool")
        pool_record = {"name": args.route_pool, "manifest": str(pool_path.relative_to(root)),
                       "manifest_sha256": pool_digest, "model": pool["model"],
                       "status": pool["status"], "capture_allowed": pool["capture_allowed"],
                       "training_allowed": pool["training_allowed"],
                       "split_role": matched[0]["split_role"]}
        if collect_data and (pool["model"] != "uniad" or
                             pool["capture_allowed"] is not True or
                             matched[0]["split_role"] != "train_seed"):
            raise ValueError("named route pool does not authorize this UniAD capture")
    map_asset = _map_asset(root, str(route["town"]), args.source, args.route_id)
    from src.onsite_common.evaluation.official_inputs import _installed_xodr
    map_binding = {"asset": map_asset, "town": route["town"],
                   "xodr_sha256": sha256_file(_installed_xodr(root, map_asset, route["town"]))}
    _require_series_map_binding(root, args.batch_id, args.source, args.stage, args.route_id, map_binding)
    teacher_selection = None
    if args.drive_mode in ("teacher", "shadow"):
        from src.onsite_common.teacher.versions import resolve_teacher_for_route
        teacher_version, teacher_selection = resolve_teacher_for_route(
            str(args.route_id), requested=args.teacher_version, root=root)
        _require_series_teacher_binding(
            root, args.batch_id, args.source, args.stage, str(args.route_id),
            teacher_selection)
    else:
        teacher_version = args.teacher_version or config.default_teacher
    profile = replace(get_stage_profile(args.stage, project=config),
                      teacher_generator=teacher_version)
    from src.onsite_common.experiments.seeds import build_seed_manifest
    planned_seed = build_seed_manifest(config.project_seed, args.route_id, args.repeat)
    checkpoint = (_resolve_checkpoint(root, config, args.checkpoint, args.candidate_record)
                  if controller == "uniad" else None)
    variant = (args.variant or config.default_runner_variant) if controller == "uniad" else None
    blocked_rule = config.resolve_blocked_rule(variant, route["scenario_families"],
                                               args.blocked_game_seconds)
    blocked_game_seconds = blocked_rule["agent_blocked_game_seconds"]
    if args.drive_mode == "shadow" and variant == "original_fp32":
        raise ValueError("official FP32 UniAD agent has no Teacher shadow or raw sensor adapter")
    if args.drive_mode == "uniad" and variant == "original_fp32":
        # The manual's unmodified upstream UniAD agent has no project sensor
        # tap/metric stream. It can produce official CSV/score, but not raw data.
        if args.collect_data is True:
            raise ValueError("official FP32 UniAD agent cannot collect posttraining raw; use shadow or amp_mixed/optimized_tf32")
        collect_data = False
    teacher_spec = None
    if args.drive_mode in ("teacher", "shadow"):
        from src.onsite_common.teacher.versions import resolve_teacher
        teacher_spec = resolve_teacher(teacher_version, root=root)
    if args.drive_mode == "shadow" and collect_data and teacher_spec is None:
        raise RuntimeError("Stage-1 shadow capture requires a selected Teacher version")
    if controller == "teacher" and collect_data:
        assert teacher_spec is not None
        raise RuntimeError("standalone Teacher raw collection has no adapter")
    if args.require_training_ready:
        raise RuntimeError("the requested formal Teacher trajectory mode is unavailable")
    timestamp = args.timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    scene = "RouteScenario_{}".format(args.route_id)
    if args.scene is not None:
        scene = validate_id(args.scene)
        scene_model = ("teacher" if controller == "teacher" else
                       pool_record["model"] if pool_record is not None else controller)
        expected_scene = _semantic_scene(route, args.source, scene_model)
        if scene != expected_scene:
            raise ValueError("--scene differs from verified source/model/route family: {}".format(
                expected_scene))
    identity = RunIdentity.create(args.stage, args.source,
                                  scene,
                                  timestamp, controller,
                                  args.purpose or "closed_loop_{}".format(args.drive_mode), args.repeat,
                                  batch_id=args.batch_id)
    paths = RunPaths.for_identity(root, identity)
    config_records = list(config.config_records())
    config_bundle_sha = config.bundle_sha256()
    ports = config.runtime
    port = args.port if args.port is not None else ports["carla_port"]
    tm_port = args.tm_port if args.tm_port is not None else ports["traffic_manager_port"]
    carla_gpu = args.carla_gpu if args.carla_gpu is not None else ports["carla_gpu"]
    model_gpu = args.model_gpu if args.model_gpu is not None else ports["model_gpu"]
    timeout = args.timeout if args.timeout is not None else ports["timeout_seconds"]
    if min(port, tm_port, timeout) <= 0 or min(carla_gpu, model_gpu) < 0 or port == tm_port:
        raise ValueError("invalid closed-loop port, GPU or timeout tuple")
    checkpoint_sha = sha256_file(checkpoint) if checkpoint is not None else None
    resolved_config = {
        "schema_version": "closed_loop_resolved_config_v1",
        "identity": asdict(identity),
        "config_dir": str(config.config_dir),
        "config_sources": config_records,
        "config_bundle_sha256": config_bundle_sha,
        "project_seed": config.project_seed,
        "route": route, "route_pool": pool_record,
        "map_asset": map_asset, "map_binding": map_binding,
        "drive_mode": args.drive_mode,
        "control_authority": controller,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": checkpoint_sha,
        "teacher_agent_sha256": teacher_spec.agent_sha256 if teacher_spec else None,
        "runner_variant": variant,
        "leaderboard_ruleset_variant": ("collection_accelerated_blocked" if variant in ("amp_mixed", "optimized_tf32") else "official_unmodified"),
        "agent_blocked_game_seconds": blocked_game_seconds,
        "collection_accelerated_blocked_seconds": (blocked_game_seconds if variant in ("amp_mixed", "optimized_tf32") else None),
        "blocked_policy_rule": blocked_rule,
        "teacher_version": teacher_version,
        "teacher_selection": teacher_selection,
        "teacher_control_backend_version": (teacher_spec.control_backend_version if teacher_spec else None),
        "teacher_candidate_generator_version": (teacher_spec.candidate_generator_version if teacher_spec else None),
        "teacher_shadow": shadow_mode,
        "takeover_mode": args.takeover_mode,
        "episode_role": args.episode_role,
        "collect_data": collect_data,
        "collect_supervision": collect_supervision,
        "capture_profile": capture_profile,
        "require_training_ready": args.require_training_ready,
        "carla_port": port,
        "traffic_manager_port": tm_port,
        "carla_gpu": carla_gpu,
        "model_gpu": model_gpu,
        "timeout_seconds": timeout,
        "raw_schema": config.raw_schema,
        "runtime_evaluator_namespace": "b2d_proxy",
        "formal_evaluator_namespace": config.evaluator_namespace,
    }
    resolved_bytes = (json.dumps(resolved_config, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    resolved_sha = hashlib.sha256(resolved_bytes).hexdigest()
    if args.finalize_existing:
        if args.dry_run:
            raise ValueError("--finalize-existing cannot be combined with --dry-run")
        return _finalize_existing(
            paths, resolved_config_sha=resolved_sha, route_id=args.route_id,
            route_xml=route_xml, checkpoint_sha=checkpoint_sha,
            profile=profile, episode_role=args.episode_role,
            collect_supervision=collect_supervision)
    launch_commit = (None if args.dry_run else _require_clean_git_snapshot(root))
    claim = paths.reserve(resolved_sha, "b2d_proxy", dry_run=args.dry_run)
    plan = {"identity": asdict(identity), "paths": claim["paths"],
            "root_git_commit": launch_commit,
            "route": route, "route_pool": pool_record, "map_asset": map_asset, "map_binding": map_binding,
            "config_snapshot": str(paths.experiment_dir / "resolved_config.json"),
            "resolved_config_sha256": resolved_sha,
            "config_sources": config_records,
            "config_bundle_sha256": config_bundle_sha,
            "checkpoint": str(checkpoint) if checkpoint is not None else None,
            "checkpoint_sha256": checkpoint_sha,
            "drive_mode": args.drive_mode, "control_authority": controller,
            "teacher_version": teacher_version if teacher_spec is not None else None,
            "teacher_selection": teacher_selection,
            "teacher_control_backend_version": (teacher_spec.control_backend_version if teacher_spec else None),
            "teacher_candidate_generator_version": (teacher_spec.candidate_generator_version if teacher_spec else None),
            "episode_role": args.episode_role,
            "runner_variant": variant, "teacher_shadow": shadow_mode,
            "takeover_mode": args.takeover_mode,
            "leaderboard_ruleset_variant": resolved_config["leaderboard_ruleset_variant"],
            "agent_blocked_game_seconds": blocked_game_seconds,
            "collection_accelerated_blocked_seconds": resolved_config["collection_accelerated_blocked_seconds"],
            "blocked_policy_rule": blocked_rule,
            "collect_data": collect_data,
            "collect_supervision": collect_supervision,
            "capture_profile": capture_profile,
            "ports": {"carla": port, "traffic_manager": tm_port},
            "gpus": {"carla": carla_gpu, "model": model_gpu}, "timeout_seconds": timeout,
            "evaluator_namespace": "b2d_proxy",
            "official_score_state": "pending_official_simulator_export",
            "planned_seed_manifest": planned_seed}
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", **plan}, indent=2, sort_keys=True))
        return 0
    paths.logs_dir.mkdir(parents=True, exist_ok=False)
    paths.report_dir.mkdir(parents=True, exist_ok=False)
    with (paths.experiment_dir / "resolved_config.json").open("xb") as stream:
        stream.write(resolved_bytes)
    _write_json_once(paths.experiment_dir / "plan.json", plan)
    if controller == "teacher":
        from src.onsite_common.teacher.collector import TeacherCollector
        collector = TeacherCollector()
    else:
        from src.onsite_uniad.collection.collector import UniADCollector
        collector = UniADCollector()
    request = CollectionRequest(
        root=root, output_dir=paths.active_dir, route_id=args.route_id,
        repeat=args.repeat, profile=profile,
        raw_root=paths.raw_root,
        episode_id=identity.experiment_id if collect_data else None,
        port=port, tm_port=tm_port, map_override=map_asset,
        controller=controller, model_gpu=model_gpu, carla_gpu=carla_gpu, worker_timeout=timeout,
        project_seed=config.project_seed, results_dir=paths.results_dir,
        logs_dir=paths.logs_dir, route_xml=route_xml,
        runner_variant=variant or "not_applicable", checkpoint_path=checkpoint,
        agent_blocked_game_seconds=blocked_game_seconds,
        agent_blocked_min_speed_mps=blocked_rule["agent_blocked_min_speed_mps"],
        agent_blocked_rule_kind=blocked_rule["rule_kind"],
        teacher_shadow_mode=shadow_mode,
        takeover_mode=args.takeover_mode,
        episode_role=args.episode_role,
        collect_data=collect_data,
        collect_supervision=collect_supervision,
        capture_profile=capture_profile,
        required_capabilities=profile.required_capabilities if args.require_training_ready else (),
    )
    try:
        result = collector.execute(request).to_dict()
        binding = _read_object(paths.results_dir / "blocked_evaluator_binding.json")
        if (binding.get("agent_blocked_game_seconds") != blocked_game_seconds or
                binding.get("agent_blocked_min_speed_mps") != blocked_rule["agent_blocked_min_speed_mps"] or
                binding.get("ruleset_variant") != resolved_config["leaderboard_ruleset_variant"] or
                binding.get("collection_accelerated_blocked_seconds") != resolved_config["collection_accelerated_blocked_seconds"] or
                binding.get("blocked_policy_rule_kind") != blocked_rule["rule_kind"]):
            raise ValueError("evaluator binding differs from resolved collection config")
        applied = _read_object(paths.active_dir / "applied_seeds.json")
        overlay_application = applied.get("leaderboard_overlay_application")
        if variant in ("amp_mixed", "optimized_tf32"):
            generated = binding.get("generated_module")
            if (not isinstance(overlay_application, dict) or
                    overlay_application.get("status") != "registered_overlay_bound" or
                    overlay_application.get("route_scenario_origin") != generated):
                raise ValueError("evaluator overlay application differs from generated module")
        elif isinstance(overlay_application, dict) and overlay_application.get("status") != "official_package_no_overlay":
            raise ValueError("original/Teacher runner unexpectedly applied leaderboard overlay")
        censored = result.get("route_status") == "EARLY_STOP_BLOCKED"
        if censored:
            from src.onsite_common.evaluation.closed_loop_scorecards import write_censored_closed_loop_scorecards
            if not result.get("episode"):
                raise ValueError("blocked-stop route has no finalized raw episode")
            official_inputs = None
            scorecards = write_censored_closed_loop_scorecards(
                paths.report_dir, paths.results_dir, identity.experiment_id,
                args.drive_mode, controller)
        else:
            from src.onsite_common.evaluation.official_inputs import evaluate_official_inputs
            official_inputs = evaluate_official_inputs(
                root, paths.results_dir, args.route_id, str(route["town"]), map_asset,
                Path(result["episode"]) if result.get("episode") else None, controller)
            from src.onsite_common.evaluation.closed_loop_scorecards import write_closed_loop_scorecards
            scorecards = write_closed_loop_scorecards(
                paths.report_dir, paths.results_dir, identity.experiment_id,
                args.drive_mode, controller, official_inputs)
        _require_clean_git_snapshot(root, expected_commit=launch_commit)
    except Exception as exc:
        _write_json_once(paths.report_dir / "execution_error.json", {
            "status": "FAIL", "error_type": type(exc).__name__, "error": str(exc),
            "experiment_id": identity.experiment_id,
        })
        raise
    summary = {"schema_version": "closed_loop_summary_v1", "status": "PASS",
               "experiment_id": identity.experiment_id,
               "result_namespace": "b2d_proxy",
               "route_status": result.get("route_status"),
               "whole_route_completed": result.get("route_status") in ("Completed", "Perfect"),
               "official_score_state": ("unavailable_incomplete_route" if censored else
                                        "evaluated" if result.get("route_status") in ("Completed", "Perfect")
                                        else "evaluated_partial_route"),
               "official_score": (None if censored else official_inputs["official_result"]["total_score"]),
               "official_dimensions": (None if censored else official_inputs["official_result"]["scores"]),
               "official_input_manifest": (None if censored
                                           else str(paths.results_dir / "competition_v1_inputs.json")),
               "closed_loop_scorecards": scorecards,
               "drive_mode": args.drive_mode,
               "teacher_version": teacher_version if teacher_spec is not None else None,
               "teacher_selection": teacher_selection,
               "teacher_control_backend_version": (teacher_spec.control_backend_version if teacher_spec else None),
               "teacher_candidate_generator_version": (teacher_spec.candidate_generator_version if teacher_spec else None),
               "control_authority": controller,
               "leaderboard_ruleset_variant": resolved_config["leaderboard_ruleset_variant"],
               "agent_blocked_game_seconds": blocked_game_seconds,
               "collection_accelerated_blocked_seconds": resolved_config["collection_accelerated_blocked_seconds"],
               "blocked_policy_rule": blocked_rule,
               "blocked_evaluator_binding": str(paths.results_dir / "blocked_evaluator_binding.json"),
               "collection": result}
    _write_json_once(paths.report_dir / "summary.json", summary)
    result_file = paths.results_dir / "result.json"
    seed_file = paths.active_dir / "seed_manifest.json"
    raw_episode = result.get("episode")
    record_result_paths = (
        (result_file, paths.results_dir / "early_stop_reason.json")
        if censored else
        (result_file, paths.results_dir / "competition_v1" /
         (Path(official_inputs["scenario_dir"]).name + ".json"))
    )
    record = paths.finalize(
        code_commit=launch_commit,
        seed_manifest_sha256=sha256_file(seed_file),
        source_checkpoint_sha256=checkpoint_sha or teacher_spec.agent_sha256,
        output_checkpoint_sha256=None,
        raw_episode_ids=(Path(raw_episode).name,) if raw_episode else (),
        dataset_manifest_sha256=None,
        result_paths=record_result_paths, status="pass")
    print(json.dumps({"status": "PASS", "record": str(record), **summary},
                     ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
