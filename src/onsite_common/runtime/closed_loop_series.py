"""Serial, resumable closed-loop route collection through the one public worker.

Each attempt is an independent experiment and a fresh task-owned CARLA instance.
Only an explicitly verified UE4 exit can consume the one infrastructure retry.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import signal
import shutil
import socket
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.onsite_common.experiments.identity import RunIdentity, RunPaths, validate_id
from src.onsite_common.routes.route_pools import POOL_PATHS, load as load_pool
from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.runtime.closed_loop import (
    ROOT, _map_asset, _route, _require_clean_git_snapshot, _semantic_scene,
)
from src.onsite_common.posttraining.engine.checkpoints import sha256_file
from src.onsite_common.runtime.series.contracts import WorkerTuple, resolve_worker_tuples
from src.onsite_common.teacher.versions import resolve_teacher_for_route

RETRY_REASONS = frozenset(("owned_carla_process_exited", "carla_exited_before_rpc", "carla_exited_after_scoring"))
SCHEMA = "closed_loop_series_v2"
PARALLEL_SCHEMA = "closed_loop_series_v3"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--stage", choices=("validation", "stage1"), default="stage1")
    p.add_argument("--source", choices=("b2d", "a", "b"), required=True)
    p.add_argument("--route-pool", choices=tuple(POOL_PATHS),
                   default="uniad_27_train",
                   help="named Stage-1/B2D220 route manifest; default is the final-submission UniAD train prior")
    p.add_argument("--route-id", action="append", dest="routes",
                   help="explicit route subset; absent for Stage-1 B2D uses the selected pool train_seed")
    p.add_argument("--max-routes", type=int,
                   help="deterministic first N of the frozen Stage-1 training pool for pilot")
    p.add_argument("--skip-route-id", action="append", dest="skip_route_ids",
                   help="omit a route already finalized in an earlier batch; IDs are recorded in the new frozen request")
    p.add_argument("--completed-series-id",
                   help="required evidence source when --skip-route-id excludes a previously scored/raw route")
    p.add_argument("--pause-after", type=int,
                   help="gracefully pause after N completed routes; resume the same frozen full pool later")
    p.add_argument("--drive-mode", choices=("uniad", "teacher", "shadow"), default="shadow")
    p.add_argument("--takeover-mode", choices=("off", "teacher_2s"), default="off",
                   help="fixed two-second Teacher takeover for shadow capture; frozen in series request")
    p.add_argument("--workers", type=int, help="parallel worker count; defaults by drive mode")
    p.add_argument("--series-id")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-deferred", action="store_true",
                   help="on resume, process deferred verified-UE4 routes in a new bounded attempt window")
    p.add_argument("--deferred-route-id", action="append", dest="deferred_route_ids",
                   help="with --retry-deferred, select one queued route; repeat to select several")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--episode-role", choices=("failure", "anchor", "evaluation"), default="evaluation")
    p.add_argument("--variant", choices=("amp_mixed", "optimized_tf32", "original_fp32"))
    p.add_argument("--blocked-game-seconds", type=int,
                   help="amp_mixed/optimized_tf32-only AgentBlockedTest game-time bound; collection.yaml default")
    p.add_argument("--teacher-version")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--candidate-record", type=Path)
    p.add_argument("--collect-data", dest="collect_data", action="store_true")
    p.add_argument("--no-collect-data", dest="collect_data", action="store_false")
    p.set_defaults(collect_data=None)
    p.add_argument("--collect-supervision", action="store_true",
                   help="capture official depth/annotation supervision for task-head training")
    p.add_argument("--capture-profile", choices=("compact", "diagnostic", "planner_replay", "diagnostic_planner", "motion_planner_replay"),
                   default=None, help="UniAD native capture profile; collected runs default to compact; planner_replay is explicit")
    p.add_argument("--require-training-ready", action="store_true")
    p.add_argument("--port", type=int)
    p.add_argument("--tm-port", type=int)
    p.add_argument("--carla-gpu", type=int)
    p.add_argument("--model-gpu", type=int)
    p.add_argument("--timeout", type=int)
    p.add_argument("--infra-retries", type=int, default=1,
                   help="maximum fresh-CARLA retry per route after verified UE4 exit (0 or 1)")
    p.add_argument("--dry-run", action="store_true")
    return p


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=str(path.parent), prefix=path.name + ".",
                                     suffix=".tmp", delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(value, out, sort_keys=True, indent=2, ensure_ascii=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(str(tmp), str(path))


@contextmanager
def _series_state_lock(state: Path, shared: bool = False):
    """Serialize paired progress/missing-scenes ledger reads and writes.

    Both files are replaced atomically, but they are separate files.  The
    lock makes the pair atomic from the dashboard's point of view without
    weakening the strict ledger equality check.
    """
    # A dashboard may start watching immediately after the launcher creates
    # its tmux child, before the child persists request/progress.  Do not
    # create the state directory from a read path: that would race the
    # parallel runner's exclusive state.mkdir(..., exist_ok=False) and make
    # a valid batch fail before CARLA starts.
    if not state.is_dir():
        raise FileNotFoundError(str(state))
    lock_path = state / "state.lock"
    with lock_path.open("a+") as handle:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(handle.fileno(), mode)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _assert_quiescent(root: Path, runtime: Optional[Path], port: int,
                      tm_port: int, gpu: int, *, seconds: int = 120) -> None:
    deadline = time.monotonic() + seconds
    if runtime is not None and (runtime / "carla").is_dir():
        command = [str(root / "scripts/carla_runtime.sh"), str(root), "status",
                   str(port), str(gpu), str(runtime / "carla")]
        while True:
            status = subprocess.run(command, cwd=str(root), text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            # The status script verifies task-owned PIDs and runtime identity
            # before reporting RUNNING or rpc_unreachable. During graceful
            # shutdown RPC can disappear while the owned UE4 process still
            # exits; wait for the exact STOPPED state, with a finite deadline.
            # STOPPED_EXTERNAL_* means our owned CARLA is gone but the port or
            # display is still held (e.g. OS TIME_WAIT or foreign process);
            # that is not an owned-process cleanup failure, so we leave the
            # status loop and let the port-wait loop below handle it.
            stdout = status.stdout
            # STALE_LOCK means the display lock file exists but the owning
            # process is gone. We can safely remove it and continue.
            if status.returncode == 2 and "HEADLESS_CARLA_STATUS=STALE_LOCK" in stdout:
                import re
                match = re.search(r"lock=([^\s]+)", stdout)
                if match:
                    lock_dir = Path(match.group(1))
                    if lock_dir.is_dir() and lock_dir.name.startswith(".carla-display-"):
                        import shutil
                        shutil.rmtree(lock_dir)
                        print("SERIES_INFO: auto-cleaned stale display lock: {}".format(lock_dir), flush=True)
                        continue
            if status.returncode == 1 and (
                    "HEADLESS_CARLA_STATUS=STOPPED " in stdout or
                    "HEADLESS_CARLA_STATUS=STOPPED_EXTERNAL_PORT" in stdout or
                    "HEADLESS_CARLA_STATUS=STOPPED_EXTERNAL_DISPLAY" in stdout or
                    "HEADLESS_CARLA_STATUS=STALE_LOCK" in stdout):
                break
            # A route can finish scoring after UE4 has already exited while
            # its task-owned Xvfb remains alive.  This is a recoverable
            # shutdown race: ask the same ownership-checked runtime script to
            # stop that exact tuple, then re-observe it.  Unknown processes,
            # foreign ports, and any other PARTIAL shape remain hard failures.
            status_fields = {}
            for token in stdout.split():
                key, separator, value = token.partition("=")
                if separator:
                    status_fields[key] = value
            if (status.returncode == 2 and
                    stdout.startswith("HEADLESS_CARLA_STATUS=PARTIAL ") and
                    status_fields.get("carla_live") == "0" and
                    status_fields.get("xvfb_live") == "1"):
                reconcile = subprocess.run(
                    [str(root / "scripts/carla_runtime.sh"), str(root), "stop",
                     str(port), str(gpu), str(runtime / "carla")],
                    cwd=str(root), text=True, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT)
                if reconcile.returncode != 0:
                    raise RuntimeError(
                        "owned partial CARLA tuple cleanup failed: {}".format(
                            reconcile.stdout.strip()))
                print("SERIES_INFO: reconciled owned CARLA/Xvfb shutdown race "
                      "for port={} display tuple".format(port), flush=True)
                continue
            owned_running = status.returncode == 0 and stdout.startswith(
                "HEADLESS_CARLA_STATUS=RUNNING ")
            owned_rpc_shutdown = (status.returncode == 2 and stdout.startswith(
                "HEADLESS_CARLA_STATUS=DEGRADED reason=rpc_unreachable pid=") and
                " port={} ".format(port) in stdout)
            if not (owned_running or owned_rpc_shutdown) or time.monotonic() >= deadline:
                raise RuntimeError("previous CARLA tuple is not conclusively stopped: {}".format(
                    stdout.strip()))
            time.sleep(1)
    while time.monotonic() < deadline:
        if _port_free(port) and _port_free(tm_port):
            return
        time.sleep(1)
    raise RuntimeError("CARLA RPC/TM port remains occupied: {}, {}; owner must be inspected".format(
        port, tm_port))


def _request(args: argparse.Namespace, root: Path, config: ProjectConfig) -> dict[str, Any]:
    takeover_mode = getattr(args, "takeover_mode", "off")
    if args.drive_mode == "teacher" and (args.variant or args.checkpoint or args.candidate_record or args.blocked_game_seconds is not None):
        raise ValueError("Teacher control does not accept UniAD variant/checkpoint")
    if args.drive_mode == "teacher" and args.collect_data:
        raise ValueError("current Teacher has no validated raw episode collector")
    effective_variant = (args.variant or config.default_runner_variant) if args.drive_mode != "teacher" else "teacher"
    if effective_variant == "original_fp32" and args.drive_mode == "shadow":
        raise ValueError("official FP32 agent has no Teacher shadow or raw sensor adapter; use amp_mixed/optimized_tf32")
    if args.drive_mode == "uniad" and effective_variant == "original_fp32" and args.collect_data:
        raise ValueError("official FP32 agent cannot collect posttraining raw")
    pool = None
    pool_path = None
    pool_sha = None
    selected = None
    in_stage1_b2d = (args.stage, args.source) == ("stage1", "b2d")
    if in_stage1_b2d:
        pool, pool_path = load_pool(root, args.route_pool)
        pool_sha = sha256_file(pool_path)
    elif args.route_pool != "uniad_27_train":
        raise ValueError("--route-pool applies only to Stage-1 B2D220")
    if args.routes is None:
        if pool is None:
            raise ValueError("explicit --route-id required outside Stage-1 B2D training pools")
        selected = pool["roles"]["train_seed"]
        if args.max_routes is not None:
            if args.max_routes <= 0:
                raise ValueError("--max-routes must be positive")
            selected = selected[:args.max_routes]
        route_ids = [row["route_id"] for row in selected]
    else:
        if args.max_routes is not None:
            raise ValueError("--max-routes is only for a selected default Stage-1 training pool")
        route_ids = args.routes
    skipped = args.skip_route_ids or []
    if len(skipped) != len(set(skipped)) or not set(skipped).issubset(route_ids):
        raise ValueError("skipped route IDs must be unique and selected in this route set")
    if bool(skipped) != bool(args.completed_series_id):
        raise ValueError("--skip-route-id requires --completed-series-id, and vice versa")
    skipped_ids = set(skipped)
    route_ids = [route_id for route_id in route_ids if route_id not in skipped_ids]
    if not route_ids or len(set(route_ids)) != len(route_ids):
        raise ValueError("series routes must be nonempty and unique")
    if in_stage1_b2d:
        assert pool is not None
        pooled_ids = {item["route_id"] for group in pool["roles"].values() for item in group}
        unknown = sorted(set(route_ids) - pooled_ids)
        if unknown:
            raise ValueError("route IDs are outside the selected Stage-1 pool: {}".format(unknown))
    effective_capture = args.collect_data if args.collect_data is not None else args.drive_mode == "shadow"
    capture_profile = getattr(args, "capture_profile", None) or "compact"
    collect_supervision = bool(getattr(args, "collect_supervision", False))
    if collect_supervision and not effective_capture:
        raise ValueError("--collect-supervision requires --collect-data")
    if collect_supervision and args.drive_mode == "teacher":
        raise ValueError("--collect-supervision requires a UniAD collector")
    if capture_profile != "compact" and (not effective_capture or args.drive_mode not in ("shadow", "uniad")):
        raise ValueError("native capture profiles require UniAD collection with --collect-data")
    if in_stage1_b2d and effective_capture:
        assert pool is not None
        if pool["model"] != "uniad" or pool["capture_allowed"] is not True:
            raise ValueError("selected route pool is diagnostic/VAD-only and cannot produce UniAD Stage-1 capture")
        allowed = {item["route_id"] for item in pool["roles"]["train_seed"]}
        forbidden = sorted(set(route_ids) - allowed)
        if forbidden:
            raise ValueError("Stage-1 capture is train_seed-only; non-training route IDs: {}".format(
                forbidden))
    if args.repeat < 0 or args.infra_retries not in (0, 1):
        raise ValueError("repeat must be nonnegative and infrastructure retries must be 0 or 1")
    xml = config.require_route_xml(args.source)
    routes = [_route(xml, route_id) for route_id in route_ids]
    teacher_selections_by_route = {}
    if args.drive_mode in ("teacher", "shadow"):
        for route in routes:
            _version, selection = resolve_teacher_for_route(
                str(route["route_id"]), requested=args.teacher_version, root=root)
            teacher_selections_by_route[str(route["route_id"])] = selection
    if takeover_mode == "teacher_2s" and (
            args.drive_mode != "shadow" or not effective_capture or
            effective_variant not in ("amp_mixed", "optimized_tf32") or
            not teacher_selections_by_route or
            not all(selection["teacher_version"] in ("teacher_v4_multimodal", "teacher_v5_pdm_lite")
                    for selection in teacher_selections_by_route.values())):
        raise ValueError("assisted series requires captured amp_mixed/optimized_tf32 shadow with a registered Teacher")
    from src.onsite_common.evaluation.official_inputs import _installed_xodr
    map_bindings = {}
    for route in routes:
        asset = _map_asset(root, route["town"], args.source, route["route_id"])
        map_bindings[route["route_id"]] = {
            "asset": asset, "town": route["town"],
            "xodr_sha256": sha256_file(_installed_xodr(root, asset, route["town"]))}

    if in_stage1_b2d:
        assert pool is not None
        pool_rows = {item["route_id"]: item for group in pool["roles"].values() for item in group}
        for row in routes:
            source_row = pool_rows[row["route_id"]]
            if row["town"] != source_row["town"] or (
                    row["scenario_families"] != [source_row["scenario_family"]]):
                raise ValueError("official route XML differs from selected Stage-1 pool")
    runtime = config.runtime
    ports = {
        "carla": args.port if args.port is not None else runtime["carla_port"],
        "traffic_manager": args.tm_port if args.tm_port is not None else runtime["traffic_manager_port"],
        "carla_gpu": args.carla_gpu if args.carla_gpu is not None else runtime["carla_gpu"],
        "model_gpu": args.model_gpu if args.model_gpu is not None else runtime["model_gpu"],
        "timeout_seconds": args.timeout if args.timeout is not None else runtime["timeout_seconds"],
    }
    if (min(ports["carla"], ports["traffic_manager"], ports["timeout_seconds"]) <= 0 or
            min(ports["carla_gpu"], ports["model_gpu"]) < 0 or
            ports["carla"] == ports["traffic_manager"]):
        raise ValueError("invalid series runtime tuple")
    requested_workers = getattr(args, "workers", None)
    worker_tuples = resolve_worker_tuples(config, args.drive_mode, requested_workers)
    resource_override = any(value is not None for value in
                            (args.port, args.tm_port, args.carla_gpu, args.model_gpu))
    if resource_override:
        if len(worker_tuples) != 1:
            raise ValueError("resource tuple overrides require --workers 1")
        worker_tuples = (WorkerTuple(
            worker_tuples[0].worker_id, ports["carla"], ports["traffic_manager"],
            ports["carla_gpu"], ports["model_gpu"],
            100 + ports["carla"] % 9000),)
    runtime = dict(worker_tuples[0].runtime)
    runtime["timeout_seconds"] = ports["timeout_seconds"]
    variant = effective_variant
    route_rules = {row["route_id"]: config.resolve_blocked_rule(
        variant, row["scenario_families"], args.blocked_game_seconds) for row in routes}
    checkpoint = args.checkpoint or (config.official_checkpoint("uniad")
                                     if args.drive_mode != "teacher" else None)
    checkpoint_sha = sha256_file(checkpoint) if checkpoint is not None else None
    skipped_evidence = []
    if skipped:
        prior_state = root / "state/closed_loop_series" / validate_id(args.completed_series_id)
        if prior_state.is_symlink() or not prior_state.is_dir():
            raise FileNotFoundError("completed series evidence root missing or linked")
        prior_request_file, prior_progress_file = prior_state / "request.json", prior_state / "progress.json"
        if prior_request_file.is_symlink() or prior_progress_file.is_symlink():
            raise ValueError("completed series evidence files must be regular")
        prior = json.loads(prior_request_file.read_text(encoding="utf-8"))
        prior_progress = json.loads(prior_progress_file.read_text(encoding="utf-8"))
        prior_bytes = json.dumps(prior, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if prior_progress.get("request_sha256") != hashlib.sha256(prior_bytes).hexdigest():
            raise ValueError("completed series request SHA-256 differs from progress ledger")
        for key, current in (("stage", args.stage), ("source", args.source),
                             ("repeat", args.repeat), ("drive_mode", args.drive_mode),
                             ("variant", variant), ("episode_role", args.episode_role),
                             ("checkpoint_sha256", checkpoint_sha),
                             ("route_xml_sha256", sha256_file(xml)),
                             ("route_pool_manifest_sha256", pool_sha),
                             ("collect_data", effective_capture),
                             ("collect_supervision", collect_supervision),
                             ("capture_profile", capture_profile),
                             ("takeover_mode", takeover_mode)):
            if prior.get(key, "off" if key == "takeover_mode" else None) != current:
                raise ValueError("skipped series evidence differs on {}".format(key))
        prior_routes = {row["route_id"]: row for row in prior["routes"]}
        for route_id in skipped:
            record = prior_progress["routes"].get(route_id)
            if (route_id not in prior_routes or prior_routes[route_id] != _route(xml, route_id) or
                    record is None or record["status"] not in ("PASS", "SCORED_FAILED") or
                    not record["attempts"]):
                raise ValueError("skipped route lacks a matched scored terminal attempt: {}".format(route_id))
            attempt = record["attempts"][-1]
            _verify_terminal(root, attempt, effective_capture)
            prior_run = root / attempt["experiment_relpath"]
            prior_seed = json.loads((prior_run / "runtime/seed_manifest.json").read_text(encoding="utf-8"))
            prior_config = json.loads((prior_run / "resolved_config.json").read_text(encoding="utf-8"))
            expected_teacher = teacher_selections_by_route.get(route_id)
            prior_teacher = prior_config.get("teacher_selection")
            teacher_matches = (prior_teacher == expected_teacher if expected_teacher is not None
                               else prior_config.get("teacher_version") == args.teacher_version)
            if (prior_seed.get("project_seed") != config.project_seed or not teacher_matches):
                raise ValueError("skipped terminal seed/Teacher differs from current collection")
            skipped_evidence.append({"route_id": route_id,
                                     "prior_series_id": prior_state.name,
                                     "experiment_id": attempt["experiment_id"]})
    return {
        "schema_version": PARALLEL_SCHEMA if len(worker_tuples) > 1 else SCHEMA, "root": str(root), "stage": args.stage,
        "source": args.source, "routes": routes,
        "map_bindings_by_route": map_bindings,
        "teacher_selections_by_route": teacher_selections_by_route,
        "skipped_route_ids": skipped,
        "skipped_terminal_evidence": skipped_evidence,
        "drive_mode": args.drive_mode,
        "takeover_mode": takeover_mode,
        "repeat": args.repeat, "episode_role": args.episode_role,
        "variant": variant, "teacher_version": args.teacher_version,
        "leaderboard_ruleset_variant": ("collection_accelerated_blocked" if variant in ("amp_mixed", "optimized_tf32", "teacher") else "official_unmodified"),
        "blocked_policy_rules_by_route": route_rules,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": checkpoint_sha,
        "candidate_record": str(args.candidate_record) if args.candidate_record else None,
        "collect_data": effective_capture,
        "collect_supervision": collect_supervision,
        "capture_profile": capture_profile,
        "require_training_ready": args.require_training_ready,
        "infra_retries": args.infra_retries, "runtime": runtime,
        "workers": len(worker_tuples),
        "worker_tuples": [dict(item.as_dict()) for item in worker_tuples],
        "startup_stagger_seconds": float(config.parallel["startup_stagger_seconds"]),
        "scheduler_version": "route_scheduler_v1" if len(worker_tuples) > 1 else None,
        "config_bundle_sha256": config.bundle_sha256(),
        "route_xml_sha256": sha256_file(xml),
        "route_set_sha256": pool_sha if selected is not None else None,
        "route_pool": args.route_pool if pool is not None else None,
        "route_pool_model": pool["model"] if pool is not None else None,
        "route_pool_status": pool["status"] if pool is not None else None,
        "route_pool_capture_allowed": pool["capture_allowed"] if pool is not None else None,
        "route_pool_training_allowed": pool["training_allowed"] if pool is not None else None,
        "route_pool_manifest": str(pool_path.relative_to(root)) if pool_path is not None else None,
        "route_pool_manifest_sha256": pool_sha,
        "route_selection": "{}_train_seed".format(args.route_pool) if selected is not None else "explicit_route_ids",
    }


def _scene_component(route: dict[str, Any], request: dict[str, Any]) -> str:
    # A route-pool owner is provenance, never the agent controlling CARLA.
    model = "teacher" if request["drive_mode"] == "teacher" else "uniad"
    return _semantic_scene(route, request["source"], model)


def _command(root: Path, request: dict[str, Any], route_id: str,
             identity: RunIdentity, runtime_override: Optional[dict[str, Any]] = None) -> list[str]:
    rt = runtime_override or request["runtime"]
    command = [str(root / "scripts/onsite.sh"), "closed-loop",
               "--stage", request["stage"], "--source", request["source"],
               "--route-id", route_id, "--scene", identity.scene,
               "--drive-mode", request["drive_mode"],
               "--repeat", str(request["repeat"]), "--episode-role", request["episode_role"],
               "--purpose", identity.purpose, "--timestamp", identity.timestamp,
               "--batch-id", identity.batch_id,
               "--port", str(rt["carla"]), "--tm-port", str(rt["traffic_manager"]),
               "--carla-gpu", str(rt["carla_gpu"]), "--model-gpu", str(rt["model_gpu"]),
               "--timeout", str(rt["timeout_seconds"])]
    # Pass the resolved profile explicitly, including ``compact``.  The
    # lightweight compact payload is the collection default; opt into the
    # large BEV replay cache only with ``--capture-profile planner_replay``.
    command.extend(("--capture-profile", request.get("capture_profile", "compact")))
    if request.get("takeover_mode", "off") == "teacher_2s":
        command.extend(("--takeover-mode", "teacher_2s"))
    if request.get("route_pool") is not None:
        command.extend(("--route-pool", request["route_pool"],
                        "--route-pool-sha256", request["route_pool_manifest_sha256"]))
    # NOTE: "variant" is an internal scheduling concept (e.g. "teacher" is used to
    # select the accelerated blocked rule). It is NOT a downstream CLI argument
    # because closed_loop.py accepts amp_mixed, optimized_tf32, or original_fp32.
    # Teacher mode has no variant flag at all.
    skip_variant = request.get("drive_mode") == "teacher"
    for key, flag in (("variant", "--variant"), ("teacher_version", "--teacher-version"),
                      ("checkpoint", "--checkpoint"), ("candidate_record", "--candidate-record")):
        if request[key] is not None and not (skip_variant and key == "variant"):
            command.extend((flag, str(request[key])))
    if request["variant"] in ("amp_mixed", "optimized_tf32", "teacher"):
        route_rule = request["blocked_policy_rules_by_route"][route_id]
        if route_rule["rule_kind"].endswith("_cli_override"):
            command.extend(("--blocked-game-seconds", str(route_rule["agent_blocked_game_seconds"])))
    if request["collect_data"] is not None:
        command.append("--collect-data" if request["collect_data"] else "--no-collect-data")
    if request.get("collect_supervision", False):
        command.append("--collect-supervision")
    if request["require_training_ready"]:
        command.append("--require-training-ready")
    return command


def _run_child(root: Path, command: list[str], log: Path, process_registry: Optional[dict[int, Path]] = None) -> tuple[int, bool]:
    """Keep the child in its own session so parent Ctrl-C can request cleanup."""
    with log.open("x", encoding="utf-8") as out:
        child = subprocess.Popen(command, cwd=str(root), stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        if process_registry is not None:
            process_registry[child.pid] = log
        try:
            return child.wait(), False
        except KeyboardInterrupt:
            if child.poll() is None:
                try:
                    if os.getpgid(child.pid) != child.pid:
                        raise RuntimeError("owned child session identity changed during interruption")
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    if child.poll() is None and os.getpgid(child.pid) == child.pid:
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)
            return child.returncode if child.returncode is not None else 130, True
        finally:
            if process_registry is not None:
                process_registry.pop(child.pid, None)


def _infra_marker(runtime: Path, route_id: str, request: dict[str, Any]) -> Optional[dict[str, Any]]:
    marker = runtime / "infrastructure_failure_v1.json"
    pending = runtime / "infrastructure_failure_v1.pending.json"
    if marker.is_symlink() or pending.is_symlink():
        raise ValueError("infrastructure marker must be an ordinary task file: {}".format(runtime))
    if marker.is_file() and pending.exists():
        raise ValueError("both pending and finalized infrastructure markers exist: {}".format(runtime))
    if not marker.is_file() and pending.is_file():
        # The worker can exit while UE4 is still finishing its crash handler.
        # Callers invoke this only after _assert_quiescent has verified that
        # the owned tuple is released, so promotion is now auditable and safe.
        pending.replace(marker)
    if not marker.is_file():
        return None
    payload = json.loads(marker.read_text(encoding="utf-8"))
    rt = request["runtime"]
    if (payload.get("schema_version") != "closed_loop_infrastructure_failure_v1" or
            payload.get("retryable") is not True or payload.get("reason") not in RETRY_REASONS or
            str(payload.get("route_id")) != route_id or
            payload.get("carla_port") != rt["carla"] or
            payload.get("traffic_manager_port") != rt["traffic_manager"] or
            not payload.get("identity_evidence")):
        raise ValueError("invalid task-owned UE4 infrastructure marker: {}".format(marker))
    result_file = runtime.parent / "results/result.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        records = result.get("_checkpoint", {}).get("records", [])
        if result.get("entry_status") == "Finished" and len(records) == 1:
            # A completed evaluator record belongs to the finished drive. A
            # later agent/finalizer/scorer failure must preserve that evidence,
            # even if CARLA also emitted a cleanup exit marker.
            return None
    return payload



def _retire_crashed_attempt(root: Path, state: Path, paths: RunPaths,
                            route_id: str, index: int, scene: str) -> dict[str, Any]:
    """Keep minimal crash evidence, then remove only this unfinalized attempt.

    Called after the task-owned CARLA tuple and both ports are conclusively
    stopped. A finalized raw episode or run record blocks automatic retirement.
    The next rollout always receives a fresh experiment ID.
    """
    root, state = Path(root).resolve(), Path(state).resolve()
    if paths.root != root or paths.identity.scene != scene:
        raise ValueError("crash retirement identity differs from the route")
    owned = RunPaths.from_active_dir(root, paths.active_dir)
    if (owned.identity != paths.identity or owned.raw_episode_dir != paths.raw_episode_dir or
            paths.experiment_dir.is_symlink()):
        raise ValueError("crash experiment claim differs or is linked")
    try:
        state.relative_to(root / "state/closed_loop_series")
        paths.experiment_dir.relative_to(root / "experiments")
        paths.raw_episode_dir.relative_to(root / "data/raw/posttraining_v1")
    except ValueError as exc:
        raise ValueError("crash retirement path escapes its owned root") from exc
    if (paths.experiment_dir / "manifest.json").exists() or paths.checkpoint_dir.exists() or (
            paths.derived_dir.exists()):
        raise ValueError("crashed attempt has a finalized run, checkpoint or derived lineage")
    result_file = paths.results_dir / "result.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if result.get("entry_status") == "Finished" and result.get("_checkpoint", {}).get("records"):
            raise ValueError("finished driving evidence cannot be retired as a crash fragment")
    raw = paths.raw_episode_dir
    if raw.exists() or raw.is_symlink():
        if raw.is_symlink() or not raw.is_dir():
            raise ValueError("crashed raw episode is not an owned directory")
        manifest = raw / "manifest.json"
        if manifest.exists():
            if manifest.is_symlink():
                raise ValueError("crashed raw manifest is linked")
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            if payload.get("status") == "complete":
                raise ValueError("finalized raw episode cannot be retired as a crash fragment")
    staging_root = paths.raw_root / ".collecting"
    stages: list[Path] = []
    if staging_root.exists() or staging_root.is_symlink():
        if staging_root.is_symlink() or not staging_root.is_dir():
            raise ValueError("crashed raw staging root is linked or not a directory")
        for stage in sorted(staging_root.iterdir()):
            if not stage.name.startswith(paths.identity.experiment_id + "."):
                continue
            if stage.is_symlink() or not stage.is_dir():
                raise ValueError("crashed attempt staging fragment is linked or not a directory")
            manifest = stage / "manifest.json"
            if manifest.exists() or manifest.is_symlink():
                if manifest.is_symlink() or not manifest.is_file():
                    raise ValueError("crashed staging manifest is linked or invalid")
                if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
                    raise ValueError("finalized staging episode cannot be retired as a crash fragment")
            metadata = stage / "episode.json"
            if metadata.exists() or metadata.is_symlink():
                if metadata.is_symlink() or not metadata.is_file():
                    raise ValueError("crashed staging metadata is linked or invalid")
                value = json.loads(metadata.read_text(encoding="utf-8"))
                if value.get("identity", {}).get("episode_id") != paths.identity.experiment_id:
                    raise ValueError("crashed staging metadata differs from experiment identity")
            stages.append(stage)
    marker = paths.active_dir / "infrastructure_failure_v1.json"
    if marker.is_symlink() or not marker.is_file():
        raise FileNotFoundError("verified crash marker vanished before retirement")
    evidence_dir = state / "crash_evidence" / "{}_a{}".format(route_id, index)
    evidence_dir.mkdir(parents=True, exist_ok=False)
    marker_copy = evidence_dir / "infrastructure_failure_v1.json"
    marker_copy.write_bytes(marker.read_bytes())
    sources = {
        "worker": state / "{}_a{}.log".format(route_id, index),
        "evaluator": paths.logs_dir / "evaluator.log",
        "carla": paths.active_dir / "carla/logs/carla.log",
        "carla_stop": paths.logs_dir / "carla_stop.log",
    }
    logs = {}
    for name, source in sources.items():
        if not source.exists():
            logs[name] = {"status": "unavailable", "reason": "not_emitted_before_crash"}
            continue
        if source.is_symlink() or not source.is_file():
            raise ValueError("crash log is linked or not a file: {}".format(source))
        excerpt = evidence_dir / (name + ".tail.log")
        with source.open("rb") as stream:
            stream.seek(max(0, source.stat().st_size - 65536))
            excerpt.write_bytes(stream.read())
        logs[name] = {"status": "captured", "source_sha256": sha256_file(source),
                      "source_bytes": source.stat().st_size,
                      "excerpt_sha256": sha256_file(excerpt)}
    evidence = {
        "schema_version": "series_crash_retirement_v1",
        "route_id": route_id, "attempt_index": index,
        "experiment_id": paths.identity.experiment_id,
        "marker_sha256": sha256_file(marker_copy), "logs": logs,
        "retired_experiment": str(paths.experiment_dir.relative_to(root)),
        "retired_unfinalized_raw": str(raw.relative_to(root)) if raw.exists() else None,
        "retired_unfinalized_staging": [str(stage.relative_to(root)) for stage in stages],
    }
    _atomic_json(evidence_dir / "evidence.json", evidence)
    for stage in stages:
        shutil.rmtree(stage)
    if stages and staging_root.is_dir() and not any(staging_root.iterdir()):
        staging_root.rmdir()
    if raw.exists():
        shutil.rmtree(raw)
        parents = ((raw.parent, raw.parent.parent) if paths.raw_layout == "scene_v1"
                   else (raw.parent,))
        for parent in parents:
            if parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
    shutil.rmtree(paths.experiment_dir)
    scene_dir = paths.experiment_dir.parent
    if scene_dir.is_dir() and not any(scene_dir.iterdir()):
        scene_dir.rmdir()
    return {"evidence_relpath": str(evidence_dir.relative_to(root)),
            "evidence_sha256": sha256_file(evidence_dir / "evidence.json"),
            "experiment_retired": True, "raw_fragment_retired": evidence["retired_unfinalized_raw"] is not None,
            "staging_fragments_retired": len(stages)}


def _verify_terminal(root: Path, attempt: dict[str, Any], collect_data: bool) -> str:
    """Verify either a scored completed route or an auditable blocked capture."""
    run = root / attempt["experiment_relpath"]
    summary = json.loads((run / "report/summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "PASS" or summary.get("experiment_id") != attempt["experiment_id"]:
        raise ValueError("route summary does not match series attempt")
    result = json.loads((run / "results/result.json").read_text(encoding="utf-8"))
    records = result.get("_checkpoint", {}).get("records", [])
    route_status = summary.get("route_status")
    blocked = route_status == "EARLY_STOP_BLOCKED"
    if summary.get("scenario_control_profile", "official_unmodified") != "official_unmodified":
        raise ValueError("retired scenario adaptation cannot provide terminal evidence")
    if blocked:
        if (not collect_data or records or result.get("entry_status") != "Started" or
                summary.get("official_score") is not None or
                summary.get("official_score_state") != "unavailable_incomplete_route"):
            raise ValueError("censored route was incorrectly scored or lacked capture")
    elif (len(records) != 1 or result.get("entry_status") != "Finished" or
          result.get("eligible") is not True or
          records[0].get("status") != route_status or
          not (route_status in ("Completed", "Perfect") or
               isinstance(route_status, str) and route_status.startswith("Failed"))):
        raise ValueError("evaluator did not register a scored driving route")
    for name in ("b2d_proxy.json", "competition_v1.json"):
        card = run / "report/closed_loop_scores" / name
        if not card.is_file():
            raise FileNotFoundError("paired closed-loop scorecard missing: {}".format(card))
        value = json.loads(card.read_text(encoding="utf-8"))
        if blocked and (value.get("total_score") is not None or
                        value.get("score_status") != "unavailable_incomplete_route"):
            raise ValueError("censored scorecard contains a fabricated score")
        if not blocked:
            complete = route_status in ("Completed", "Perfect")
            expected_kind = "actual_closed_loop" if complete else "actual_closed_loop_partial"
            expected_status = "evaluated" if complete else "evaluated_partial_route"
            if (value.get("result_kind") != expected_kind or
                    value.get("score_status") != expected_status or
                    isinstance(value.get("total_score"), bool) or
                    not isinstance(value.get("total_score"), (int, float))):
                raise ValueError("route scorecard does not match official completed/failed outcome")
    if collect_data:
        episode_text = summary.get("collection", {}).get("episode")
        if not isinstance(episode_text, str):
            raise ValueError("captured series route lacks raw episode reference")
        raw = Path(episode_text).resolve()
        owned = RunPaths.from_active_dir(root, run / "runtime")
        if (raw.name != attempt["experiment_id"] or
                owned.identity.experiment_id != attempt["experiment_id"] or
                raw != owned.raw_episode_dir):
            raise ValueError("series raw episode identity/path mismatch")
        try:
            raw.relative_to((root / "data/raw/posttraining_v1").resolve())
        except ValueError as exc:
            raise ValueError("series raw episode escapes the frozen raw root") from exc
        from src.onsite_common.data_contract.raw.episode import validate_episode_manifest
        manifest = validate_episode_manifest(raw)
        if manifest.get("status") != "complete" or manifest.get("episode_id") != attempt["experiment_id"]:
            raise ValueError("series raw episode is not immutable and complete")
        metadata = json.loads((raw / "episode.json").read_text(encoding="utf-8"))
        runtime_metadata = metadata.get("runtime", {})
        terminal = runtime_metadata.get("execution_terminal", {})
        if blocked and terminal.get("status") != "EARLY_STOP_BLOCKED":
            raise ValueError("censored raw episode lacks blocked-stop provenance")
        if runtime_metadata.get("scenario_control_profile", "official_unmodified") != "official_unmodified":
            raise ValueError("retired scenario adaptation cannot provide raw evidence")
    if blocked:
        return "CAPTURED_BLOCKED"
    return "PASS" if route_status in ("Completed", "Perfect") else "SCORED_FAILED"

def _deferred_ids(request: dict[str, Any], progress: dict[str, Any]) -> list[str]:
    return [route["route_id"] for route in request["routes"]
            if progress["routes"][route["route_id"]]["status"] == "DEFERRED_UE4_CRASH"]


RECORDED_ROUTE_STATUSES = (
    "PASS", "SCORED_FAILED", "SCORED_WITH_CLEANUP_WARNING", "CAPTURED_BLOCKED")

TERMINAL_SERIES_STATUSES = (
    "FAILED", "USER_STOPPED", "PAUSED", "PASS", "PASS_WITH_CENSORED",
    "PASS_WITH_SCORED_FAILURES", "PASS_WITH_DEFERRED", "PASS_WITH_CLEANUP_WARNINGS")

MISSING_SCENES_SCHEMA = "closed_loop_series_missing_scenes_v2"
LEGACY_MISSING_SCENES_SCHEMA = "closed_loop_series_missing_scenes_v1"


def _missing_scene_entry(route, request, record, reason, data_status, marker):
    return {
        "route_id": route["route_id"],
        "scene": _scene_component(route, request),
        "town": route["town"],
        "attempt_ids": [attempt["experiment_id"] for attempt in record["attempts"]],
        "reason": reason,
        "data_status": data_status,
        "last_marker_sha256": marker,
    }


def _missing_scenes(root: Path, state: Path, request: dict[str, Any],
                    progress: dict[str, Any]) -> dict[str, Any]:
    """Record only routes with no data after verified UE4 retries are exhausted.

    Pending, in-flight, cleanup, agent, and scoring failures remain in the
    progress ledger and are eligible for explicit resume/recovery.  They are
    not labelled ``no_data`` merely because a batch process stopped.
    """
    entries = []
    for route in request["routes"]:
        route_id = route["route_id"]
        record = progress["routes"][route_id]
        if record["status"] != "DEFERRED_UE4_CRASH":
            continue
        attempts = record["attempts"]
        crash = next((attempt for attempt in reversed(attempts)
                      if attempt["status"] == "UE4_CRASH_EXHAUSTED"), None)
        last = crash or (attempts[-1] if attempts else {})
        entries.append(_missing_scene_entry(
            route, request, record,
            last.get("infrastructure_reason", "ue4_crash_deferred"),
            "no_data", last.get("infrastructure_marker_sha256")))
    return {
        "schema_version": MISSING_SCENES_SCHEMA,
        "batch_id": state.name,
        "stage": request["stage"], "source": request["source"],
        "request_sha256": progress["request_sha256"],
        "missing_scenes": entries,
    }


def _missing_scenes_path(root: Path, state: Path, request: dict[str, Any]) -> Path:
    batch = root / "experiments" / request["stage"] / request["source"] / state.name
    if batch.is_symlink() or batch.resolve() != batch:
        raise ValueError("series batch experiment root is linked")
    try:
        batch.relative_to(root / "experiments")
    except ValueError as exc:
        raise ValueError("series missing-scenes path escapes experiments root") from exc
    return batch / "missing_scenes.json"


def _write_missing_scenes(root: Path, state: Path, request: dict[str, Any],
                          progress: dict[str, Any]) -> None:
    path = _missing_scenes_path(root, state, request)
    if not path.parent.exists() and not any(record["attempts"]
                                             for record in progress["routes"].values()):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("series missing-scenes ledger is linked")
    _atomic_json(path, _missing_scenes(root, state, request, progress))


def _verify_missing_scenes(root: Path, state: Path, request: dict[str, Any],
                           progress: dict[str, Any]) -> None:
    path = _missing_scenes_path(root, state, request)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("series missing-scenes ledger is absent: {}".format(path))
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    expected = _missing_scenes(root, state, request, progress)
    if on_disk == expected:
        return
    # Ledgers written before the categories were broadened (v1) only contain
    # retry-exhausted UE4 crashes. Accept them when every recorded entry still
    # matches the freshly computed ledger for the same route; entries may be
    # narrower in coverage but never altered or invented.
    if on_disk.get("schema_version") == LEGACY_MISSING_SCENES_SCHEMA:
        same_identity = (on_disk.get("batch_id") == expected["batch_id"] and
                         on_disk.get("request_sha256") == expected["request_sha256"])
        expected_by_id = {entry["route_id"]: entry for entry in expected["missing_scenes"]}
        entries_intact = all(
            entry.get("route_id") in expected_by_id and
            all(expected_by_id[entry["route_id"]].get(key) == value
                for key, value in entry.items())
            for entry in on_disk.get("missing_scenes", []))
        if same_identity and entries_intact:
            return
    raise ValueError("series missing-scenes ledger differs from batch progress")


def _write_progress(state: Path, request: dict[str, Any], progress: dict[str, Any]) -> None:
    deferred = _deferred_ids(request, progress)
    progress["deferred_route_count"] = len(deferred)
    progress["deferred_route_ids"] = deferred
    with _series_state_lock(state):
        _atomic_json(state / "progress.json", progress)
        _write_missing_scenes(Path(request["root"]).resolve(), state, request, progress)


def _batch_status(request: dict[str, Any], progress: dict[str, Any]) -> str:
    statuses = [progress["routes"][route["route_id"]]["status"] for route in request["routes"]]
    if "DEFERRED_UE4_CRASH" in statuses:
        return "PASS_WITH_DEFERRED"
    if "SCORED_FAILED" in statuses:
        return "PASS_WITH_SCORED_FAILURES"
    if "SCORED_WITH_CLEANUP_WARNING" in statuses:
        return "PASS_WITH_CLEANUP_WARNINGS"
    if any(value in ("CAPTURED_BLOCKED",)
           for value in statuses):
        return "PASS_WITH_CENSORED"
    return "PASS"


def _report_dir(root: Path, series_id: str, request: dict[str, Any]) -> Path:
    return root / "reports/closed_loop_series" / request["stage"] / request["source"] / series_id


def _validate_report(directory: Path, series_id: str, request_sha: str, schema: Optional[str] = None) -> None:
    summary = directory / "summary.json"
    if directory.is_symlink() or summary.is_symlink() or not summary.is_file():
        raise FileNotFoundError("series report identity is missing: {}".format(summary))
    payload = json.loads(summary.read_text(encoding="utf-8"))
    expected_schema = schema or SCHEMA
    if (payload.get("schema_version") != expected_schema or payload.get("series_id") != series_id or
            payload.get("request_sha256") != request_sha):
        raise ValueError("series report identity/request SHA differs from frozen batch: {}".format(summary))


def _atomic_text(path: Path, value: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=str(path.parent), prefix=path.name + ".",
                                     suffix=".tmp", delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(value)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(str(tmp), str(path))


def _verify_deferred_record(root: Path, state: Path, record: dict[str, Any]) -> None:
    attempts = record.get("attempts") or []
    if not attempts or attempts[-1].get("status") != "UE4_CRASH_EXHAUSTED":
        raise ValueError("deferred route lacks exhausted verified-UE4 attempt")
    for attempt in attempts:
        if attempt.get("status") not in ("UE4_CRASH", "UE4_CRASH_EXHAUSTED"):
            continue
        retirement = attempt.get("retirement") or {}
        evidence_rel = retirement.get("evidence_relpath")
        if not evidence_rel or not retirement.get("evidence_sha256"):
            raise ValueError("deferred route lacks crash retirement evidence")
        evidence_dir = (root / evidence_rel).resolve()
        try:
            evidence_dir.relative_to(state / "crash_evidence")
        except ValueError as exc:
            raise ValueError("deferred crash evidence escapes its batch") from exc
        evidence = evidence_dir / "evidence.json"
        if evidence.is_symlink() or not evidence.is_file() or sha256_file(evidence) != retirement["evidence_sha256"]:
            raise ValueError("deferred crash evidence hash differs from batch ledger")


def _write_report(root: Path, series_id: str, request: dict[str, Any],
                  progress: dict[str, Any]) -> Path:
    directory = _report_dir(root, series_id, request)
    if directory.exists() or directory.is_symlink():
        _validate_report(directory, series_id, progress["request_sha256"],
                         progress.get("schema_version", SCHEMA))
    else:
        directory.mkdir(parents=True, exist_ok=False)
    prior_evidence = request.get("skipped_terminal_evidence", [])
    entries = []
    for route in request["routes"]:
        record = progress["routes"][route["route_id"]]
        entries.append({
            "route_id": route["route_id"], "town": route["town"],
            "scene": _scene_component(route, request),
            "status": record["status"], "attempts": record["attempts"],
        })
    payload = {
        "schema_version": progress.get("schema_version", SCHEMA), "series_id": series_id,
        "git_commit": progress["git_commit"], "request_sha256": progress["request_sha256"],
        "status": progress["status"], "routes": entries,
        "route_pool": request["route_pool"],
        "route_pool_manifest_sha256": request["route_pool_manifest_sha256"],
        "censored_route_count": sum(row["status"] in
                                     ("CAPTURED_BLOCKED",)
                                     for row in entries),
        "scored_failed_route_count": sum(row["status"] == "SCORED_FAILED" for row in entries),
        "skipped_prior_terminal_count": len(prior_evidence),
        "skipped_prior_terminal_evidence": prior_evidence,
        "deferred_route_count": progress["deferred_route_count"],
        "deferred_route_ids": progress["deferred_route_ids"],
        "note": "Only task-owned UE4 exits are retried; every attempt remains in the denominator.",
    }
    lines = ["# 连续 CARLA 场景采集", "", "- 批次：`{}`".format(series_id),
             "- 提交：`{}`".format(progress["git_commit"]),
             "- 路线池：`{}`，清单 SHA-256：`{}`".format(
                 request["route_pool"], request["route_pool_manifest_sha256"]),
             "- 模式：`{}`，阶段：`{}`，来源：`{}`".format(
                 request["drive_mode"], request["stage"], request["source"]),
             "- 旧批次已验证终态：{} 条；来源：`{}`".format(
                 len(prior_evidence), prior_evidence[0]["prior_series_id"]
                 if prior_evidence else "none"), "",
             "| 路线 | Town | 状态 | 尝试次数 | 实验 ID |", "| --- | --- | --- | ---: | --- |"]
    for row in entries:
        last = row["attempts"][-1]
        lines.append("| {} | {} | {} | {} | `{}` |".format(
            row["route_id"], row["town"], row["status"], len(row["attempts"]),
            last["experiment_id"]))
    lines.extend(("", "每条路线使用独立 CARLA 进程。仅任务自有 UE4 退出可重试一次；"
                  "agent、评分、端口占用和清场失败立即停止。原始 episode 在 data/raw/posttraining_v1；"
                  "两份实际控车者评分报告在各实验的 report/closed_loop_scores。", ""))
    _atomic_text(directory / "README.md", "\n".join(lines))
    _atomic_json(directory / "summary.json", payload)
    return directory


def run(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    if args.pause_after is not None and args.pause_after <= 0:
        raise ValueError("--pause-after must be positive")
    config = ProjectConfig.load(root)
    request = _request(args, root, config)
    for route in request["routes"]:
        _scene_component(route, request)
    series_id = validate_id(args.series_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if len(series_id) > 96:
        raise ValueError("series_id exceeds the validated batch_id length")
    if args.resume and args.series_id is None:
        raise ValueError("--resume requires --series-id")
    retry_deferred = getattr(args, "retry_deferred", False)
    targeted = getattr(args, "deferred_route_ids", None) or []
    if retry_deferred and not args.resume:
        raise ValueError("--retry-deferred requires --resume")
    if targeted and not retry_deferred:
        raise ValueError("--deferred-route-id requires --retry-deferred")
    if len(set(targeted)) != len(targeted):
        raise ValueError("duplicate --deferred-route-id")
    request_bytes = json.dumps(request, sort_keys=True, separators=(",", ":")).encode("utf-8")
    request_sha = hashlib.sha256(request_bytes).hexdigest()
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "series_id": series_id,
                          "request_sha256": request_sha, "request": request},
                         sort_keys=True, indent=2))
        return 0
    if int(request.get("workers", 1)) > 1:
        from src.onsite_common.runtime.series.parallel import run_parallel
        return run_parallel(args, root, config, request, series_id, request_sha)
    state = root / "state/closed_loop_series" / series_id
    if args.resume:
        stored = json.loads((state / "request.json").read_text(encoding="utf-8"))
        progress = json.loads((state / "progress.json").read_text(encoding="utf-8"))
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True).strip()
        if stored != request or progress.get("request_sha256") != request_sha or progress.get("git_commit") != commit:
            raise ValueError("series resume requires identical config/assets/options and Git commit")
        queued = _deferred_ids(request, progress)
        if targeted:
            unknown = sorted(set(targeted) - set(progress["routes"]))
            unqueued = sorted(set(targeted) - set(queued))
            if unknown or unqueued:
                raise ValueError("target route is not queued for deferred UE4 retry: {}".format(
                    unknown or unqueued))
        if retry_deferred and progress.get("status") != "PASS_WITH_DEFERRED":
            raise ValueError("--retry-deferred requires a completed batch with deferred UE4 routes")
        if progress.get("status") in ("PASS", "PASS_WITH_CENSORED",
                                      "PASS_WITH_SCORED_FAILURES", "PASS_WITH_DEFERRED") and not retry_deferred:
            for record in progress["routes"].values():
                if record["status"] == "DEFERRED_UE4_CRASH":
                    _verify_deferred_record(root, state, record)
                else:
                    _verify_terminal(root, record["attempts"][-1],
                                     request["collect_data"] if request["collect_data"] is not None
                                     else request["drive_mode"] == "shadow")
            report = _report_dir(root, series_id, request)
            _validate_report(report, series_id, request_sha)
            if queued or _missing_scenes_path(root, state, request).exists():
                _verify_missing_scenes(root, state, request, progress)
            print(json.dumps({"status": progress["status"], "series_id": series_id,
                              "report": str(report), "resumed_read_only": True,
                              "deferred_route_count": len(queued),
                              "deferred_route_ids": queued}, sort_keys=True))
            return 0
        if retry_deferred:
            _validate_report(_report_dir(root, series_id, request), series_id, request_sha)
            _verify_missing_scenes(root, state, request, progress)
            for route_id in (targeted or queued):
                _verify_deferred_record(root, state, progress["routes"][route_id])
        _require_clean_git_snapshot(root, expected_commit=commit)
    else:
        commit = _require_clean_git_snapshot(root)
        state.mkdir(parents=True, exist_ok=False)
        _atomic_json(state / "request.json", request)
        progress = {"schema_version": SCHEMA, "request_sha256": request_sha,
                    "git_commit": commit,
                    "routes": {route["route_id"]: {"status": "PENDING", "attempts": []}
                               for route in request["routes"]}}
        _write_progress(state, request, progress)
    selected_deferred = set(targeted or _deferred_ids(request, progress)) if retry_deferred else set()
    with (state / "series.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        rt = request["runtime"]
        previous = None
        for route in request["routes"]:
            route_id = route["route_id"]
            scene = _scene_component(route, request)
            record = progress["routes"][route_id]
            if record["status"] == "DEFERRED_UE4_CRASH":
                if route_id not in selected_deferred:
                    _verify_deferred_record(root, state, record)
                    continue
                window_start = len(record["attempts"])
            elif record["status"] == "PENDING":
                window_start = len(record["attempts"])
            elif record["status"] in ("PASS", "SCORED_FAILED", "CAPTURED_BLOCKED"):
                _verify_terminal(root, record["attempts"][-1],
                             request["collect_data"] if request["collect_data"] is not None
                             else request["drive_mode"] == "shadow")
                continue
            else:
                window_start = 0
            if record["status"] == "RUNNING":
                raise RuntimeError("interrupted live attempt requires ownership inspection before resume")
            if record["status"] not in ("PENDING", "INFRA_RETRY", "DEFERRED_UE4_CRASH"):
                raise RuntimeError("nonrecoverable route failure requires a new series")
            while len(record["attempts"]) < window_start + 1 + request["infra_retries"]:
                _require_clean_git_snapshot(root, expected_commit=commit)
                free = shutil.disk_usage(str(root)).free
                if free < config.collection_storage["min_free_bytes"]:
                    raise RuntimeError("disk low watermark before route {}: free={}".format(route_id, free))
                _assert_quiescent(root, previous, rt["carla"], rt["traffic_manager"], rt["carla_gpu"])
                index = len(record["attempts"])
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                purpose = "series_{}_a{}".format(series_id, index)
                identity = RunIdentity.create(request["stage"], request["source"],
                                              scene,
                                              timestamp,
                                              "teacher" if request["drive_mode"] == "teacher" else "uniad",
                                              purpose, request["repeat"], batch_id=series_id)
                paths = RunPaths.for_identity(root, identity)
                command = _command(root, request, route_id, identity)
                attempt = {
                    "index": index, "experiment_id": identity.experiment_id,
                    "experiment_relpath": str(paths.experiment_dir.relative_to(root)),
                    "status": "RUNNING", "returncode": None,
                }
                record["attempts"].append(attempt)
                record["status"] = "RUNNING"
                _write_progress(state, request, progress)
                print("SERIES_ROUTE_START route={} attempt={} experiment={}".format(
                    route_id, index, identity.experiment_id), flush=True)
                returncode, interrupted = _run_child(
                    root, command, state / "{}_a{}.log".format(route_id, index))
                attempt["returncode"] = returncode
                previous = paths.active_dir
                try:
                    _assert_quiescent(root, previous, rt["carla"], rt["traffic_manager"], rt["carla_gpu"])
                except Exception as exc:
                    attempt["status"] = "CLEANUP_FAILED"
                    record["status"] = "CLEANUP_FAILED"
                    attempt["error"] = str(exc)
                    _write_progress(state, request, progress)
                    raise
                if interrupted:
                    attempt["status"] = "INTERRUPTED"
                    record["status"] = "INTERRUPTED"
                    _write_progress(state, request, progress)
                    raise RuntimeError("series was interrupted after owned worker cleanup; new series required")
                if returncode == 0:
                    try:
                        terminal_status = _verify_terminal(root, attempt,
                                     request["collect_data"] if request["collect_data"] is not None
                                     else request["drive_mode"] == "shadow")
                    except Exception as exc:
                        attempt["status"] = "OUTPUT_FAILED"
                        record["status"] = "OUTPUT_FAILED"
                        attempt["error"] = str(exc)
                        _write_progress(state, request, progress)
                        raise
                    attempt["status"] = terminal_status
                    record["status"] = terminal_status
                    _write_progress(state, request, progress)
                    print("SERIES_ROUTE_{} route={} attempt={}".format(terminal_status, route_id, index), flush=True)
                    break
                try:
                    marker = _infra_marker(paths.active_dir, route_id, request)
                except Exception as exc:
                    attempt["status"] = "FAILED"
                    record["status"] = "FAILED"
                    attempt["error"] = str(exc)
                    _write_progress(state, request, progress)
                    raise
                if marker is not None and index < window_start + request["infra_retries"]:
                    attempt["status"] = "UE4_CRASH"
                    attempt["infrastructure_marker_sha256"] = sha256_file(
                        paths.active_dir / "infrastructure_failure_v1.json")
                    attempt["infrastructure_reason"] = marker["reason"]
                    try:
                        attempt["retirement"] = _retire_crashed_attempt(
                            root, state, paths, route_id, index, scene)
                    except Exception as exc:
                        attempt["status"] = "CLEANUP_FAILED"
                        record["status"] = "CLEANUP_FAILED"
                        attempt["error"] = str(exc)
                        _write_progress(state, request, progress)
                        raise
                    record["status"] = "INFRA_RETRY"
                    _write_progress(state, request, progress)
                    print("SERIES_ROUTE_RETRY route={} reason={} next_attempt={}".format(
                        route_id, marker["reason"], index + 1), flush=True)
                    continue
                if marker is not None:
                    attempt["status"] = "UE4_CRASH_EXHAUSTED"
                    attempt["infrastructure_marker_sha256"] = sha256_file(
                        paths.active_dir / "infrastructure_failure_v1.json")
                    attempt["infrastructure_reason"] = marker["reason"]
                    try:
                        attempt["retirement"] = _retire_crashed_attempt(
                            root, state, paths, route_id, index, scene)
                    except Exception as exc:
                        attempt["status"] = "CLEANUP_FAILED"
                        record["status"] = "CLEANUP_FAILED"
                        attempt["error"] = str(exc)
                        _write_progress(state, request, progress)
                        raise
                    record["status"] = "DEFERRED_UE4_CRASH"
                    _write_progress(state, request, progress)
                    print("SERIES_ROUTE_DEFERRED route={} attempts={} reason={}".format(
                        route_id, len(record["attempts"]) - window_start, marker["reason"]), flush=True)
                    break
                attempt["status"] = "FAILED"
                record["status"] = "FAILED"
                _write_progress(state, request, progress)
                raise RuntimeError("route {} failed, rc={}, status={}; inspect {}".format(
                    route_id, returncode, attempt["status"], state))
            if args.pause_after is not None and not retry_deferred:
                passed = sum(item["status"] in ("PASS", "SCORED_FAILED", "SCORED_WITH_CLEANUP_WARNING",
                                                      "CAPTURED_BLOCKED")
                             for item in progress["routes"].values())
                if passed >= args.pause_after and passed < len(request["routes"]):
                    progress["status"] = "PAUSED"
                    _write_progress(state, request, progress)
                    print(json.dumps({"status": "PAUSED", "series_id": series_id,
                                      "completed_routes": passed, "total_routes": len(request["routes"]),
                                      "resume": "--resume --series-id {}".format(series_id)},
                                     sort_keys=True))
                    return 0
        progress["status"] = _batch_status(request, progress)
        _write_progress(state, request, progress)
        directory = _write_report(root, series_id, request, progress)
        print(json.dumps({"status": progress["status"], "series_id": series_id,
                          "report": str(directory), "routes": progress["routes"],
                          "deferred_route_count": progress["deferred_route_count"],
                          "deferred_route_ids": progress["deferred_route_ids"]},
                         sort_keys=True, indent=2))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
