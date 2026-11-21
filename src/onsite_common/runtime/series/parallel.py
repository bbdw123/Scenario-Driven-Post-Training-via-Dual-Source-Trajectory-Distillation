"""Parent-owned multi-worker closed-loop scheduler.

The module deliberately delegates each route to the existing typed closed-loop
worker. It only owns queueing, tuple assignment and the progress ledger; worker
processes never edit shared series state.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from src.onsite_common.experiments.identity import RunIdentity, RunPaths
from src.onsite_common.runtime.series.capacity import validate_capacity
from src.onsite_common.runtime.series.contracts import WorkerTuple
from src.onsite_common.runtime.series.scheduler import RouteScheduler


def _route_map(request: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {str(route["route_id"]): route for route in request["routes"]}


def _terminal(status: str) -> bool:
    return status in ("PASS", "SCORED_FAILED", "CAPTURED_BLOCKED",
                      "DEFERRED_UE4_CRASH")


def _tuple_map(request: Mapping[str, Any]) -> Dict[str, WorkerTuple]:
    values = {}
    for item in request.get("worker_tuples", []):
        values[str(item["worker_id"])] = WorkerTuple.from_mapping(item, len(values))
    if not values:
        raise ValueError("parallel request has no worker tuples")
    return values


def _prepare_attempt(root: Path, state: Path, request: Mapping[str, Any],
                     route: Mapping[str, Any], worker: WorkerTuple,
                     index: int) -> Tuple[Dict[str, Any], RunPaths, list]:
    """Build the attempt command via the proven single-route CLI.

    closed_loop.py owns checkpoint resolution, map assets, blocked rules,
    seed manifests and the resolved-config contract; do not duplicate it here.
    """
    from src.onsite_common.runtime.closed_loop_series import _command

    series_id = str(request["series_id"])
    model = "teacher" if request["drive_mode"] == "teacher" else "uniad"
    scene = str(request["scene_components"][str(route["route_id"])])
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    purpose = "series_{}_a{}".format(series_id, index)
    identity = RunIdentity.create(
        request["stage"], request["source"], scene, timestamp, model, purpose,
        int(request["repeat"]), batch_id=series_id,
    )
    paths = RunPaths.for_identity(root, identity)
    runtime_override = {
        "carla": worker.carla_port,
        "traffic_manager": worker.traffic_manager_port,
        "carla_gpu": worker.carla_gpu,
        "model_gpu": worker.model_gpu,
        "timeout_seconds": int(request["runtime"]["timeout_seconds"]),
    }
    command = _command(root, dict(request), str(route["route_id"]), identity,
                       runtime_override=runtime_override)
    attempt = {
        "index": index,
        "experiment_id": identity.experiment_id,
        "experiment_relpath": str(paths.experiment_dir.relative_to(root)),
        "status": "RUNNING",
        "returncode": None,
        "worker_id": worker.worker_id,
        "worker_tuple": dict(worker.as_dict()),
        "started_at_epoch": time.time(),
    }
    return attempt, paths, command


def _run_attempt(root: Path, state: Path, request: Mapping[str, Any],
                 route: Mapping[str, Any], worker: WorkerTuple,
                 attempt: Dict[str, Any], paths: RunPaths, command: list,
                 process_registry: Dict[int, Path]) -> Dict[str, Any]:
    from src.onsite_common.runtime.closed_loop_series import (
        RETRY_REASONS, _assert_quiescent, _infra_marker, _retire_crashed_attempt,
        _run_child, _verify_terminal,
    )

    log = state / "{}_a{}.log".format(route["route_id"], attempt["index"])
    # If a prior attempt left a log with the same name, append a suffix
    if log.exists():
        suffix = 1
        while (state / "{}_a{}_{}.log".format(route["route_id"], attempt["index"], suffix)).exists():
            suffix += 1
        log = state / "{}_a{}_{}.log".format(route["route_id"], attempt["index"], suffix)
    returncode, interrupted = _run_child(root, command, log, process_registry)
    attempt["returncode"] = returncode
    try:
        _assert_quiescent(
            root, paths.active_dir, worker.carla_port,
            worker.traffic_manager_port, worker.carla_gpu,
        )
    except Exception as exc:
        attempt["status"] = "CLEANUP_FAILED"
        attempt["error"] = str(exc)
        return {"kind": "fatal", "attempt": attempt, "error": str(exc)}
    if interrupted:
        attempt["status"] = "INTERRUPTED"
        return {"kind": "stopped", "attempt": attempt}
    if returncode == 0:
        try:
            status = _verify_terminal(root, attempt, bool(request["collect_data"]))
        except Exception as exc:
            attempt["status"] = "OUTPUT_FAILED"
            attempt["error"] = str(exc)
            return {"kind": "fatal", "attempt": attempt, "error": str(exc)}
        attempt["status"] = status
        return {"kind": "terminal", "status": status, "attempt": attempt}
    marker_request = dict(request)
    marker_request["runtime"] = dict(worker.runtime)
    marker_request["runtime"]["timeout_seconds"] = int(request["runtime"]["timeout_seconds"])
    marker = _infra_marker(paths.active_dir, str(route["route_id"]), marker_request)
    if marker is None:
        attempt["status"] = "FAILED"
        attempt["error"] = "route {} failed, rc={}".format(route["route_id"], returncode)
        return {"kind": "fatal", "attempt": attempt, "error": attempt["error"]}
    attempt["infrastructure_reason"] = marker["reason"]
    attempt["infrastructure_marker_sha256"] = __import__(
        "src.onsite_common.posttraining.engine.checkpoints", fromlist=["sha256_file"]
    ).sha256_file(paths.active_dir / "infrastructure_failure_v1.json")
    try:
        retirement = _retire_crashed_attempt(
            root, state, paths, str(route["route_id"]), int(attempt["index"]),
            str(request["scene_components"][str(route["route_id"])]),
        )
    except Exception as exc:
        attempt["status"] = "CLEANUP_FAILED"
        attempt["error"] = str(exc)
        return {"kind": "fatal", "attempt": attempt, "error": str(exc)}
    attempt["retirement"] = retirement
    if marker["reason"] in RETRY_REASONS and int(attempt["index"]) < int(request["infra_retries"]):
        attempt["status"] = "UE4_CRASH"
        return {"kind": "retry", "attempt": attempt}
    attempt["status"] = "UE4_CRASH_EXHAUSTED"
    return {"kind": "deferred", "status": "DEFERRED_UE4_CRASH", "attempt": attempt}


def _kill_process_groups(registry: Mapping[int, Path]) -> None:
    for pid in list(registry):
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            continue


def run_parallel(args: Any, root: Path, config: Any, request: Dict[str, Any],
                 series_id: str, request_sha: str) -> int:
    from src.onsite_common.runtime.closed_loop import _require_clean_git_snapshot
    from src.onsite_common.runtime.closed_loop_series import (
        PARALLEL_SCHEMA, _batch_status, _report_dir,
        _validate_report, _verify_deferred_record, _verify_terminal,
        _write_progress, _write_report,
    )

    root = Path(root).resolve()
    # Serial variant selection before any parallel worker starts.
    # This mutates shared files so it must happen exactly once, before parallelism.
    if request["drive_mode"] in ("uniad", "shadow") and request.get("variant"):

        import subprocess as _sp
        _sel = root / "src/onsite_uniad/runtime/variants/select_uniad_variant.sh"

        _sp.run(["bash", str(_sel), str(root), request["variant"]], check=True, cwd=str(root), capture_output=True)
    # Mark all children as parallel workers so they skip the shared-file variant swap.
    os.environ["ONSITE_PARALLEL_WORKER"] = "1"

    state = root / "state/closed_loop_series" / series_id
    tuple_values = _tuple_map(request)
    min_free = int(config.collection_storage["min_free_bytes"])
    capacity = validate_capacity(
        root, tuple_values.values(), min_free,
        lambda port: __import__(
            "src.onsite_common.runtime.closed_loop_series",
            fromlist=["_port_free"]
        )._port_free(port),
        check_ports=not bool(getattr(args, "dry_run", False)),
    )
    runtime_request = dict(request)
    runtime_request["series_id"] = series_id
    runtime_request["scene_components"] = {
        str(route["route_id"]): _scene_name(root, request, route)
        for route in request["routes"]
    }
    runtime_request["worker_tuples"] = [dict(item.as_dict()) for item in tuple_values.values()]
    # A parallel request is only persisted after all tuples have passed gates.
    if getattr(args, "resume", False):
        if not state.is_dir():
            raise FileNotFoundError("parallel series state is absent: {}".format(state))
        stored = json.loads((state / "request.json").read_text(encoding="utf-8"))
        progress = json.loads((state / "progress.json").read_text(encoding="utf-8"))
        stored_sha = hashlib.sha256(
            json.dumps(stored, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if progress.get("request_sha256") != stored_sha:
            raise ValueError("parallel frozen request SHA-256 differs from progress ledger")
        if stored != request or stored_sha != request_sha:
            raise ValueError("parallel resume requires identical config/assets/options")
        # Cross-commit resume: allow different git commit, but warn
        commit = _require_clean_git_snapshot(root)
        if progress.get("git_commit") != commit:
            import sys
            print("WARNING: resume across commits ({} -> {})".format(
                progress.get("git_commit", "?")[:8], commit[:8]), file=sys.stderr)
            progress["git_commit"] = commit
        # Clear stale terminal status from prior batch; we are resuming
        progress.pop("status", None)
        progress.pop("error", None)
        # Reconcile interrupted routes without discarding their attempt evidence.
        # A result.json alone is enough for evaluation-only runs; raw collection
        # additionally requires the immutable summary/manifest/scorecards gate.
        resumed_incomplete = []
        for route_id, record in progress["routes"].items():
            if record["status"] not in ("RUNNING", "INFRA_RETRY", "FAILED"):
                continue
            recovered = False
            attempts = record.get("attempts", [])
            if attempts:
                last = attempts[-1]
                rel = last.get("experiment_relpath")
                if rel:
                    run_dir = root / rel
                    result_file = run_dir / "results" / "result.json"
                    if result_file.is_file():
                        import json as _json
                        result = _json.loads(result_file.read_text(encoding="utf-8"))
                        entry = result.get("entry_status")
                        eligible = result.get("eligible")
                        records = result.get("_checkpoint", {}).get("records", [])
                        result_status = (records[0].get("status", "")
                                         if records else "")
                        result_valid = (entry == "Finished" and eligible is True and
                                        records and result_status.startswith(
                                            ("Completed", "Perfect", "Failed")))
                        if result_valid and not bool(request["collect_data"]):
                            record["status"] = ("SCORED_FAILED" if "Failed" in result_status
                                                else "PASS")
                            recovered = True
                        elif result_valid and bool(request["collect_data"]):
                            try:
                                record["status"] = _verify_terminal(
                                    root, last, True)
                            except (FileNotFoundError, ValueError):
                                recovered = False
                            else:
                                recovered = True
                        if recovered:
                            resumed_incomplete.append(
                                (route_id, "recovered_from_complete_result", record["status"]))
                            continue
            if attempts and isinstance(attempts[-1], dict):
                attempts[-1].setdefault("resume_actions", []).append(
                    "reset_to_pending_without_complete_output")
            record["status"] = "PENDING"
            resumed_incomplete.append((route_id, "reset_to_pending", "incomplete"))
        if resumed_incomplete:
            progress.setdefault("resume_actions", []).extend(resumed_incomplete)
        if progress.get("status") in ("PASS", "PASS_WITH_CENSORED",
                                      "PASS_WITH_SCORED_FAILURES", "PASS_WITH_DEFERRED"):
            if not getattr(args, "retry_deferred", False):
                for record in progress["routes"].values():
                    if record["status"] == "DEFERRED_UE4_CRASH":
                        _verify_deferred_record(root, state, record)
                    elif record["attempts"]:
                        _verify_terminal(
                            root, record["attempts"][-1], bool(request["collect_data"])
                        )
                _validate_report(_report_dir(root, series_id, request), series_id,
                                 request_sha, PARALLEL_SCHEMA)
                print(json.dumps({"status": progress["status"], "series_id": series_id,
                                  "resumed_read_only": True}, sort_keys=True))
                return 0
    else:
        _require_clean_git_snapshot(root)
        state.mkdir(parents=True, exist_ok=False)
        _atomic_json(state / "request.json", request)
        progress = {
            "schema_version": PARALLEL_SCHEMA,
            "request_sha256": request_sha,
            "git_commit": _require_clean_git_snapshot(root),
            "workers": len(tuple_values),
            "capacity_snapshot": dict(capacity),
            "routes": {str(route["route_id"]): {"status": "PENDING", "attempts": []}
                       for route in request["routes"]},
            "worker_state": {worker_id: {"status": "IDLE", "current_route": None}
                             for worker_id in tuple_values},
        }
        _write_progress(state, request, progress)
    route_by_id = _route_map(request)
    selected_deferred = set(getattr(args, "deferred_route_ids", None) or [])
    retry_deferred = bool(getattr(args, "retry_deferred", False))
    pending = []
    for route in request["routes"]:
        route_id = str(route["route_id"])
        record = progress["routes"][route_id]
        status = record["status"]
        if _terminal(status):
            if status == "DEFERRED_UE4_CRASH" and retry_deferred and (
                    not selected_deferred or route_id in selected_deferred):
                _verify_deferred_record(root, state, record)
                pending.append(route_id)
            continue
        if status in ("RUNNING", "INFRA_RETRY"):
            raise RuntimeError("parallel resume found a live/non-terminal route: {}".format(route_id))
        pending.append(route_id)
    if retry_deferred:
        unknown = selected_deferred - set(route_by_id)
        if unknown:
            raise ValueError("unknown deferred route IDs: {}".format(sorted(unknown)))
    pause_after = getattr(args, "pause_after", None)
    scheduler = RouteScheduler(pending, tuple(tuple_values), pause_after)
    process_registry: Dict[int, Path] = {}
    futures: Dict[Future, Tuple[str, str, Dict[str, Any], RunPaths]] = {}
    executor = ThreadPoolExecutor(max_workers=len(tuple_values), thread_name_prefix="onsite-series")
    fatal: Optional[BaseException] = None
    stopped = False
    last_submission = [None]
    stagger_seconds = float(request.get("startup_stagger_seconds", 0.0))
    try:
        def submit_available() -> None:
            for worker_id, worker in tuple_values.items():
                if worker_id in {item[0] for item in futures.values()}:
                    continue
                claim = scheduler.claim_next(worker_id)
                if claim is None:
                    continue
                route = route_by_id[claim.route_id]
                if last_submission[0] is not None and stagger_seconds > 0:
                    elapsed = time.monotonic() - last_submission[0]
                    if elapsed < stagger_seconds:
                        time.sleep(stagger_seconds - elapsed)
                record = progress["routes"][claim.route_id]
                index = len(record["attempts"])
                attempt, paths, command = _prepare_attempt(
                    root, state, runtime_request, route, worker, index
                )
                record["attempts"].append(attempt)
                record["status"] = "RUNNING"
                progress["worker_state"][worker_id] = {
                    "status": "RUNNING", "current_route": claim.route_id,
                    "experiment_id": attempt["experiment_id"],
                }
                _write_progress(state, request, progress)
                future = executor.submit(
                    _run_attempt, root, state, runtime_request, route, worker,
                    attempt, paths, command, process_registry
                )
                last_submission[0] = time.monotonic()
                futures[future] = (worker_id, claim.route_id, attempt, paths)
        submit_available()
        while futures:
            done, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            for future in done:
                worker_id, route_id, attempt, paths = futures.pop(future)
                progress["worker_state"][worker_id] = {
                    "status": "IDLE", "current_route": None
                }
                try:
                    outcome = future.result()
                except BaseException as exc:
                    outcome = {"kind": "fatal", "attempt": attempt, "error": str(exc)}
                kind = outcome["kind"]
                record = progress["routes"][route_id]
                record["attempts"][-1] = outcome["attempt"]
                if kind == "terminal":
                    record["status"] = outcome["status"]
                    scheduler.finish(route_id, outcome["status"])
                elif kind == "deferred":
                    record["status"] = "DEFERRED_UE4_CRASH"
                    scheduler.finish(route_id, "DEFERRED_UE4_CRASH")
                elif kind == "retry":
                    record["status"] = "INFRA_RETRY"
                    scheduler.requeue(route_id)
                elif kind == "stopped":
                    record["status"] = "INTERRUPTED"
                    scheduler.finish(route_id, "INTERRUPTED")
                    stopped = True
                else:
                    record["status"] = "FAILED"
                    scheduler.finish(route_id, "FAILED")
                    fatal = RuntimeError(str(outcome.get("error", "parallel worker failed")))
                    break
                _write_progress(state, request, progress)
            if fatal is not None or stopped:
                break
            submit_available()
    except KeyboardInterrupt:
        stopped = True
        _kill_process_groups(process_registry)
    finally:
        if fatal is not None or stopped:
            _kill_process_groups(process_registry)
            for future in futures:
                future.cancel()
        executor.shutdown(wait=True)
    if fatal is not None:
        progress["status"] = "FAILED"
        progress["error"] = str(fatal)
        _write_progress(state, request, progress)
        raise fatal
    if stopped:
        progress["status"] = "USER_STOPPED"
        progress["stop_reason"] = "explicit_series_stop"
        _write_progress(state, request, progress)
        return 130
    if scheduler.pending:
        progress["status"] = "PAUSED"
        _write_progress(state, request, progress)
        print(json.dumps({
            "status": "PAUSED",
            "series_id": series_id,
            "completed_routes": sum(
                record["status"] in ("PASS", "SCORED_FAILED", "CAPTURED_BLOCKED",)
                for record in progress["routes"].values()),
            "total_routes": len(request["routes"]),
            "resume": "--resume --series-id {}".format(series_id),
            "workers": len(tuple_values),
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    progress["status"] = _batch_status(request, progress)
    _write_progress(state, request, progress)
    report = _write_report(root, series_id, request, progress)
    print(json.dumps({
        "status": progress["status"],
        "series_id": series_id,
        "report": str(report),
        "workers": len(tuple_values),
        "effective_parallelism": len(tuple_values),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _scene_name(root: Path, request: Mapping[str, Any],
                route: Mapping[str, Any]) -> str:
    from src.onsite_common.runtime.closed_loop_series import _scene_component
    return _scene_component(dict(route), dict(request))


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    import os
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(dict(payload), stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(str(temporary), str(path))
