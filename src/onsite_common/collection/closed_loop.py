"""Model-neutral closed-loop collection lifecycle.

A model adapter supplies the worker invocation and metric-to-episode decoding.
This layer owns process bookkeeping, capability gates and one immutable raw
artifact reference for every controller.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from abc import abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional

from .base import BaseCollector, CollectionRequest


@dataclass(frozen=True)
class WorkerInvocation:
    command: tuple[str, ...]
    environment: Mapping[str, str]
    metric_file: Path


def _read_json_object(path: Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected JSON object: {}".format(source))
    return value


def _promote_pending_infrastructure_marker(run: Path) -> Optional[Path]:
    """Finalize a task-owned crash marker after a scored cleanup warning.

    The worker writes ``.pending`` before its EXIT cleanup.  If UE4 dies while
    the official evaluator has already registered a route, cleanup can return
    non-zero even though the score is complete.  Promotion is atomic and never
    overwrites a final marker.
    """
    pending = run / "infrastructure_failure_v1.pending.json"
    final = run / "infrastructure_failure_v1.json"
    if not pending.exists():
        return None
    if pending.is_symlink() or final.is_symlink():
        raise ValueError("infrastructure marker must be an ordinary task file: {}".format(run))
    if final.exists():
        raise ValueError("both pending and finalized infrastructure markers exist: {}".format(run))
    payload = json.loads(pending.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "closed_loop_infrastructure_failure_v1":
        raise ValueError("infrastructure marker schema mismatch: {}".format(pending))
    pending.replace(final)
    return final


class ClosedLoopCollector(BaseCollector):
    """Shared route execution, episode finalization audit and capability gate."""

    @abstractmethod
    def worker_invocation(self, request: CollectionRequest,
                          result_dir: Path) -> WorkerInvocation:
        raise NotImplementedError

    @abstractmethod
    def build_episode(self, request: CollectionRequest,
                      metric: Path, raw_root: Path) -> Path:
        raise NotImplementedError

    def collect(self, request: CollectionRequest,
                seed_manifest: Mapping[str, Any]) -> Mapping[str, Any]:
        run = Path(request.output_dir).resolve()
        root = Path(request.root).resolve()
        result_dir = Path(request.results_dir).resolve() if request.results_dir else run / "result"
        if request.planning_cache_recovery is not None and (
                not request.completed_worker_recovery or request.metric_jsonl is None
                or request.recovery_dir is not None or not request.collect_data
                or request.collect_supervision):
            raise ValueError("planning-cache recovery requires completed-worker data without sensor supervision")
        if request.completed_worker_recovery:
            if not result_dir.is_dir():
                raise FileNotFoundError(result_dir)
        else:
            result_dir.mkdir(parents=True, exist_ok=True)
        worker_exit = None
        censored = request.recovery_dir is not None
        if request.metric_jsonl is None:
            invocation = self.worker_invocation(request, result_dir)
            environment = os.environ.copy()
            environment.update(invocation.environment)
            started = time.time()
            (run / "command.json").write_text(json.dumps({
                "command": list(invocation.command),
                "env": dict(invocation.environment),
                "started": started,
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            process = subprocess.run(invocation.command, cwd=str(root), env=environment)
            worker_exit = {"returncode": process.returncode,
                           "elapsed_seconds": time.time() - started}
            (run / "worker_exit.json").write_text(
                json.dumps(worker_exit, indent=2) + "\n", encoding="utf-8")
            if process.returncode != 0:
                candidate_stop = (process.returncode == 2 and request.collect_data and
                                  request.controller == "uniad" and
                                  request.teacher_shadow_mode == "observe")
                if candidate_stop and (result_dir / "early_stop_reason.json").is_file():
                    censored = True
                else:
                    # Check if the evaluator already produced a valid result before the worker failed.
                    # This handles the case where UE4 crashes during cleanup after the evaluator
                    # has finished writing result.json.
                    result_json = result_dir / "result.json"
                    if result_json.is_file():
                        result = json.loads(result_json.read_text(encoding="utf-8"))
                        records = result.get("_checkpoint", {}).get("records", [])
                        from src.onsite_common.evaluation.closed_loop_scorecards import (
                            has_scored_driving_outcome)
                        if (result.get("entry_status") == "Finished" and
                                result.get("eligible") is True and
                                len(records) == 1 and
                                has_scored_driving_outcome(records[0].get("status"))):
                            # Scoring is complete; worker failure is a cleanup issue, not a scoring issue.
                            # Mark this as a cleanup warning but continue processing.
                            worker_exit["cleanup_warning"] = "worker exited {} after evaluator completed".format(
                                process.returncode)
                            worker_exit["scored_with_cleanup_warning"] = True
                            censored = "cleanup_warning"
                            marker = _promote_pending_infrastructure_marker(run)
                            if marker is not None:
                                worker_exit["infrastructure_failure_marker"] = str(marker)
                        else:
                            qualification = "; no verified blocked-stop reason" if candidate_stop else ""
                            raise RuntimeError(
                                "closed-loop worker failed with returncode {}{}; inspect worker and "
                                "evaluator logs".format(process.returncode, qualification))
                    else:
                        qualification = "; no verified blocked-stop reason" if candidate_stop else ""
                        raise RuntimeError(
                            "closed-loop worker failed with returncode {}{}; inspect worker and "
                            "evaluator logs".format(process.returncode, qualification))
            metric = invocation.metric_file
        else:
            metric = Path(request.metric_jsonl)
            if request.completed_worker_recovery:
                if censored:
                    raise ValueError("completed-worker recovery cannot be a blocked-stop recovery")
                prior = json.loads((run / "worker_exit.json").read_text(encoding="utf-8"))
                if prior.get("returncode") != 0:
                    raise ValueError("completed-worker recovery requires verified worker returncode 0")
                from src.onsite_common.experiments.seeds import verify_process_seed_application
                verify_process_seed_application(
                    run / "seed_manifest.json", run / "applied_seeds.json",
                    execution="planning_cache_recovery"
                    if request.planning_cache_recovery is not None else "closed_loop")
                worker_exit = prior
        if censored == True:  # Only do early stop alignment for actual blocked stops
            from .early_stop_alignment import align_blocked_stop
            aligned = align_blocked_stop(run, result_dir, teacher_version=request.profile.teacher_generator)
            request = replace(request, recovery_dir=aligned.manifest.parent)
            metric = aligned.metric
            if worker_exit is None:
                prior = json.loads((run / "worker_exit.json").read_text(encoding="utf-8"))
                if prior.get("returncode") != 2:
                    raise ValueError("offline blocked-stop recovery lacks worker exit code 2")
                worker_exit = prior
        elif censored == "cleanup_warning":
            # Scoring completed but worker cleanup had issues. Continue with normal metric
            # processing: downstream censored checks must treat this as a completed scored
            # route, not as an early blocked stop. The warning stays recorded in worker_exit.
            censored = False
        metric = metric.resolve()
        if request.collect_data and request.controller != "teacher" and (not metric.is_file() or metric.stat().st_size == 0):
            raise FileNotFoundError("metric stream missing or empty: {}".format(metric))
        result_json = result_dir / "result.json"
        if request.metric_jsonl is None:
            from src.onsite_common.experiments.seeds import verify_process_seed_application
            verify_process_seed_application(
                run / "seed_manifest.json", run / "applied_seeds.json",
                execution="closed_loop")
        if not result_json.is_file():
            raise FileNotFoundError("closed-loop result missing: {}".format(result_json))
        result = json.loads(result_json.read_text(encoding="utf-8"))
        records = result.get("_checkpoint", {}).get("records", [])
        if censored is True:
            if records or result.get("entry_status") != "Started":
                raise ValueError("early-stopped evaluator must retain Started/no-final-record state")
            route_status = "EARLY_STOP_BLOCKED"
        else:
            if len(records) != 1 or not isinstance(records[0].get("status"), str):
                raise ValueError("closed-loop evaluator must report exactly one route status")
            route_status = records[0]["status"]
            from src.onsite_common.evaluation.closed_loop_scorecards import (
                has_scored_driving_outcome)
            if (result.get("entry_status") != "Finished" or
                    result.get("eligible") is not True or
                    not has_scored_driving_outcome(route_status)):
                raise RuntimeError("closed-loop evaluator lacks a scored driving outcome: {}".format(
                    route_status))
        if not request.collect_data:
            return {"control_authority": request.controller, "raw_episode": None,
                    "result_json": str(result_json), "worker_exit": worker_exit,
                    "route_status": route_status,
                    "teacher_shadow_mode": request.teacher_shadow_mode}
        raw_root = (request.raw_root or root / "data/raw/posttraining_v1").resolve()
        episode = self.build_episode(request, metric, raw_root).resolve(strict=True)
        try:
            episode.relative_to(raw_root)
        except ValueError as exc:
            raise ValueError("collector episode escaped the shared raw root") from exc
        manifest_path = episode / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("immutable episode manifest missing: {}".format(manifest_path))
        episode_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if episode_manifest.get("status") != "complete":
            raise ValueError("collector episode is not finalized")
        metadata_path = episode / "episode.json"
        if not metadata_path.is_file():
            raise RuntimeError("episode metadata missing after immutable finalize")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        recorded_files = {item["file"] for item in episode_manifest.get("files", [])}
        def has_prefix(prefix):
            return any(name.startswith(prefix) for name in recorded_files)
        facts = {
            "rgb": has_prefix("rgb/") or has_prefix("rgb_sensor_frames/"),
            "ego_state": has_prefix("gt/"),
            "teacher_selected": has_prefix("teacher/"),
            "teacher_shadow_control": bool(metadata.get("capture", {}).get("teacher_shadow_stream")),
            "actor_state": "actor_state_stream_v1.parquet" in recorded_files,
            "traffic_control": "traffic_control_stream_v1.parquet" in recorded_files,
            "student_outputs": has_prefix("student/"),
            "route_geometry": "route_geometry_v1.npz" in recorded_files,
            "forward_sensor_mapping_complete": "model_input_refs_v1.parquet" in recorded_files,
            "world_observer_index": "world_observer_index_v1.parquet" in recorded_files,
        }
        required = tuple(request.required_capabilities)
        missing = [name for name in required if facts.get(name) is not True]
        if missing:
            raise RuntimeError("production file-integrity gate failed; missing={}".format(
                ",".join(missing)))
        with metric.open(encoding="utf-8") as stream:
            rows = sum(bool(line.strip()) for line in stream)
        meta = records[0].get("meta", {}) if records else {}
        game_seconds = meta.get("duration_game")
        wall_seconds = meta.get("duration_system")
        payload = {
            "status": "PASS", "stage": request.profile.name,
            "episode": str(episode), "metric_source": str(metric),
            "capture_mode": ("live_runtime_posthoc_writer" if request.metric_jsonl is None or censored or request.completed_worker_recovery
                             else "offline_metric_reconstruction"),
            "seed_manifest": str(run / "seed_manifest.json"),
            "control_authority": request.controller,
            "route_status": route_status,
            "whole_route_completed": route_status in ("Completed", "Perfect"),
            "formal_score_available": False,
            "formal_score_state": "unavailable_incomplete_route"
            if censored is True else "pending_official_evaluation",
            "early_stop_alignment_manifest": (str(request.recovery_dir / "alignment_manifest_v1.json")
                                         if censored is True else None),
            "teacher_mode": "shadow_only" if request.teacher_shadow_mode == "observe" else "off",
            "teacher_generator": request.profile.teacher_generator,
            "raw_immutable": True, "timeline_rows": rows,
            "simulated_seconds": game_seconds, "wall_seconds": wall_seconds,
            "realtime_factor": (float(game_seconds) / float(wall_seconds)
                                if game_seconds is not None and wall_seconds else None),
            "required_file_facts": {name: facts.get(name) for name in required},
        }
        if worker_exit is not None:
            payload["worker_exit"] = worker_exit
        if request.planning_cache_recovery is not None:
            payload["planning_cache_recovery"] = metadata["runtime"]["planning_cache_recovery"]
            payload["capture_mode"] = "completed_worker_planning_cache_recovery_v1"
            payload["sensor_retention"] = {
                "schema_version": "sensor_retirement_v1", "status": "SKIPPED",
                "reason": "planning-cache recovery has no restored sensor payloads"}
            # Recovery receipts belong to the new immutable episode. Never
            # overwrite a completed worker's original runtime evidence.
            return payload
        (run / "raw_episode.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (run / "LIVE_COLLECTOR_AUDIT.md").write_text(
            "# Live Collector Audit\n\n" + "\n".join(
                "- **{}:** {}".format(key, value) for key, value in payload.items()
            ) + "\n", encoding="utf-8")
        # The immutable raw and scientific run record are complete before this
        # independent storage step. A pruning failure is explicit and retryable
        # via the shared `audit --retire-sensors` command; it does not relabel the
        # controller/evaluator result as a failed collection.
        if request.collect_supervision and (request.metric_jsonl is None or censored or request.completed_worker_recovery):
            try:
                # New layout: runtime/ and results/ are siblings owned by
                # one experiment. Never retire sensor images from a different run.
                if run.name != "runtime" or result_dir != run.parent / "results":
                    raise ValueError("sensor stream must belong to this experiment's results/ sibling")
                from .sensor_retention import retire_sensor_payloads
                retention = retire_sensor_payloads(episode, result_dir / "sensor_stream_v1")
            except Exception as exc:
                retention = {"schema_version": "sensor_retirement_v1", "status": "FAIL",
                             "episode": str(episode),
                             "sensor_stream": str(result_dir / "sensor_stream_v1"),
                             "error": "{}: {}".format(type(exc).__name__, exc),
                             "retry": "scripts/onsite.sh audit --retire-sensors --episode <raw_episode> --sensor-stream <sensor_stream> --output <report>"}
        elif not request.collect_supervision:
            retention = {"schema_version": "sensor_retirement_v1", "status": "SKIPPED",
                         "reason": "official supervision capture disabled; sensor retirement is not applicable"}
        else:
            retention = {"schema_version": "sensor_retirement_v1", "status": "SKIPPED",
                         "reason": "offline metric reconstruction never retires external sensor images"}
        payload["sensor_retention"] = retention
        with (run / "LIVE_COLLECTOR_AUDIT.md").open("a", encoding="utf-8") as stream:
            stream.write("- **sensor_retention_status:** {}\n".format(retention["status"]))
        (run / "sensor_retention.json").write_text(
            json.dumps(retention, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (run / "raw_episode.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return payload
