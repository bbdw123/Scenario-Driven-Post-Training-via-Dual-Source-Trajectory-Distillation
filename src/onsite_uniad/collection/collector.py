"""UniAD worker and metric adapters for the shared closed-loop collector."""
from __future__ import annotations

from pathlib import Path
import json

from src.onsite_common.data_contract.raw.map_assets import require_official_map_name, require_route_map_asset
from src.onsite_common.collection.base import CollectionRequest
from src.onsite_common.collection.closed_loop import ClosedLoopCollector, WorkerInvocation
from src.onsite_common.teacher.versions import resolve_teacher
from .metric_adapter import build


class UniADCollector(ClosedLoopCollector):
    """Run official UniAD control with optional read-only shadow of the selected Teacher version."""

    def worker_invocation(self, request: CollectionRequest,
                          result_dir: Path) -> WorkerInvocation:
        if request.controller != "uniad":
            raise ValueError("UniADCollector requires controller=uniad")
        if any(value is None for value in (request.port, request.tm_port, request.map_override)):
            raise ValueError("live collection requires port, tm_port and map_override")
        require_official_map_name(request.map_override)
        require_route_map_asset(Path(request.root), request.map_override,
                                require_official_map_name(request.map_override), request.route_id)
        if request.route_xml is None:
            raise ValueError("live collection requires an explicit route XML")
        if request.teacher_shadow_mode not in ("off", "observe"):
            raise ValueError("teacher_shadow_mode must be off or observe")
        if request.takeover_mode not in ("off", "teacher_2s"):
            raise ValueError("takeover_mode must be off or teacher_2s")
        if request.takeover_mode == "teacher_2s" and request.teacher_shadow_mode != "observe":
            raise ValueError("takeover mode requires shadow observation mode")
        if request.runner_variant not in ("amp_mixed", "original_fp32", "optimized_tf32"):
            raise ValueError("unknown UniAD runner variant")
        if request.checkpoint_path is None or not Path(request.checkpoint_path).is_file():
            raise FileNotFoundError("resolved UniAD checkpoint is missing")
        root = Path(request.root).resolve()
        run = Path(request.output_dir).resolve()
        worker = root / "src/onsite_uniad/runtime/worker/closed_loop.sh"
        if not worker.is_file():
            raise FileNotFoundError(worker)
        teacher_spec = (resolve_teacher(request.profile.teacher_generator, root=root)
                        if request.teacher_shadow_mode == "observe" else None)
        if teacher_spec is not None and teacher_spec.scorer_namespace == "competition_v1":
            raise ValueError("Teacher scorer cannot use the official score namespace")
        supervision = request.profile.config["collector"]["supervision"]
        if request.collect_data and request.collect_supervision:
            if not supervision["enabled"]:
                raise ValueError("official supervision was requested but disabled in the profile")
            from src.onsite_common.collection.supervision.sources import verify_sources
            verify_sources(root)
            if request.profile.sensor_capture_hz != supervision["depth_hz"]:
                raise ValueError("supervision depth must match consumed RGB cadence")
        env = {
            "ONSITE_SUPERVISION_CONFIG": json.dumps({**supervision, "min_free_bytes": request.profile.config["disk_watermark"]["min_free_bytes"]}
                                                       if request.collect_data and request.collect_supervision
                                                       else {"enabled": False}),
            "WORKER_TIMEOUT_SECONDS": str(request.worker_timeout),
            "CARLA_GPU_RANK": str(request.carla_gpu),
            "UNIAD_VARIANT": request.runner_variant,
            "ONSITE_AGENT_BLOCKED_GAME_SECONDS": (
                str(request.agent_blocked_game_seconds)
                if request.agent_blocked_game_seconds is not None else ""),
            "ONSITE_AGENT_BLOCKED_RULE_KIND": request.agent_blocked_rule_kind or "",
            "ONSITE_AGENT_BLOCKED_MIN_SPEED_MPS": (
                str(request.agent_blocked_min_speed_mps)
                if request.agent_blocked_min_speed_mps is not None else ""),
            "UNIAD_CHECKPOINT": str(Path(request.checkpoint_path).resolve()),
            "ONSITE_SEED_MANIFEST": str(run / "seed_manifest.json"),
            "ONSITE_ROUTE_XML": str(Path(request.route_xml).resolve()),
            "ONSITE_TEACHER_SHADOW_MODE": request.teacher_shadow_mode,
            "ONSITE_CAPTURE_TEACHER_CANDIDATES": (
                "1" if request.teacher_shadow_mode == "observe"
                and request.capture_profile == "diagnostic_planner" else "0"),
            "ONSITE_TAKEOVER_MODE": request.takeover_mode,
            "ONSITE_DRIVE_MODE": "shadow" if request.teacher_shadow_mode == "observe" else "uniad",
            "ONSITE_SHADOW_RUNTIME_DIR": str(run),
            "ONSITE_COLLECT_SENSOR": "1" if request.collect_data else "0",
            "ONSITE_CAPTURE_PROFILE": str(request.capture_profile),
            "ONSITE_REQUIRE_WORLD_CAPABILITIES": "1" if request.profile.name == "stage1" and request.collect_data else "0",
            "SENSOR_TAP_HZ": str(request.profile.sensor_capture_hz),
            "ONSITE_HEAVY_CAPTURE_HZ": str(request.profile.heavy_hz),
            "ONSITE_LOG_DIR": str(Path(request.logs_dir).resolve()) if request.logs_dir else str(run / "logs"),
        }
        if teacher_spec is not None:
            env["ONSITE_TEACHER_SHADOW_VERSION"] = teacher_spec.version
            env.update(teacher_spec.environment)
        command = (
            "bash", str(worker), str(root), str(request.port), str(request.tm_port),
            str(request.model_gpu), str(run), str(result_dir),
            str(request.route_id), str(request.map_override),
        )
        return WorkerInvocation(command, env, result_dir / "metric_info_v1.jsonl")

    def build_episode(self, request: CollectionRequest,
                      metric: Path, raw_root: Path) -> Path:
        run = Path(request.output_dir).resolve()
        episode_id = request.episode_id or "stage1_{}_rep{}".format(
            request.route_id, request.repeat)
        if request.teacher_shadow_mode == "observe":
            from src.onsite_common.experiments.seeds import verify_teacher_seed_application
            verify_teacher_seed_application(
                run / "seed_manifest.json", run / "teacher_seed_application.json")
        recovery = Path(request.recovery_dir) if request.recovery_dir is not None else None
        return build(
            metric, raw_root, route_id=request.route_id, episode_id=episode_id,
            collect_supervision=request.collect_supervision,
            planning_cache_recovery=request.planning_cache_recovery,
            supervision_required=bool(request.collect_data and request.collect_supervision
                                      and request.metric_jsonl is None
                                      and recovery is None and not request.completed_worker_recovery),
            capture_mode=("live_runtime_posthoc_writer" if request.metric_jsonl is None or recovery is not None
                          or request.completed_worker_recovery else "offline_metric_reconstruction"), run_dir=run,
            takeover_mode=request.takeover_mode,
            sensor_stream=(Path(request.results_dir) / "sensor_stream_v1")
            if recovery is not None and request.results_dir is not None else None,
            teacher_shadow_stream=((recovery / "shadow_aligned_prefix_v1.jsonl") if recovery is not None
                                   else (run / "{}_shadow_v1.jsonl".format(
                                       request.profile.teacher_generator)))
            if request.teacher_shadow_mode == "observe" else None,
            world_observer_stream=((recovery / "world_aligned_prefix_v1.jsonl") if recovery is not None
                                   else (run / "carla_world_observer_v1.jsonl"))
            if request.teacher_shadow_mode == "observe" and request.collect_data else None,
            event_timeline=Path(request.results_dir) / "event_timeline_v1.jsonl"
            if request.results_dir is not None else None,
            episode_role=request.episode_role,
            terminal_reason=Path(request.results_dir) / "early_stop_reason.json"
            if recovery is not None and request.results_dir is not None else None,
            alignment_manifest=(recovery / "alignment_manifest_v1.json") if recovery is not None else None,
        )
