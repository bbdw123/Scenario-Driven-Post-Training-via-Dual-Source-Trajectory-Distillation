"""Standalone registered Teacher control through the shared lifecycle.

The active Teacher has no standalone raw adapter.
"""
from __future__ import annotations

from pathlib import Path

from src.onsite_common.collection.base import CollectionRequest
from src.onsite_common.collection.closed_loop import ClosedLoopCollector, WorkerInvocation
from src.onsite_common.teacher.versions import resolve_teacher


class TeacherCollector(ClosedLoopCollector):
    def worker_invocation(self, request: CollectionRequest,
                          result_dir: Path) -> WorkerInvocation:
        if request.controller != "teacher" or request.teacher_shadow_mode != "off":
            raise ValueError("TeacherCollector requires standalone Teacher control")
        if any(value is None for value in (request.port, request.tm_port,
                                           request.map_override, request.route_xml)):
            raise ValueError("Teacher control requires route XML, map and both CARLA ports")
        root = Path(request.root).resolve()
        run = Path(request.output_dir).resolve()
        worker = root / "src/onsite_uniad/runtime/worker/closed_loop.sh"
        if not worker.is_file():
            raise FileNotFoundError(worker)
        spec = resolve_teacher(request.profile.teacher_generator, root=root)
        if request.collect_data:
            raise RuntimeError("standalone Teacher raw collection has no adapter")
        environment = {
            "ONSITE_DRIVE_MODE": "teacher",
            "ONSITE_TEACHER_VERSION": spec.version,
            "ONSITE_TEACHER_SHADOW_MODE": "off",
            "ONSITE_COLLECT_SENSOR": "1",  # Always init sensors to avoid CARLA dormancy crash
            "SENSOR_TAP_HZ": str(request.profile.sensor_capture_hz),
            "ONSITE_HEAVY_CAPTURE_HZ": str(request.profile.heavy_hz),
            "ONSITE_SEED_MANIFEST": str(run / "seed_manifest.json"),
            "ONSITE_ROUTE_XML": str(Path(request.route_xml).resolve()),
            "ONSITE_ROUTE_SOURCE_KIND": request.route_source_kind,
            "ONSITE_ROUTE_XML_SHA256": request.route_xml_sha256 or "",
            "ONSITE_LOG_DIR": str(Path(request.logs_dir).resolve()) if request.logs_dir else str(run / "logs"),
            "WORKER_TIMEOUT_SECONDS": str(request.worker_timeout),
            "CARLA_GPU_RANK": str(request.carla_gpu),
            # Enable no-rendering mode for teacher mode to avoid CARLA SIGSEGV
            # when sensors are not used. This skips all graphics rendering.
            "CARLA_NO_RENDERING": "1",
        }
        environment.update(spec.environment)
        command = (
            "bash", str(worker), str(root), str(request.port), str(request.tm_port),
            str(request.model_gpu), str(run), str(result_dir),
            str(request.route_id), str(request.map_override),
        )
        return WorkerInvocation(command, environment, result_dir / "metric_info_v1.jsonl")

    def build_episode(self, request: CollectionRequest,
                      metric: Path, raw_root: Path) -> Path:
        raise RuntimeError("standalone Teacher raw collection has no adapter")
