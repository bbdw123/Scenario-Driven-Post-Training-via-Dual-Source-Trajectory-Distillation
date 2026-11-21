from __future__ import annotations
import hashlib
from io import BytesIO
import json
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import numpy as np
from ..data_contract.raw.episode import finalize_episode, sha256_file
from ..data_contract.raw.map_assets import validate_opendrive_reference
from ..data_contract.raw.map_provenance import data_project_root, require_official_map_reference
from ..data_contract.raw.storage import write_npz_store, write_npz_strict, write_parquet_zstd
from ..teacher.contracts import strict_json_mapping
from .observations.model_inputs import capture_model_inputs
from .observations.teacher_context import write_teacher_context

class EpisodeCollector:
    """Write one immutable posttraining_v1 episode with auditable timing.

    The timeline, world truth and exact consumed sensor references stay at
    runtime/sensor frequency. Teacher NPZ, candidate scores and compact student
    outputs are sampled at heavy_hz; exact consumed JPEG bytes are persisted once
    by capture_model_inputs(). Missing streams are explicit and never synthesized.
    """

    def __init__(self, raw_root: Path, metadata: Mapping[str, Any], *, heavy_hz: Optional[float] = None,
                 runtime_hz: Optional[float] = None, pre_event_seconds: float = 3.0,
                 post_event_seconds: float = 5.0, jpeg_quality: int = 85,
                 planning_cache_recovery: bool = False) -> None:
        self.metadata = dict(metadata)
        self.planning_cache_recovery = planning_cache_recovery
        if planning_cache_recovery and self.metadata.get("runtime", {}).get(
                "planning_cache_recovery", {}).get("schema_version") != "completed_worker_planning_cache_recovery_v1":
            raise ValueError("missing verified planning-cache recovery provenance")
        reference = require_official_map_reference(
            self.metadata, project_root=data_project_root(raw_root))
        validate_opendrive_reference(Path(raw_root), reference)
        runtime = self.metadata.get("runtime", {})
        if not isinstance(runtime, Mapping):
            runtime = {}
        resolved_runtime_hz = float(runtime_hz if runtime_hz is not None
                                    else runtime.get("runtime_frequency", 20.0))
        resolved_heavy_hz = float(heavy_hz if heavy_hz is not None
                                  else runtime.get("capture_frequency", resolved_runtime_hz))
        if resolved_heavy_hz <= 0 or resolved_runtime_hz <= 0 or resolved_heavy_hz > resolved_runtime_hz:
            raise ValueError("invalid capture frequencies")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be 1..100")
        self.raw_root = Path(raw_root)
        self.heavy_period = 1.0 / resolved_heavy_hz
        self.runtime_hz = resolved_runtime_hz
        self.pre_event_seconds = float(pre_event_seconds)
        self.post_event_seconds = float(post_event_seconds)
        self.jpeg_quality = jpeg_quality
        self.episode_id = str(self.metadata["identity"]["episode_id"])
        (self.raw_root / ".collecting").mkdir(parents=True, exist_ok=True)
        self.stage = Path(tempfile.mkdtemp(prefix=self.episode_id + ".", dir=str(self.raw_root / ".collecting")))
        self.timeline = []
        self.events = []
        self._ring = deque()
        self._heavy_frames = {}
        self._last_heavy_time = float("-inf")
        self._event_windows = []
        self._actor_rows = []
        self._traffic_rows = []
        self._world_observer_index_rows = []
        self._actor_observed_frames = 0
        self._traffic_observed_frames = 0
        self._route_geometry = None
        self._teacher_candidates = False
        self._teacher_selected = False
        self._teacher_shadow_rows = []
        self._teacher_candidate_score_rows = []
        self._teacher_candidate_frames = 0
        self._teacher_context_rows = []
        self._model_inputs_evidence = None

    def _teacher_version(self) -> str:
        value = self.metadata.get("teacher", {}).get("teacher_version")
        if not isinstance(value, str) or not value:
            return "unversioned"
        return value

    def _teacher_shadow_filename(self) -> str:
        return "teacher_observation.parquet"

    def capture_model_inputs(self, metric_rows, sensor_records, sensor_root,
                             *, require_complete: bool) -> None:
        self._model_inputs_evidence = capture_model_inputs(
            self.stage, metric_rows, sensor_records, sensor_root,
            require_complete=require_complete)

    def persist_teacher_context(self, step: int, snapshot: Mapping[str, Any],
                                digest: str, *, world_frame: int,
                                timestamp: float) -> None:
        if step not in self._heavy_frames:
            raise ValueError("Teacher scorer context must belong to a heavy frame")
        self._teacher_context_rows.append(write_teacher_context(
            self.stage, step, snapshot, digest,
            world_frame=world_frame, timestamp=timestamp))

    def copy_asset(self, source: Path, relative: str) -> str:
        """Copy a small immutable provenance asset into the staged episode."""
        source = Path(source).resolve()
        target = self.stage / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        if Path(relative).is_absolute() or ".." in Path(relative).parts or target.exists():
            raise ValueError("invalid or duplicate episode asset path: {}".format(relative))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return hashlib.sha256(target.read_bytes()).hexdigest()

    def archive_asset_zstd(self, source: Path, relative: str) -> tuple[str, str]:
        """Preserve exact JSONL bytes as an audited lossless ZSTD archive.

        Return (uncompressed SHA-256, archive SHA-256). A missing codec or
        decompression mismatch is a hard error before episode finalization.
        """
        source = Path(source).resolve()
        target = self.stage / relative
        if (not source.is_file() or source.is_symlink() or
                target.exists() or Path(relative).is_absolute() or
                ".." in Path(relative).parts or not relative.endswith(".zst")):
            raise ValueError("invalid ZSTD provenance asset: {}".format(relative))
        codec = Path("/usr/bin/zstd")
        if not codec.is_file():
            raise FileNotFoundError("required ZSTD codec missing: {}".format(codec))
        target.parent.mkdir(parents=True, exist_ok=True)
        original_sha = sha256_file(source)
        with target.open("xb") as output:
            compressed = subprocess.run(
                [str(codec), "-q", "-3", "-c", str(source)],
                stdout=output, stderr=subprocess.PIPE)
        if compressed.returncode != 0 or target.stat().st_size == 0:
            target.unlink(missing_ok=True)
            raise RuntimeError("ZSTD provenance compression failed: {}".format(source))
        digest = hashlib.sha256()
        decoded = subprocess.Popen([str(codec), "-q", "-d", "-c", str(target)],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert decoded.stdout is not None
        for chunk in iter(lambda: decoded.stdout.read(1024 * 1024), b""):
            digest.update(chunk)
        _, stderr = decoded.communicate()
        if decoded.returncode != 0 or digest.hexdigest() != original_sha:
            target.unlink(missing_ok=True)
            raise RuntimeError("ZSTD provenance decompression/SHA mismatch: {}".format(stderr))
        return original_sha, sha256_file(target)

    @staticmethod
    def _finite_timestamp(frame: Mapping[str, Any]) -> float:
        value = float(frame["carla_elapsed_seconds"])
        if not np.isfinite(value):
            raise ValueError("carla_elapsed_seconds must be finite")
        return value

    def observe(self, frame: Mapping[str, Any], *, images: Mapping[str, np.ndarray],
                privileged_gt: Mapping[str, Any], teacher: Mapping[str, Any] | None,
                event: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
                actor_state: Mapping[str, Any] | None = None,
                traffic_control: Mapping[str, Any] | None = None,
                route_geometry: Mapping[str, Any] | None = None,
                reference_outputs: Mapping[str, Any] | None = None,
                native_student_file: Path | None = None,
                teacher_shadow: Mapping[str, Any] | None = None,
                teacher_candidates: Mapping[str, Any] | None = None) -> None:
        if self.planning_cache_recovery and images:
            raise ValueError("planning-cache recovery cannot claim restored RGB")
        timestamp = self._finite_timestamp(frame)
        step = int(frame["agent_step"])
        if self.timeline and timestamp < float(self.timeline[-1]["carla_elapsed_seconds"]):
            raise ValueError("timeline timestamps must be monotonic")
        if not privileged_gt:
            raise ValueError("privileged_gt is required")
        if teacher is not None and teacher_shadow is not None:
            raise ValueError("formal Teacher target and shadow observation cannot share a frame")
        if teacher is not None and teacher_candidates is not None:
            raise ValueError("formal Teacher target and diagnostic candidates cannot share a frame")
        if teacher_shadow is not None:
            world_frame = frame.get("carla_world_frame", frame.get("world_frame"))
            if (world_frame is None or int(world_frame) != int(teacher_shadow["world_frame"])
                    or step != int(teacher_shadow["agent_step"])
                    or abs(timestamp - float(teacher_shadow["carla_elapsed_seconds"])) > 1e-5):
                raise ValueError("Teacher shadow must match the canonical world frame")
            shadow_row = dict(teacher_shadow)
            self._teacher_shadow_rows.append(shadow_row)
        lightweight = dict(frame)
        lightweight.update({"agent_step": step, "carla_elapsed_seconds": timestamp})
        for key in ("carla_world_frame", "sensor_frame_ids", "model_forward",
                    "heavy_capture_index", "student_prediction_source_step"):
            lightweight.setdefault(key, None)
        self.timeline.append(lightweight)
        self._ring.append(lightweight)
        while self._ring and timestamp - float(self._ring[0]["carla_elapsed_seconds"]) > self.pre_event_seconds:
            self._ring.popleft()
        if actor_state is not None:
            self._actor_observed_frames += 1
            world_frame = frame.get("carla_world_frame")
            if world_frame is None:
                raise ValueError("actor_state requires carla_world_frame")
            self._actor_rows.extend(
                self._flatten_actor_state(step, timestamp, world_frame, actor_state)
            )
        if traffic_control is not None:
            self._traffic_observed_frames += 1
            self._traffic_rows.extend(
                self._flatten_traffic(step, timestamp, frame.get("carla_world_frame"), traffic_control)
            )
        if route_geometry is not None:
            if self._route_geometry is not None:
                raise ValueError("route_geometry may only be supplied once per episode")
            self._route_geometry = dict(route_geometry)
        world_frame = frame.get("carla_world_frame")
        if world_frame is not None:
            if isinstance(world_frame, bool) or not isinstance(world_frame, int) or world_frame < 0:
                raise ValueError("world observer index requires a nonnegative CARLA frame")
            if (self._world_observer_index_rows and world_frame <=
                    self._world_observer_index_rows[-1]["carla_world_frame"]):
                raise ValueError("canonical CARLA world frames must strictly increase")
            actors = actor_state.get("actors") if isinstance(actor_state, Mapping) else None
            lights = traffic_control.get("lights") if isinstance(traffic_control, Mapping) else None
            if actor_state is not None and not isinstance(actors, list):
                raise ValueError("valid actor observation requires an explicit actor list")
            if traffic_control is not None and not isinstance(lights, list):
                raise ValueError("valid traffic observation requires an explicit light list")
            self._world_observer_index_rows.append({
                "carla_world_frame": world_frame, "agent_step": step,
                "carla_elapsed_seconds": timestamp,
                "actor_observation_valid": actor_state is not None,
                # The actor stream includes ego. This count excludes it so zero
                # explicitly means no observed surrounding vehicle/walker.
                "actor_count": (len(actors) - sum(actor.get("is_ego") is True
                                                 for actor in actors)
                                if actors is not None else None),
                "actor_row_count": len(actors) if actors is not None else None,
                "actor_coverage_scope": "all_carla_world_vehicle_walker",
                "actor_coverage_radius_m": None,
                "traffic_observation_valid": traffic_control is not None,
                "traffic_light_count": len(lights) if lights is not None else None,
                "route_observation_valid": self._route_geometry is not None,
            })
        heavy_due = timestamp - self._last_heavy_time + 1e-9 >= self.heavy_period
        if teacher_candidates is not None and not heavy_due:
            raise ValueError("diagnostic candidates require a captured heavy frame")
        if heavy_due:
            if not images and not self.planning_cache_recovery:
                raise ValueError("required heavy RGB payload missing at agent_step={}".format(step))
            self._write_heavy(step, timestamp, frame.get("carla_world_frame"), images,
                              privileged_gt, teacher, reference_outputs, native_student_file,
                              teacher_candidates)
            self._last_heavy_time = timestamp
        event_rows = [] if event is None else ([event] if isinstance(event, Mapping) else list(event))
        for supplied in event_rows:
            if (not isinstance(supplied, Mapping)
                    or not isinstance(supplied.get("event_type"), str)
                    or not supplied["event_type"].strip()):
                raise ValueError("event requires a mapping with nonempty event_type")
            event_row = dict(supplied)
            event_row.update({"agent_step": step, "carla_elapsed_seconds": timestamp,
                              "schema_version": self.metadata["schema"]["posttraining_schema"]})
            self.events.append(event_row)
            self._event_windows.append((timestamp - self.pre_event_seconds,
                                        timestamp + self.post_event_seconds))

    @staticmethod
    def _flatten_actor_state(step: int, timestamp: float, world_frame: Any,
                             state: Mapping[str, Any]) -> list[dict[str, Any]]:
        actors = state.get("actors")
        if not isinstance(actors, list) or not actors:
            raise ValueError("actor_state must contain a nonempty actors list")
        rows = []
        seen = set()
        for actor in actors:
            if not isinstance(actor, Mapping) or "actor_id" not in actor:
                raise ValueError("actor record requires actor_id")
            actor_id = int(actor["actor_id"])
            if actor_id in seen:
                raise ValueError("actor_state contains duplicate actor_id in one frame")
            seen.add(actor_id)
            actor_world = int(actor.get("world_frame", world_frame))
            if actor_world != int(world_frame):
                raise ValueError("actor world_frame differs from canonical frame")
            row = {"world_frame": actor_world, "agent_step": step,
                   "carla_elapsed_seconds": timestamp, "actor_id": actor_id}
            for key in ("type_id", "semantic_class", "road_id", "lane_id",
                        "section_id", "junction_id", "is_ego"):
                if key in actor:
                    row[key] = actor[key]
            for source, prefix in (("location", ""), ("rotation", "rot_"),
                                   ("velocity", "vel_"), ("acceleration", "acc_"),
                                   ("angular_velocity", "ang_")):
                value = actor.get(source)
                if isinstance(value, Mapping):
                    for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
                        if axis in value:
                            row[prefix + axis] = float(value[axis])
            box = actor.get("bounding_box")
            if isinstance(box, Mapping):
                extent = box.get("extent")
                if isinstance(extent, Mapping):
                    for axis in ("x", "y", "z"):
                        if axis in extent:
                            row["bbox_extent_" + axis] = float(extent[axis])
            required = ("type_id", "semantic_class", "x", "y", "z", "vel_x", "vel_y", "vel_z",
                        "bbox_extent_x", "bbox_extent_y", "bbox_extent_z")
            if any(key not in row for key in required):
                raise ValueError("actor record missing Stage-1 required fields")
            if any(not np.isfinite(float(row[key])) for key in required[2:]):
                raise ValueError("actor record contains nonfinite Stage-1 fields")
            rows.append(row)
        return rows

    @staticmethod
    def _flatten_traffic(step: int, timestamp: float, world_frame: Any,
                         state: Mapping[str, Any]) -> list[dict[str, Any]]:
        lights = state.get("lights")
        if lights is None:
            lights = [state]
        if not isinstance(lights, list):
            raise ValueError("traffic_control lights must be a list")
        rows = []
        if not lights:
            # Empty observed world light set is a fact, not a missing observer.
            return [{"world_frame": world_frame, "agent_step": step,
                     "carla_elapsed_seconds": timestamp, "lights_present": False}]
        for light in lights:
            if not isinstance(light, Mapping):
                raise ValueError("traffic light record must be a mapping")
            row = {"world_frame": world_frame, "agent_step": step,
                   "carla_elapsed_seconds": timestamp, "lights_present": True}
            for key in ("traffic_light_id", "state", "affects_ego_available", "affects_ego"):
                if key in light:
                    row[key] = light[key]
            for source, prefix in (("location", ""), ("rotation", "rot_")):
                value = light.get(source)
                if isinstance(value, Mapping):
                    for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
                        if axis in value:
                            row[prefix + axis] = float(value[axis])
            required = ("traffic_light_id", "state", "affects_ego_available")
            if any(key not in row for key in required):
                raise ValueError("traffic light record missing identity/state/availability")
            rows.append(row)
        return rows

    @staticmethod
    def _flatten_numeric_mapping(values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        # Flatten nested numeric GT into NPZ keys; reject object/pickle data.
        arrays: dict[str, np.ndarray] = {}

        def visit(prefix: str, value: Any) -> None:
            if isinstance(value, Mapping):
                for key, child in value.items():
                    visit(prefix + "_" + str(key) if prefix else str(key), child)
                return
            array = np.asarray(value)
            if array.dtype == object:
                raise ValueError("privileged GT {} has forbidden object dtype".format(prefix))
            if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
                raise ValueError("privileged GT {} must be finite numeric data".format(prefix))
            arrays[prefix] = array

        for key, value in values.items():
            visit(str(key), value)
        if not arrays:
            raise ValueError("privileged_gt contains no numeric fields")
        return arrays

    @staticmethod
    def _compact_outputs(outputs: Mapping[str, Any]) -> dict[str, Any]:
        if "planning_trajectory" not in outputs:
            raise ValueError("compact student outputs require planning_trajectory")
        compact = {}
        for key, value in outputs.items():
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            array = np.asarray(value)
            if array.dtype == object:
                raise ValueError("student output {} has forbidden object dtype".format(key))
            if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
                raise ValueError("student output {} must be finite numeric data".format(key))
            compact[str(key)] = array
        trajectory = compact["planning_trajectory"]
        if trajectory.ndim != 2 or trajectory.shape[0] < 2 or trajectory.shape[1] != 2:
            raise ValueError("planning_trajectory must have shape T x 2 with T >= 2")
        return compact

    @staticmethod
    def _candidate_score_payload(
        step: int, timestamp: float, world_frame: Any,
        payload: Mapping[str, Any], *, candidate_set_source: str,
        teacher_id: str, teacher_version: str,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Bind scores to one exact candidate set."""
        if candidate_set_source not in ("diagnostic", "formal"):
            raise ValueError("unknown candidate set source")
        if not isinstance(teacher_id, str) or not teacher_id or not isinstance(teacher_version, str) or not teacher_version:
            raise ValueError("candidate scores require Teacher identity/version")
        if isinstance(world_frame, bool) or not isinstance(world_frame, (int, np.integer)) or world_frame < 0:
            raise ValueError("candidate scores require a nonnegative CARLA world frame")
        candidates = np.asarray(payload["candidate_trajectories"], dtype=np.float32)
        if candidates.ndim != 3 or candidates.shape[0] == 0 or candidates.shape[1] < 2 or candidates.shape[2] < 2:
            raise ValueError("diagnostic candidate trajectories must be nonempty KxTxD")
        if not np.isfinite(candidates).all():
            raise ValueError("diagnostic candidate trajectories must be finite")
        ids = payload.get("candidate_ids")
        records = payload.get("candidate_score_records")
        if isinstance(ids, np.ndarray):
            ids = ids.tolist()
        if (not isinstance(ids, (list, tuple)) or not isinstance(records, (list, tuple))
                or len(ids) != len(candidates) or len(records) != len(candidates)
                or any((isinstance(value, bool) or not isinstance(value, (str, int))
                        or not str(value).strip()) for value in ids)
                or len({str(value) for value in ids}) != len(ids)):
            raise ValueError("candidate IDs and score records must match candidate trajectory order")
        audit = payload.get("candidate_score_audit")
        if not isinstance(audit, Mapping):
            raise ValueError("candidate_score_audit is required")
        if (audit.get("world_frame") != int(world_frame) or audit.get("agent_step") != step
                or not isinstance(audit.get("carla_elapsed_seconds"), (int, float))
                or not np.isfinite(audit["carla_elapsed_seconds"])
                or abs(float(audit["carla_elapsed_seconds"]) - timestamp) > 1e-5):
            raise ValueError("candidate score audit frame/step/time mismatch")
        generator = audit.get("generator_version")
        if not isinstance(generator, str) or not generator.strip():
            raise ValueError("candidate score audit requires generator_version")
        digest = audit.get("input_context_sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("candidate score audit requires lowercase input_context_sha256")
        shared_digest = audit.get("scoring_context_sha256")
        if (shared_digest is not None
                and (not isinstance(shared_digest, str) or len(shared_digest) != 64
                     or any(char not in "0123456789abcdef" for char in shared_digest))):
            raise ValueError("candidate scorer context requires lowercase SHA-256")
        if "proposal_config_sha256" not in audit:
            raise ValueError("candidate score audit requires explicit proposal_config_sha256 or null")
        config_digest = audit["proposal_config_sha256"]
        scorer_digest = audit.get("scorer_config_sha256")
        if scorer_digest is not None and (
                not isinstance(scorer_digest, str) or len(scorer_digest) != 64
                or any(char not in "0123456789abcdef" for char in scorer_digest)):
            raise ValueError("candidate scorer_config_sha256 must be lowercase SHA-256")
        if (config_digest is not None and
                (not isinstance(config_digest, str) or len(config_digest) != 64
                 or any(char not in "0123456789abcdef" for char in config_digest))):
            raise ValueError("candidate score audit proposal_config_sha256 must be SHA-256 or null")
        seed = audit.get("candidate_seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise ValueError("candidate score audit candidate_seed must be a nonnegative integer or null")
        optional_scores = payload.get("candidate_scores")
        if optional_scores is not None:
            optional_scores = np.asarray(optional_scores, dtype=np.float32)
            if optional_scores.shape != (len(candidates),):
                raise ValueError("candidate_scores shape differs from candidate trajectories")
        rows = []
        namespace = version = None
        for index, (candidate_id, record) in enumerate(zip(ids, records)):
            if not isinstance(record, Mapping) or str(record.get("proposal_id")) != str(candidate_id):
                raise ValueError("candidate score record order/ID mismatch")
            valid = record.get("valid")
            if not isinstance(valid, bool):
                raise ValueError("candidate score valid must be boolean")
            row_namespace, row_version = record.get("scorer_namespace"), record.get("scorer_version")
            if (not isinstance(row_namespace, str) or not row_namespace.strip()
                    or row_namespace == "competition_v1"
                    or not isinstance(row_version, str) or not row_version.strip()):
                raise ValueError("candidate scorer requires a non-official namespace and version")
            if namespace is None:
                namespace, version = row_namespace, row_version
            elif (row_namespace, row_version) != (namespace, version):
                raise ValueError("candidate score records must share scorer namespace/version")
            total = record.get("total_score")
            rejection = record.get("hard_rejection_reason")
            if valid:
                if (isinstance(total, bool) or not isinstance(total, (int, float, np.number))
                        or not np.isfinite(total) or rejection is not None):
                    raise ValueError("valid candidate requires finite total and no rejection reason")
                total = float(total)
            elif total is not None or not isinstance(rejection, str) or not rejection.strip():
                raise ValueError("rejected candidate requires null total and explicit reason")
            if optional_scores is not None:
                stored_score = float(optional_scores[index])
                if valid and not np.isclose(stored_score, total, atol=1e-4, rtol=1e-5):
                    raise ValueError("candidate_scores disagree with score records")
                if not valid and not np.isnan(stored_score):
                    raise ValueError("rejected candidate_score must be NaN")
            components = record.get("component_scores")
            if (not isinstance(components, Mapping) or
                    any(not isinstance(name, str) or not name.strip() or isinstance(value, bool)
                        or not isinstance(value, (int, float, np.number)) or not np.isfinite(value)
                        for name, value in components.items())):
                raise ValueError("candidate component_scores must be finite numeric mapping")
            diagnostics = strict_json_mapping(
                record.get("diagnostics"), label="candidate diagnostics")
            rows.append({
                "world_frame": int(world_frame), "agent_step": step,
                "carla_elapsed_seconds": timestamp, "candidate_order_index": index,
                "candidate_id": str(candidate_id),
                "candidate_set_source": candidate_set_source,
                "teacher_id": teacher_id, "teacher_version": teacher_version,
                "trajectory_sha256": hashlib.sha256(np.ascontiguousarray(candidates[index]).tobytes()).hexdigest(),
                "score_total": total, "score_valid": valid,
                "component_scores_json": json.dumps(dict(components), sort_keys=True, separators=(",", ":")),
                "diagnostics_json": json.dumps(
                    diagnostics, sort_keys=True, separators=(",", ":"), allow_nan=False),
                "hard_rejection_reason": rejection,
                "scorer_namespace": namespace, "scorer_version": version,
                "evaluator_namespace": namespace, "generator_version": generator,
                "input_context_sha256": digest,
                "scoring_context_sha256": audit.get("scoring_context_sha256"),
                "score_safety": components.get("safety"),
                "score_comfort": components.get("comfort"),
                "score_rule": components.get("compliance"),
                "score_efficiency": components.get("efficiency"),
                "proposal_config_sha256": config_digest,
                "scorer_config_sha256": scorer_digest,
                "candidate_seed": seed,
            })
        return candidates, rows

    def _write_heavy(self, step: int, timestamp: float, world_frame: Any,
                     images: Mapping[str, np.ndarray],
                     privileged_gt: Mapping[str, Any],
                     teacher: Mapping[str, Any] | None,
                     reference_outputs: Mapping[str, Any] | None,
                     native_student_file: Path | None,
                     teacher_candidates: Mapping[str, Any] | None) -> None:
        candidate_arrays, candidate_rows = (None, [])
        teacher_identity = self.metadata.get("teacher", {})
        if teacher_candidates is not None:
            generator_identity = teacher_candidates.get("candidate_score_audit", {}).get("generator_version")
            if not isinstance(generator_identity, str) or not generator_identity:
                raise ValueError("diagnostic candidate set requires generator identity")
            candidate_arrays, candidate_rows = self._candidate_score_payload(
                step, timestamp, world_frame, teacher_candidates,
                candidate_set_source="diagnostic",
                teacher_id=generator_identity.split(":", 1)[0],
                teacher_version=generator_identity)
        from PIL import Image
        frame_dir = self.stage / "rgb" / ("%08d" % step)
        if images:
            frame_dir.mkdir(parents=True)
        for camera, array in sorted(images.items()):
            if isinstance(array, bytes):
                from PIL import Image as PILImage
                with PILImage.open(BytesIO(array)) as encoded:
                    if encoded.format != "JPEG" or min(encoded.size) < 64:
                        raise ValueError("stored sensor JPEG has invalid format/resolution")
                    encoded.verify()
                (frame_dir / (camera + ".jpg")).write_bytes(array)
                continue
            image = np.asarray(array)
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError("RGB image must be uint8 HxWx3: " + camera)
            Image.fromarray(image).save(frame_dir / (camera + ".jpg"),
                                        format="JPEG", quality=self.jpeg_quality)
        (self.stage / "gt").mkdir(exist_ok=True)
        privileged_arrays = self._flatten_numeric_mapping(privileged_gt)
        write_npz_strict(self.stage / "gt" / ("%08d.npz" % step), privileged_arrays)
        teacher_file = None
        if teacher is not None and teacher.get("formal_multimodal") is True:
            candidates = np.asarray(teacher.get("candidate_trajectories"), dtype=np.float32)
            times = np.asarray(teacher.get("candidate_time_offsets_s"), dtype=np.float32)
            mask = np.asarray(teacher.get("trajectory_valid_mask"))
            ids = np.asarray(teacher.get("candidate_ids"))
            if (candidates.ndim != 3 or not 6 <= candidates.shape[0] <= 12
                    or candidates.shape[2] != 2 or candidates.shape[1] < 2
                    or times.shape != (candidates.shape[1],)
                    or mask.shape != candidates.shape[:2]
                    or mask.dtype.kind not in "biu" or not np.all(mask.sum(axis=1) >= 2)
                    or not np.isin(mask, [0, 1]).all()
                    or ids.shape != (candidates.shape[0],)
                    or ids.dtype.kind not in "iu"
                    or np.any(ids < 0) or np.any(ids > np.iinfo(np.int32).max)
                    or len(np.unique(ids)) != len(ids)
                    or not np.isfinite(candidates).all()
                    or not np.isfinite(times).all()
                    or abs(float(times[0])) > 1e-6
                    or abs(float(times[-1]) - 3.0) > 1e-6
                    or not np.all(np.diff(times) > 0)):
                raise ValueError("formal multimodal Teacher candidate/time/mask/ID contract invalid")
            arrays = {
                "candidate_trajectories": candidates,
                "candidate_time_offsets_s": times,
                "trajectory_valid_mask": mask.astype(np.uint8),
                "candidate_ids": ids.astype(np.int32),
            }
            selected = teacher.get("selected_index")
            if selected is not None:
                if (isinstance(selected, bool) or not isinstance(selected, (int, np.integer))
                        or not 0 <= int(selected) < len(candidates)
                        or not np.all(mask[int(selected)])):
                    raise ValueError("selected Teacher index must name a valid candidate")
                arrays["selected_index"] = np.asarray(int(selected), dtype=np.int32)
                self._teacher_selected = True
            self._teacher_candidates = True
            (self.stage / "teacher").mkdir(exist_ok=True)
            formal_path = self.stage / "teacher" / ("%08d.npz" % step)
            write_npz_strict(formal_path, arrays)
            teacher_file = "teacher/%08d.npz" % step
            if "candidate_score_records" not in teacher or "candidate_score_audit" not in teacher:
                raise ValueError("formal multimodal Teacher requires paired candidate scores")
            _, formal_rows = self._candidate_score_payload(
                step, timestamp, world_frame, teacher,
                candidate_set_source="formal",
                teacher_id=teacher_identity["teacher_version"],
                teacher_version=teacher_identity["teacher_version"])
            if any(row["candidate_id"] != str(ids[index])
                   for index, row in enumerate(formal_rows)):
                raise ValueError("formal Teacher score IDs differ from stored NPZ order")
            candidate_set_digest = sha256_file(formal_path)
            for row in formal_rows:
                row["candidate_set_sha256"] = candidate_set_digest
            self._teacher_candidate_score_rows.extend(formal_rows)
            self._teacher_candidate_frames += 1
        elif teacher is not None:
            self._teacher_selected = True
            if "candidate_trajectories" in teacher:
                self._teacher_candidates = True
            trajectory = np.asarray(teacher["trajectory"], dtype=np.float32)
            scores = np.asarray(teacher["scores"], dtype=np.float32)
            if (trajectory.ndim != 2 or trajectory.shape[0] < 2 or trajectory.shape[1] != 2
                    or scores.ndim != 1 or scores.size == 0):
                raise ValueError("formal Teacher trajectory/scores have invalid shape")
            arrays = {
                "trajectory": trajectory,
                "scores": scores,
            }
            if "candidate_trajectories" in teacher:
                candidates = np.asarray(teacher["candidate_trajectories"], dtype=np.float32)
                candidate_scores = np.asarray(teacher["candidate_scores"], dtype=np.float32)
                selected_index = int(teacher["selected_index"])
                if (candidates.ndim != 3 or candidates.shape[0] == 0
                        or candidates.shape[1:] != trajectory.shape
                        or candidate_scores.shape != (len(candidates),)
                        or selected_index < 0 or selected_index >= len(candidates)):
                    raise ValueError("formal Teacher candidate arrays are not aligned")
                arrays.update({"candidate_trajectories": candidates,
                               "candidate_scores": candidate_scores,
                               "selected_index": np.asarray(selected_index, dtype=np.int64)})
                if "score_margin" in teacher:
                    arrays["score_margin"] = np.asarray(teacher["score_margin"], dtype=np.float32)
            (self.stage / "teacher").mkdir(exist_ok=True)
            write_npz_strict(self.stage / "teacher" / ("%08d.npz" % step), arrays)
            teacher_file = "teacher/%08d.npz" % step
        if candidate_arrays is not None:
            (self.stage / "teacher_candidates").mkdir(exist_ok=True)
            diagnostic_path = self.stage / "teacher_candidates" / ("%08d.npz" % step)
            write_npz_strict(diagnostic_path, {"candidate_trajectories": candidate_arrays})
            candidate_set_digest = sha256_file(diagnostic_path)
            for row in candidate_rows:
                row["candidate_set_sha256"] = candidate_set_digest
            self._teacher_candidate_score_rows.extend(candidate_rows)
            self._teacher_candidate_frames += 1
        student_file = None
        if native_student_file is not None:
            source = Path(native_student_file).resolve()
            if not source.is_file() or source.is_symlink():
                raise FileNotFoundError(source)
            native_arrays = {}
            with np.load(source, allow_pickle=False) as source_npz:
                for key in source_npz.files:
                    value = np.asarray(source_npz[key])
                    if value.dtype == object or value.dtype.kind not in "biuf":
                        raise ValueError("native student output {} must be finite numeric data".format(key))
                    if value.dtype.kind == "f" and not np.isfinite(value).all():
                        raise ValueError("native student output {} contains nonfinite values".format(key))
                    native_arrays[str(key)] = value
            if reference_outputs is None or "planning_trajectory" not in reference_outputs:
                raise ValueError("native student file requires the canonical planning trajectory")
            native_arrays.update(self._compact_outputs(reference_outputs))
            (self.stage / "student").mkdir(exist_ok=True)
            write_npz_store(self.stage / "student" / ("%08d.npz" % step), native_arrays)
            student_file = "student/%08d.npz" % step
        elif reference_outputs is not None:
            compact = self._compact_outputs(reference_outputs)
            (self.stage / "student").mkdir(exist_ok=True)
            write_npz_strict(self.stage / "student" / ("%08d.npz" % step), compact)
            student_file = "student/%08d.npz" % step
        self._heavy_frames[step] = {
            "agent_step": step, "carla_elapsed_seconds": timestamp,
            "rgb_dir": str(frame_dir.relative_to(self.stage)) if images else None,
            "privileged_gt_file": "gt/%08d.npz" % step,
            "teacher_file": teacher_file,
            "student_file": student_file,
        }

    def _write_route_geometry(self) -> bool:
        if self._route_geometry is None:
            return False
        required = ("waypoint_xyz", "waypoint_yaw", "road_id", "lane_id", "command")
        if any(key not in self._route_geometry for key in required):
            raise ValueError("route geometry requires {}".format(", ".join(required)))
        arrays = {key: np.asarray(self._route_geometry[key]) for key in required}
        xyz = arrays["waypoint_xyz"]
        if xyz.ndim != 2 or xyz.shape[0] < 2 or xyz.shape[1] != 3:
            raise ValueError("route waypoint_xyz must have shape N x 3 with N >= 2")
        count = xyz.shape[0]
        if any(arrays[key].ndim != 1 or len(arrays[key]) != count for key in required[1:]):
            raise ValueError("route geometry arrays must share waypoint length N")
        write_npz_strict(self.stage / "route_geometry_v1.npz", self._route_geometry)
        return True

    def finalize(self) -> Path:
        reference = require_official_map_reference(
            self.metadata, project_root=data_project_root(self.raw_root))
        validate_opendrive_reference(self.raw_root, reference)
        if not self.timeline:
            raise ValueError("cannot finalize empty episode")
        score_rows = self._teacher_candidate_score_rows
        if score_rows:
            identities = {(row["scorer_namespace"], row["scorer_version"])
                          for row in score_rows}
            if len(identities) != 1:
                raise ValueError("episode score tables contain mixed scorer identities")
        if self._teacher_candidate_score_rows:
            sources = {row["candidate_set_source"]
                       for row in self._teacher_candidate_score_rows}
            if len(sources) != 1:
                raise ValueError("one episode cannot mix formal and diagnostic candidate sets")
            if sources == {"formal"} and not self._teacher_candidates:
                raise ValueError("formal candidate scores require formal Teacher NPZ")
            for step in {row["agent_step"] for row in self._teacher_candidate_score_rows}:
                rows = [row for row in self._teacher_candidate_score_rows
                        if row["agent_step"] == step]
                candidate_dir = ("teacher" if rows[0]["candidate_set_source"] == "formal"
                                 else "teacher_candidates")
                path = self.stage / candidate_dir / ("%08d.npz" % step)
                if not path.is_file():
                    raise ValueError("candidate score table references missing candidate NPZ")
                digest = sha256_file(path)
                if any(row["candidate_set_sha256"] != digest for row in rows):
                    raise ValueError("candidate score table set SHA differs from stored NPZ")
                with np.load(path, allow_pickle=False) as arrays:
                    candidates = arrays["candidate_trajectories"]
                    ids = (arrays["candidate_ids"] if candidate_dir == "teacher"
                           else None)
                if len(rows) != len(candidates) or [row["candidate_order_index"] for row in rows] != list(range(len(candidates))):
                    raise ValueError("candidate score row count/order differs from NPZ")
                for index, row in enumerate(rows):
                    candidate_digest = hashlib.sha256(np.ascontiguousarray(candidates[index]).tobytes()).hexdigest()
                    if row["trajectory_sha256"] != candidate_digest:
                        raise ValueError("candidate score row trajectory SHA differs from NPZ")
                    if ids is not None and row["candidate_id"] != str(ids[index]):
                        raise ValueError("formal candidate score ID differs from NPZ")
        write_parquet_zstd(self.timeline, self.stage / "timeline.parquet")
        write_parquet_zstd(self.events or [{
            "agent_step": -1, "carla_elapsed_seconds": -1.0,
            "event_type": "none", "schema_version": self.metadata["schema"]["posttraining_schema"]
        }], self.stage / "events.parquet")
        if self._actor_rows:
            write_parquet_zstd(self._actor_rows, self.stage / "actor_state_stream_v1.parquet")
        if self._traffic_rows:
            write_parquet_zstd(self._traffic_rows, self.stage / "traffic_control_stream_v1.parquet")
        if self._world_observer_index_rows:
            if (len(self._world_observer_index_rows) != len(self.timeline)
                    or [row["agent_step"] for row in self._world_observer_index_rows] !=
                    [row["agent_step"] for row in self.timeline]):
                raise ValueError("world observer index is missing canonical timeline frames")
            write_parquet_zstd(self._world_observer_index_rows,
                               self.stage / "world_observer_index_v1.parquet")
        if self._teacher_candidate_score_rows:
            write_parquet_zstd(self._teacher_candidate_score_rows,
                               self.stage / "teacher_candidate_scores_v1.parquet")
        if self._teacher_context_rows:
            write_parquet_zstd(self._teacher_context_rows,
                               self.stage / "teacher_context_index_v1.parquet")
        if self._teacher_shadow_rows:
            if len(self._teacher_shadow_rows) != len(self.timeline):
                raise ValueError("Teacher shadow is missing canonical world frames")
            write_parquet_zstd(self._teacher_shadow_rows,
                               self.stage / self._teacher_shadow_filename())
        self._write_route_geometry()
        self.metadata.setdefault("capture", {}).update({
            "runtime_hz": self.runtime_hz, "heavy_hz": 1.0 / self.heavy_period,
            "jpeg_quality": self.jpeg_quality,
            "timeline_timebase": "carla_elapsed_seconds",
            "actor_stream": "actor_state_stream_v1.parquet" if self._actor_rows else None,
            "traffic_stream": "traffic_control_stream_v1.parquet" if self._traffic_rows else None,
            "world_observer_index": ("world_observer_index_v1.parquet" if self._world_observer_index_rows else None),
            "teacher_shadow_stream": self._teacher_shadow_filename() if self._teacher_shadow_rows else None,
            "teacher_candidate_score_stream": ("teacher_candidate_scores_v1.parquet" if self._teacher_candidate_score_rows else None),
            "teacher_candidate_frames": self._teacher_candidate_frames,
            "model_input_refs_stream": ("model_input_refs_v1.parquet" if self._model_inputs_evidence else None),
            "model_input_evidence": self._model_inputs_evidence,
            "teacher_context_index": ("teacher_context_index_v1.parquet" if self._teacher_context_rows else None),
        })
        (self.stage / "episode.json").write_text(
            json.dumps(self.metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        target = finalize_episode(self.stage, self.raw_root)
        self.stage = target
        return target

    def abort(self) -> None:
        if self.stage.exists() and self.stage.parent.name == ".collecting":
            shutil.rmtree(self.stage)
