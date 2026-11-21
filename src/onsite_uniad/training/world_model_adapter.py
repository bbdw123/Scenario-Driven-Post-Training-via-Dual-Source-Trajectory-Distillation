"""UniAD planning-tail adapter for World-on-Rails M2 training.

Only cached ``planning_attn_256 -> reg_branch`` is evaluated here.  A fixed
controller turns each complete six-point candidate into controls, then the
existing no-render CARLA backend supplies the real multi-step transition.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn

from src.onsite_common.experiments.seeds import read_seed_manifest
from src.onsite_common.data_contract.raw.map_assets import (
    canonical_map_asset, require_official_map_name, require_official_opendrive_pin,
)
from src.onsite_common.runtime.route_input import (
    OFFICIAL_B_XML, validate_selected_route,
)
from src.onsite_common.runtime.world_model import (
    EpisodeReset, MapAssetIdentity, WorkerSpec, WorldBackend,
)
from src.onsite_common.runtime.world_on_rails import (
    RailsCandidate,
    RailsRollout,
    WorldOnRailsEngine,
    bellman_q,
    select_best_rollout,
)
from src.onsite_uniad.collection.trajectory_control import execute_native
from src.onsite_common.teacher.v4.takeover import _local_to_world, _world_to_ego
from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
from src.onsite_common.teacher.v4.control_backend.record import validate_controller_input


# CARLA can expose a tiny signed longitudinal component while a restored ego
# is effectively stationary. Treat only this numerical noise as zero; a real
# reverse velocity remains a hard controller-input error.
_LIVE_SPEED_NOISE_TOLERANCE_MPS = 1e-2
# Complete bank: student, Teacher, three blends and six lateral alternatives.
NATIVE_CANDIDATE_BANK_SIZE = 11


def native_increments_to_trajectory(value: Tensor) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[1] != 12:
        raise ValueError("reg_branch output must have shape [batch, 12]")
    return value.reshape(value.shape[0], 6, 2).cumsum(dim=1)


@dataclass(frozen=True)
class CachedRegressionFrame:
    sample_id: str
    planning_attn_256: Tensor
    teacher_trajectory: Tensor
    reset: EpisodeReset
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id must be non-empty")
        if tuple(self.planning_attn_256.shape) != (256,):
            raise ValueError("planning_attn_256 must have shape [256]")
        if tuple(self.teacher_trajectory.shape) != (6, 2):
            raise ValueError("teacher_trajectory must have shape [6, 2]")


CandidateBuilder = Callable[[Tensor, Tensor], Sequence[RailsCandidate]]
LiveCandidateBuilder = Callable[[Tensor, Tensor, CachedRegressionFrame, WorldBackend], Sequence[RailsCandidate]]
ContinuationProvider = Callable[[Tuple[RailsRollout, ...]], Mapping[str, float]]


def _bound_file(root: Path, value: Any, name: str) -> Path:
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{} must be a non-empty relative path".format(name))
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("{} must stay inside project root".format(name)) from exc
    if path.is_symlink() or not path.is_file():
        raise ValueError("{} must be an ordinary file: {}".format(name, path))
    return path


def _bound_directory(root: Path, value: Any, name: str) -> Path:
    """Resolve a required project-local directory without following a link."""
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{} must be a non-empty relative path".format(name))
    candidate = root / value
    path = candidate.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("{} must stay inside project root".format(name)) from exc
    if candidate.is_symlink() or not path.is_dir():
        raise ValueError("{} must be an ordinary directory: {}".format(name, path))
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_map_identity(value: Mapping[str, Any]) -> MapAssetIdentity:
    """Canonicalize an episode/spec map spelling at the live CARLA boundary.

    Older immutable episodes record the same official asset without the
    Game prefix. CARLA startup requires the complete asset path, so the
    comparison accepts only a spelling that canonical_map_asset proves is one
    of the pinned official assets and returns the canonical identity.
    """
    raw = MapAssetIdentity.from_mapping(value)
    return MapAssetIdentity(canonical_map_asset(raw.asset), raw.opendrive_sha256)


def _digest_field(value: Any, name: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in value)):
        raise ValueError("{} must be a SHA-256 digest".format(name))
    return value.lower()


def validate_world_on_rails_spec(root: Path, spec_path: Path) -> Mapping[str, Any]:
    """Validate one explicit live World-on-Rails run binding.

    This is the only pre-CARLA boundary for the public posttraining entrypoint.
    It resolves no defaults, starts no process, and accepts no cached tensor as a
    world state. A later live runner must consume the returned evidence and build
    candidates through the existing native controller boundary.
    """
    root = Path(root).resolve(strict=True)
    spec_path = _bound_file(root, spec_path, "rails spec")
    try:
        payload = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("invalid World-on-Rails spec JSON") from exc
    if (not isinstance(payload, Mapping)
            or payload.get("schema_version") != "world_on_rails_run_v1"):
        raise ValueError("World-on-Rails spec schema must be world_on_rails_run_v1")

    episode = _bound_directory(root, payload.get("episode"), "episode")
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, Mapping):
        raise ValueError("episode.json must contain an object")
    identity = metadata.get("identity")
    runtime = metadata.get("runtime")
    if not isinstance(identity, Mapping) or not isinstance(runtime, Mapping):
        raise ValueError("episode identity and runtime metadata are required")

    route = payload.get("route")
    if not isinstance(route, Mapping):
        raise ValueError("route binding is required")
    route_id = str(route.get("id", "")).strip()
    if not route_id:
        raise ValueError("route.id is required")
    map_identity = _canonical_map_identity(payload.get("map"))
    require_official_map_name(map_identity.asset)
    require_official_opendrive_pin(
        root, map_identity.asset, map_identity.opendrive_sha256, route_id=route_id)
    if str(identity.get("route_id", route_id)) != route_id:
        raise ValueError("episode route_id differs from rails spec")
    map_reference = runtime.get("map_reference", {})
    if not isinstance(map_reference, Mapping):
        raise ValueError("episode runtime map_reference is invalid")
    runtime_map = runtime.get("map_asset", map_reference.get("map_name"))
    runtime_xodr = runtime.get(
        "opendrive_sha256",
        runtime.get("xodr_sha256", map_reference.get("opendrive_sha256")),
    )
    if runtime_map is not None:
        try:
            runtime_asset = canonical_map_asset(str(runtime_map))
        except ValueError as exc:
            raise ValueError("episode runtime map asset is not an official CARLA asset") from exc
        if runtime_asset != map_identity.asset:
            raise ValueError("episode runtime map asset differs from rails spec")
    if runtime_xodr is not None and str(runtime_xodr).lower() != map_identity.opendrive_sha256:
        raise ValueError("episode runtime OpenDRIVE SHA differs from rails spec")

    route_xml = _bound_file(root, route.get("xml"), "route.xml")
    route_digest = _digest_field(route.get("sha256"), "route.sha256")
    if _digest(route_xml) != route_digest:
        raise ValueError("route XML SHA-256 differs from rails spec")
    official_xml = _bound_file(
        root, route.get("official_xml", str(OFFICIAL_B_XML)), "route.official_xml")
    if official_xml.resolve() != (root / OFFICIAL_B_XML).resolve():
        raise ValueError("route.official_xml must be the pinned official B XML")
    official_digest = _digest_field(
        route.get("official_xml_sha256"), "route.official_xml_sha256")
    if _digest(official_xml) != official_digest:
        raise ValueError("official B XML SHA-256 differs from rails spec")
    validate_selected_route(route_xml, official_xml, route_id, root=root)

    seed_binding = payload.get("seed_manifest")
    if not isinstance(seed_binding, Mapping):
        raise ValueError("seed_manifest binding is required")
    seed_path = _bound_file(root, seed_binding.get("path"), "seed_manifest.path")
    seed_digest = _digest_field(seed_binding.get("sha256"), "seed_manifest.sha256")
    if _digest(seed_path) != seed_digest:
        raise ValueError("seed manifest SHA-256 differs from rails spec")
    declared_seed = runtime.get("seed_manifest_sha256")
    if not isinstance(declared_seed, str) or declared_seed.lower() != seed_digest:
        raise ValueError("episode runtime seed manifest binding differs from rails spec")
    repeat = metadata.get("run_identity", {}).get("repeat")
    read_seed_manifest(seed_path, route_id=route_id, repeat=repeat)

    runtime_tuple = _bound_file(root, payload.get("runtime_tuple"), "runtime_tuple")
    tuple_data = json.loads(runtime_tuple.read_text(encoding="utf-8"))
    if (tuple_data.get("schema_version") != "headless_runtime_tuple_v1"
            or tuple_data.get("root") != str(root)
            or tuple_data.get("no_rendering_requested") is not True
            or "-no-rendering" not in tuple_data.get("headless_flags", ())):
        raise ValueError("runtime tuple does not prove the required no-rendering runtime")
    workers = payload.get("workers")
    if not isinstance(workers, Sequence) or isinstance(workers, (str, bytes)) or not workers:
        raise ValueError("workers must be a non-empty sequence")
    if len(workers) > 2:
        raise ValueError("World-on-Rails supports at most two workers")
    worker_specs = []
    for item in workers:
        if not isinstance(item, Mapping):
            raise ValueError("worker binding must be an object")
        worker_specs.append(WorkerSpec(
            worker_id=str(item.get("worker_id", "")),
            rpc_port=int(item.get("rpc_port")),
            traffic_manager_port=int(item.get("traffic_manager_port")),
            display=str(item.get("display", "")),
            carla_gpu=int(item.get("carla_gpu", 0)),
            model_gpu=int(item.get("model_gpu", 0)),
        ))
    if len({item.worker_id for item in worker_specs}) != len(worker_specs):
        raise ValueError("worker IDs must be unique")
    if len({item.rpc_port for item in worker_specs}) != len(worker_specs):
        raise ValueError("worker RPC ports must be unique")
    if len({item.traffic_manager_port for item in worker_specs}) != len(worker_specs):
        raise ValueError("worker Traffic Manager ports must be unique")

    frame_ids = payload.get("frame_ids")
    if (not isinstance(frame_ids, Sequence) or isinstance(frame_ids, (str, bytes))
            or not frame_ids):
        raise ValueError("frame_ids must be a non-empty sequence")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0
           for item in frame_ids):
        raise ValueError("frame_ids must contain non-negative integers")
    if len(set(frame_ids)) != len(frame_ids):
        raise ValueError("frame_ids must be unique")
    rollout = payload.get("rollout")
    if not isinstance(rollout, Mapping):
        raise ValueError("rollout binding is required")
    ticks = rollout.get("ticks")
    if isinstance(ticks, bool) or not isinstance(ticks, int) or not 40 <= ticks <= 60:
        raise ValueError("rollout.ticks must be between 40 and 60")
    if float(rollout.get("tick_period_seconds", 0.05)) != 0.05:
        raise ValueError("World-on-Rails requires 20 Hz tick_period_seconds=0.05")
    candidate_source = str(rollout.get("candidate_source", "native_synthetic"))
    if candidate_source not in ("native_synthetic", "teacher_runtime"):
        raise ValueError("unsupported World-on-Rails candidate_source")
    candidate_count = rollout.get("candidate_count")
    if (isinstance(candidate_count, bool) or not isinstance(candidate_count, int)):
        raise ValueError("rollout.candidate_count must be an integer")
    if candidate_source == "native_synthetic" and candidate_count != NATIVE_CANDIDATE_BANK_SIZE:
        raise ValueError(
            "native_synthetic candidate_count must equal the complete native bank size {}"
            .format(NATIVE_CANDIDATE_BANK_SIZE))
    if candidate_source == "teacher_runtime" and not 2 <= candidate_count <= 16:
        raise ValueError("teacher_runtime candidate_count must be a 2..16 upper bound")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for World-on-Rails run-spec validation") from exc
    timeline_frames = [
        int(row["carla_world_frame"])
        for row in pq.read_table(
            episode / "timeline.parquet", columns=["carla_world_frame"]
        ).to_pylist()
    ]
    if not timeline_frames or any(
        right <= left for left, right in zip(timeline_frames, timeline_frames[1:])
    ):
        raise ValueError("timeline frames must be strictly increasing")
    traffic_rows = pq.read_table(
        episode / "traffic_control_stream_v1.parquet",
        columns=["traffic_light_id", "world_frame"],
    ).to_pylist()
    traffic_by_light = {}
    for row in traffic_rows:
        traffic_by_light.setdefault(int(row["traffic_light_id"]), []).append(
            int(row["world_frame"]))
    if not traffic_by_light or any(
        any(right <= left for left, right in zip(frames, frames[1:]))
        for frames in traffic_by_light.values()
    ):
        raise ValueError("traffic-light frames must be strictly increasing")
    gap_fill = payload.get("gap_fill")
    if not isinstance(gap_fill, Mapping):
        raise ValueError(
            "sparse recorded streams require explicit gap_fill provenance")
    if gap_fill.get("mode") != "hold_last_control":
        raise ValueError(
            "gap_fill.mode must be hold_last_control for sparse timeline replay")
    timeline_gaps = [
        right - left - 1
        for left, right in zip(timeline_frames, timeline_frames[1:])
        if right - left > 1
    ]
    max_timeline_gap = max(timeline_gaps, default=0)
    declared_gap = gap_fill.get("max_gap_frames")
    if (isinstance(declared_gap, bool) or not isinstance(declared_gap, int)
            or declared_gap < max_timeline_gap):
        raise ValueError(
            "gap_fill.max_gap_frames does not cover recorded timeline gaps")
    traffic_gaps = []
    for frames in traffic_by_light.values():
        traffic_gaps.extend(
            right - left - 1
            for left, right in zip(frames, frames[1:])
            if right - left > 1
        )
    max_traffic_gap = max(traffic_gaps, default=0)
    traffic_gap_fill = payload.get("traffic_gap_fill")
    if max_traffic_gap:
        if (not isinstance(traffic_gap_fill, Mapping)
                or traffic_gap_fill.get("mode") != "hold_last_state"
                or isinstance(traffic_gap_fill.get("max_gap_frames"), bool)
                or not isinstance(traffic_gap_fill.get("max_gap_frames"), int)
                or traffic_gap_fill["max_gap_frames"] < max_traffic_gap):
            raise ValueError(
                "sparse traffic-light streams require explicit hold_last_state "
                "gap-fill provenance")
        phase_mode = traffic_gap_fill.get("phase_mode")
        if phase_mode != "official_elapsed_time":
            raise ValueError(
                "traffic_gap_fill.phase_mode must be official_elapsed_time")
    else:
        phase_mode = "recorded_contiguous"
    resets = load_recorded_resets(
        episode, map_identity, route_id, frame_ids=tuple(frame_ids),
        seed_manifest=seed_path)
    if {item.frame_id for item in resets} != set(frame_ids):
        raise ValueError("requested frame_ids are not complete actor/light resets")
    return {
        "schema_version": "world_on_rails_run_v1",
        "spec_path": str(spec_path.relative_to(root)),
        "episode": str(episode.relative_to(root)),
        "route_id": route_id,
        "map_identity": {
            "asset": map_identity.asset,
            "opendrive_sha256": map_identity.opendrive_sha256,
        },
        "route_xml": str(route_xml.relative_to(root)),
        "route_xml_sha256": route_digest,
        "official_xml": str(official_xml.relative_to(root)),
        "official_xml_sha256": official_digest,
        "seed_manifest": str(seed_path.relative_to(root)),
        "seed_manifest_sha256": seed_digest,
        "runtime_tuple": str(runtime_tuple.relative_to(root)),
        "workers": [
            {
                "worker_id": item.worker_id,
                "rpc_port": item.rpc_port,
                "traffic_manager_port": item.traffic_manager_port,
                "display": item.display,
                "carla_gpu": item.carla_gpu,
                "model_gpu": item.model_gpu,
            }
            for item in worker_specs
        ],
        "frame_ids": sorted(frame_ids),
        "rollout": {
            "ticks": ticks,
            "tick_period_seconds": 0.05,
            "candidate_count": candidate_count,
            "candidate_source": candidate_source,
        },
        "gap_fill": {
            "mode": "hold_last_control",
            "max_gap_frames": int(declared_gap),
            "recorded_max_gap_frames": max_timeline_gap,
            "gap_count": len(timeline_gaps),
        },
        "traffic_gap_fill": {
            "mode": "hold_last_state" if max_traffic_gap else "recorded_contiguous",
            "phase_mode": phase_mode,
            "recorded_max_gap_frames": max_traffic_gap,
            "gap_count": len(traffic_gaps),
        },
        "reset_count": len(resets),
        "candidate_builder": "native_controller_required",
        "carla_started": False,
        "world_rollout_executed": False,
        "method_scope": "single_window_value_guided_regression",
        "continuation": False,
        "exact_world_on_rails": False, "live_teacher_state_trajectory": candidate_source == "teacher_runtime",
    }


def _seed_binding(
    metadata: Mapping[str, Any],
    route_id: str,
    seed_manifest: Optional[Path],
) -> Tuple[Optional[int], Mapping[str, Any]]:
    runtime = metadata.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("episode runtime metadata is required for seed provenance")
    declared = runtime.get("seed_manifest_sha256")
    if (
        not isinstance(declared, str)
        or len(declared) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in declared)
    ):
        raise ValueError(
            "episode runtime.seed_manifest_sha256 must be a SHA-256 digest"
        )
    declared = declared.lower()
    provenance = runtime.get("seed_provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("episode runtime.seed_provenance must be explicit text")
    bound = seed_manifest is not None
    manifest = None
    if bound:
        path = Path(seed_manifest).resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != declared:
            raise ValueError(
                "pinned seed manifest SHA-256 differs from episode runtime metadata"
            )
        run_identity = metadata.get("run_identity", {})
        if not isinstance(run_identity, Mapping):
            raise ValueError("episode run_identity must be a mapping when present")
        repeat = run_identity.get("repeat")
        if repeat is not None and (
            isinstance(repeat, bool) or not isinstance(repeat, int)
        ):
            raise ValueError("episode run_identity.repeat must be an integer")
        manifest = read_seed_manifest(path, route_id=route_id, repeat=repeat)
    evidence = {
        "source": provenance,
        "seed_manifest_sha256": declared,
        "seed_manifest_bound": bound,
        "traffic_manager_seed_available": manifest is not None,
    }
    return (
        None if manifest is None else int(manifest["traffic_manager_seed"]),
        evidence,
    )


def load_recorded_resets(
    episode: Path,
    map_identity: MapAssetIdentity,
    route_id: str,
    *,
    frame_ids: Optional[Sequence[int]] = None,
    seed_manifest: Optional[Path] = None,
) -> Tuple[EpisodeReset, ...]:
    """Build explicit CARLA reset records from immutable raw streams.

    This loader does not fabricate observations or controls.  It only joins
    the recorded actor/light state at real CARLA world frames, preserves route
    geometry, and derives each light phase elapsed time from the preceding
    recorded state changes.  A production backend must still provide the
    actor population and scenario event callbacks before these resets are
    accepted.
    """
    episode = Path(episode).resolve(strict=True)
    if not isinstance(route_id, str) or not route_id.strip():
        raise ValueError("route_id must be non-empty")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to load recorded reset streams"
        ) from exc
    actor_path = episode / "actor_state_stream_v1.parquet"
    traffic_path = episode / "traffic_control_stream_v1.parquet"
    route_path = episode / "route_geometry_v1.npz"
    meta_path = episode / "episode.json"
    for path in (actor_path, traffic_path, route_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    actors = pq.read_table(actor_path).to_pylist()
    traffic = pq.read_table(traffic_path).to_pylist()
    if not actors:
        raise ValueError("actor state stream is empty")
    if not traffic:
        raise ValueError("traffic control stream is empty")
    actor_by_frame = {}
    frame_time = {}
    for row in actors:
        frame = int(row["world_frame"])
        frame_time.setdefault(frame, float(row["carla_elapsed_seconds"]))
        if abs(frame_time[frame] - float(row["carla_elapsed_seconds"])) > 1e-6:
            raise ValueError("actor frame has inconsistent elapsed time")
        actor_by_frame.setdefault(frame, []).append(row)
    traffic_by_frame = {}
    phase_start = {}
    phase_observable = {}
    last_state = {}
    for row in sorted(
        traffic,
        key=lambda item: (int(item["world_frame"]), int(item["traffic_light_id"])),
    ):
        frame = int(row["world_frame"])
        light_id = int(row["traffic_light_id"])
        state = str(row["state"]).lower()
        now = float(row["carla_elapsed_seconds"])
        recorded_phase_elapsed = row.get("phase_elapsed_seconds")
        recorded_phase_observable = bool(
            row.get("phase_elapsed_observable", False)
        ) and recorded_phase_elapsed is not None
        if light_id not in last_state:
            phase_start[light_id] = now
            phase_observable[light_id] = recorded_phase_observable
            last_state[light_id] = state
        elif last_state[light_id] != state:
            phase_start[light_id] = now
            phase_observable[light_id] = recorded_phase_observable
            last_state[light_id] = state
        phase_elapsed = (
            float(recorded_phase_elapsed)
            if phase_observable[light_id]
            else now - phase_start[light_id]
        )
        traffic_by_frame.setdefault(frame, []).append(
            dict(
                row,
                phase_elapsed_seconds=phase_elapsed,
                phase_elapsed_observable=bool(phase_observable[light_id]),
            )
        )
        frame_time.setdefault(frame, now)
    with __import__("numpy").load(route_path, allow_pickle=False) as archive:
        route_geometry = {
            key: archive[key].tolist()
            for key in ("waypoint_xyz", "waypoint_yaw", "road_id", "lane_id", "command")
            if key in archive
        }
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, Mapping):
        raise ValueError("episode.json must contain an object")
    identity = metadata.get("identity", {})
    if not isinstance(identity, Mapping):
        raise ValueError("episode identity must be a mapping")
    recorded_route = identity.get("route_id")
    if recorded_route is not None and str(recorded_route) != str(route_id):
        raise ValueError("episode route_id differs from requested route")
    seed, seed_provenance = _seed_binding(metadata, str(route_id), seed_manifest)
    source_episode = str(identity.get("episode_id", episode.name))
    selected = sorted(
        actor_by_frame if frame_ids is None else {int(item) for item in frame_ids}
    )
    resets = []
    for frame in selected:
        rows = actor_by_frame.get(frame)
        lights = traffic_by_frame.get(frame)
        if not rows or not lights:
            continue
        if sum(bool(row.get("is_ego")) for row in rows) != 1:
            raise ValueError(
                "frame {} must contain exactly one ego actor".format(frame)
            )
        actor_states = []
        for row in sorted(rows, key=lambda item: int(item["actor_id"])):

            def vector(prefix):
                return {axis: float(row[prefix + axis]) for axis in ("x", "y", "z")}

            actor_states.append(
                {
                    "actor_id": int(row["actor_id"]),
                    "type_id": str(row["type_id"]),
                    "semantic_class": str(row.get("semantic_class", "")),
                    "is_ego": bool(row.get("is_ego")),
                    "location": vector(""),
                    "rotation": {
                        axis: float(row["rot_" + axis])
                        for axis in ("roll", "pitch", "yaw")
                    },
                    "velocity": vector("vel_"),
                    "angular_velocity": (
                        vector("ang_")
                        if all("ang_" + axis in row for axis in ("x", "y", "z"))
                        else {"x": 0.0, "y": 0.0, "z": 0.0}
                    ),
                    "bounding_box": {
                        "extent": {
                            axis: float(row["bbox_extent_" + axis])
                            for axis in ("x", "y", "z")
                        }
                    },
                }
            )
        light_states = []
        for row in sorted(lights, key=lambda item: int(item["traffic_light_id"])):
            light_states.append(
                {
                    "traffic_light_id": int(row["traffic_light_id"]),
                    "state": str(row["state"]).lower(),
                    "phase_elapsed_seconds": float(row["phase_elapsed_seconds"]),
                    "phase_elapsed_observable": bool(
                        row.get("phase_elapsed_observable", False)
                    ),
                    "location": {axis: float(row[axis]) for axis in ("x", "y", "z")},
                    "rotation": {
                        axis: float(row["rot_" + axis])
                        for axis in ("roll", "pitch", "yaw")
                    },
                    "affects_ego_available": bool(
                        row.get("affects_ego_available", False)
                    ),
                    "affects_ego": (
                        None
                        if row.get("affects_ego") is None
                        else bool(row.get("affects_ego"))
                    ),
                }
            )
        resets.append(
            EpisodeReset(
                episode_id=source_episode,
                map_identity=map_identity,
                frame_id=frame,
                world_state={
                    "world_frame": frame,
                    "carla_elapsed_seconds": float(frame_time[frame]),
                    "traffic_control": {"world_frame": frame, "lights": light_states},
                    "route_geometry": route_geometry,
                    "seed_provenance": seed_provenance,
                },
                actor_states=tuple(actor_states),
                route_id=str(route_id),
                # A raw episode records only the manifest digest.  The TM seed is
                # populated exclusively when the caller pins that exact manifest.
                seed=seed,
            )
        )
    if not resets:
        raise ValueError("no complete actor/light reset frames in {}".format(episode))
    return tuple(resets)


@dataclass(frozen=True)
class WorldOnRailsEvaluation:
    predictions: Tensor
    teacher_targets: Tensor
    candidate_targets: Tensor
    best_targets: Tensor
    best_indices: Tuple[int, ...]
    q_values: Tensor
    rollouts: Tuple[Tuple[RailsRollout, ...], ...]
    namespace: str = "world_on_rails_v1"

    def __post_init__(self) -> None:
        if self.namespace != "world_on_rails_v1":
            raise ValueError("World-on-Rails namespace is fixed")
        if tuple(self.predictions.shape) != tuple(self.teacher_targets.shape):
            raise ValueError("prediction/teacher shape mismatch")
        if self.predictions.ndim != 3 or tuple(self.predictions.shape[1:]) != (6, 2):
            raise ValueError("predictions must be [batch, 6, 2]")
        if self.candidate_targets.ndim != 4 or tuple(
            self.candidate_targets.shape[2:]
        ) != (6, 2):
            raise ValueError("candidate_targets must be [batch, candidates, 6, 2]")
        if tuple(self.best_targets.shape) != tuple(self.predictions.shape):
            raise ValueError("best_targets shape mismatch")
        if len(self.best_indices) != int(self.predictions.shape[0]):
            raise ValueError("best_indices shape mismatch")
        if (
            self.q_values.ndim != 2
            or self.q_values.shape[:2] != self.candidate_targets.shape[:2]
        ):
            raise ValueError("q_values must be [batch, candidates]")


class WorldOnRailsObjective:
    """Evaluate candidate trajectories with real backend transitions."""

    def __init__(
        self,
        engine: WorldOnRailsEngine,
        candidate_builder: CandidateBuilder,
        continuation_provider: ContinuationProvider | None = None,
        live_candidate_builder: LiveCandidateBuilder | None = None,
    ):
        if not callable(candidate_builder):
            raise TypeError("candidate_builder must be callable")
        self.engine = engine
        self.candidate_builder = candidate_builder
        self.continuation_provider = continuation_provider
        if live_candidate_builder is not None and not callable(live_candidate_builder):
            raise TypeError("live_candidate_builder must be callable")
        self.live_candidate_builder = live_candidate_builder

    def __call__(
        self, tail: nn.Module, rows: Sequence[CachedRegressionFrame]
    ) -> WorldOnRailsEvaluation:
        if not rows:
            raise ValueError("at least one cached frame is required")
        parameter = next(tail.parameters(), None)
        if parameter is None:
            raise ValueError("World-on-Rails tail must expose trainable parameters")
        device = parameter.device
        features = torch.stack([row.planning_attn_256 for row in rows]).to(
            device=device, dtype=parameter.dtype)
        teacher = torch.stack([row.teacher_trajectory for row in rows])
        scope = getattr(tail, "training_scope", "regression")
        if scope != "regression":
            raise ValueError("World-on-Rails M2 is restricted to the regression branch")
        predictions = native_increments_to_trajectory(tail(features))
        all_rollouts = []
        all_q = []
        candidate_targets = []
        best_indices = []
        for row, prediction in zip(rows, predictions):
            if self.live_candidate_builder is None:
                candidates = tuple(
                    self.candidate_builder(prediction.detach(), row.teacher_trajectory)
                )
                if len(candidates) < 2:
                    raise ValueError(
                        "World-on-Rails requires at least two complete candidates"
                    )
                if not any(candidate.source == "teacher" or candidate.source.startswith("teacher_runtime") for candidate in candidates):
                    raise ValueError(
                        "candidate set must include the recorded Teacher trajectory"
                    )
                rollouts = self.engine.evaluate(row.reset, candidates)
            else:
                def provide(backend, _prediction=prediction.detach(), _row=row):
                    return self.live_candidate_builder(
                        _prediction, _row.teacher_trajectory, _row, backend)
                rollouts = self.engine.evaluate_live(row.reset, provide)
                candidates = tuple(item.candidate for item in rollouts)
                if len(candidates) < 2:
                    raise ValueError(
                        "World-on-Rails requires at least two complete live candidates"
                    )
                if not any(candidate.source == "teacher" or candidate.source.startswith("teacher_runtime") for candidate in candidates):
                    raise ValueError(
                        "live candidate set must include the recorded Teacher trajectory"
                    )
            if self.continuation_provider is not None:
                continuation = self.continuation_provider(rollouts)
                q = bellman_q(
                    rollouts,
                    discount=self.engine.discount,
                    continuation_values=continuation,
                )
            else:
                # The bounded 2-3 second rollout is itself the complete
                # target.  No single-step or same-state continuation proxy is
                # introduced when a later state-action set is unavailable.
                q = tuple(float(item.discounted_return) for item in rollouts)
            all_rollouts.append(tuple(rollouts))
            all_q.append(q)
            target_bank = torch.tensor(
                [candidate.trajectory for candidate in candidates],
                dtype=predictions.dtype,
                device=predictions.device,
            )
            candidate_targets.append(target_bank)
            best_indices.append(select_best_rollout(rollouts))
        if len({int(item.shape[0]) for item in candidate_targets}) != 1:
            raise ValueError("all rows must use the same candidate count")
        candidate_tensor = torch.stack(candidate_targets)
        index_tensor = torch.tensor(
            best_indices, dtype=torch.long, device=predictions.device
        )
        best_tensor = candidate_tensor[
            torch.arange(candidate_tensor.shape[0], device=predictions.device),
            index_tensor,
        ]
        q_tensor = torch.tensor(
            all_q, dtype=predictions.dtype, device=predictions.device
        )
        return WorldOnRailsEvaluation(
            predictions,
            teacher.to(predictions.device),
            candidate_tensor,
            best_tensor,
            tuple(best_indices),
            q_tensor,
            tuple(all_rollouts),
        )

    def update(
        self, tail: nn.Module, rows: Sequence[CachedRegressionFrame], trainer: Any
    ) -> Tuple[WorldOnRailsEvaluation, float, Tuple[int, ...]]:
        """Evaluate real rollouts, then apply one full temporal best-target update."""
        evaluation = self(tail, rows)
        parameter = next(tail.parameters(), None)
        if parameter is None:
            raise ValueError("World-on-Rails tail must expose trainable parameters")
        features = torch.stack([row.planning_attn_256 for row in rows]).to(
            device=parameter.device, dtype=parameter.dtype)
        loss, indices = trainer.best_target_update(
            features, evaluation.candidate_targets, evaluation.rollouts
        )
        return evaluation, loss, indices


def _native_pid(controller_input: Mapping[str, Any]):
    """Recreate the pinned native PID state from a hash-bound Teacher row."""
    if not isinstance(controller_input, Mapping):
        raise ValueError("World-on-Rails requires per-frame controller_input")
    value = {key: item.tolist() if isinstance(item, np.ndarray) else item
             for key, item in controller_input.items()}
    checked = validate_controller_input(value)
    pid = PIDController()
    pid.turn_controller._window.clear()
    pid.turn_controller._window.extend(checked["turn_errors"])
    pid.speed_controller._window.clear()
    pid.speed_controller._window.extend(checked["speed_errors"])
    return pid, float(checked["speed_mps"]), np.asarray(
        checked["navigation_target_right_forward"], dtype=np.float64)



class _LiveNativePolicy:
    """Native PID policy driven by each fresh CARLA BackendTick."""

    def __init__(self, trajectory: np.ndarray, controller_input: Mapping[str, Any],
                 reset: EpisodeReset, ticks: int):
        self.trajectory = np.asarray(trajectory, dtype=np.float64)
        self.pid, self._speed0, target = _native_pid(controller_input)
        self.ticks = int(ticks)
        ego = next((row for row in reset.actor_states if row.get("is_ego")), None)
        if ego is None:
            raise ValueError("native policy reset has no ego actor")
        loc = ego["location"]
        rot = ego["rotation"]
        pose = (float(loc["x"]), float(loc["y"]), math.radians(float(rot["yaw"])))
        # Cached/native UniAD plans are [right, forward]. The shared
        # coordinate helpers consume the project [forward, right] convention.
        project_trajectory = self.trajectory[:, ::-1]
        self._world_points = np.asarray([_local_to_world(point, pose)
                                         for point in project_trajectory], dtype=np.float64)
        self._world_target = _local_to_world(
            (float(target[1]), float(target[0])), pose)
        if not np.isfinite(self._world_points).all():
            raise ValueError("native policy world trajectory is nonfinite")

    def __call__(self, previous: Any, tick_index: int) -> Mapping[str, float]:
        state = previous.world_state.get("actor_state")
        actors = state.get("actors") if isinstance(state, Mapping) else None
        ego = next((row for row in actors or () if row.get("is_ego")), None)
        if ego is None:
            raise RuntimeError("live CARLA actor state lacks ego")
        loc, rot = ego.get("location"), ego.get("rotation")
        vel = ego.get("velocity")
        if not isinstance(loc, Mapping) or not isinstance(rot, Mapping) or not isinstance(vel, Mapping):
            raise RuntimeError("live CARLA actor state lacks native pose/velocity")
        yaw = math.radians(float(rot["yaw"]))
        pose = (float(loc["x"]), float(loc["y"]), yaw)
        local = np.asarray([_world_to_ego(tuple(point), pose)
                            for point in self._world_points], dtype=np.float64)
        target_local = _world_to_ego(self._world_target, pose)
        forward = (math.cos(yaw), math.sin(yaw))
        speed = float(vel["x"]) * forward[0] + float(vel["y"]) * forward[1]
        if not math.isfinite(speed) or speed < -_LIVE_SPEED_NOISE_TOLERANCE_MPS:
            raise RuntimeError(
                "live CARLA ego speed is invalid: "
                "speed={:.9f} velocity=({:.9f},{:.9f},{:.9f}) yaw_deg={:.9f}".format(
                    speed, float(vel["x"]), float(vel["y"]), float(vel.get("z", 0.0)),
                    float(rot["yaw"]),
                )
            )
        speed = max(0.0, speed)
        control, _ = execute_native(self.pid, local[:, ::-1], speed,
                                    np.asarray([target_local[1], target_local[0]]))
        return dict(control)

def _native_control_sequence(trajectory: np.ndarray, controller_input: Mapping[str, Any],
                             ticks: int) -> Tuple[Mapping[str, float], ...]:
    """Use the existing UniAD PID for every rollout tick.

    The candidate remains a complete six-point plan.  At 20 Hz the native
    command is recomputed from the remaining plan points while the cloned PID
    history is advanced; no manual, PDM or zero-control fallback is allowed.
    """
    if trajectory.shape != (6, 2) or not np.isfinite(trajectory).all():
        raise ValueError("candidate trajectory must be finite 6x2")
    if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 1:
        raise ValueError("control horizon must be a positive integer")
    pid, speed, target = _native_pid(controller_input)
    controls = []
    for tick in range(ticks):
        offset = min(tick // 10, 5)
        remaining = trajectory[offset:]
        if len(remaining) < 6:
            remaining = np.vstack((remaining,
                                   np.repeat(remaining[-1: ], 6 - len(remaining), axis=0)))
        # trajectory is already native [right, forward], as required by
        # execute_native. No second axis swap is allowed here.
        control, _ = execute_native(pid, remaining, speed, target)
        controls.append(dict(control))
    return tuple(controls)


def build_native_candidate_set(prediction: Tensor, teacher: Tensor,
                               metadata: Mapping[str, Any], *, ticks: int,
                               candidate_count: int) -> Tuple[RailsCandidate, ...]:
    """Build a deterministic complete candidate bank around both trajectories."""
    if (isinstance(candidate_count, bool)
            or not isinstance(candidate_count, int)
            or candidate_count != NATIVE_CANDIDATE_BANK_SIZE):
        raise ValueError(
            "candidate_count must equal the complete native bank size {}".format(
                NATIVE_CANDIDATE_BANK_SIZE))
    predicted = prediction.detach().cpu().numpy().astype(np.float64, copy=True)
    expert = teacher.detach().cpu().numpy().astype(np.float64, copy=True)
    if predicted.shape != (6, 2) or expert.shape != (6, 2):
        raise ValueError("native candidate trajectories must be 6x2")
    # Candidate tensors follow the native UniAD [right, forward] convention.
    # Every entry stays a complete six-point trajectory; only the target bank
    # changes. World/controller boundaries perform the sole explicit swap.
    bank = [("student", predicted, "student"), ("teacher", expert, "teacher")]
    for alpha in (0.25, 0.5, 0.75):
        bank.append(("blend_{:.2f}".format(alpha),
                     (1.0 - alpha) * predicted + alpha * expert, "student"))
    progress = np.linspace(0.2, 1.0, 6, dtype=np.float64)
    for offset in (-1.0, -0.5, 0.5, 1.0, -1.5, 1.5):
        shifted = predicted.copy()
        # Native column 0 is lateral/right; perturb it while preserving the
        # longitudinal/forward column.
        shifted[:, 0] += offset * progress
        bank.append(("lateral_{:+.1f}".format(offset), shifted, "student"))
    rows = []
    if len(bank) != NATIVE_CANDIDATE_BANK_SIZE:
        raise RuntimeError(
            "native candidate bank is incomplete: expected {} got {}".format(
                NATIVE_CANDIDATE_BANK_SIZE, len(bank)))
    for name, trajectory, source in bank:
        controls = _native_control_sequence(trajectory, metadata["controller_input"], ticks)
        policy = _LiveNativePolicy(trajectory, metadata["controller_input"],
                                   metadata["reset"], ticks)
        rows.append(RailsCandidate(name, tuple(map(tuple, trajectory)), controls,
                                   source, policy))
    if not any(row.source == "teacher" for row in rows):
        raise ValueError("candidate bank must include the recorded Teacher trajectory")
    return tuple(rows)


def build_teacher_runtime_candidate_set(
    prediction: Tensor, teacher: Tensor, metadata: Mapping[str, Any], *,
    ticks: int, candidate_count: int,
) -> Tuple[RailsCandidate, ...]:
    """Build candidates from the captured v4 runtime Teacher bank only.

    The bank is produced by the live v4 shadow planner at the exact recorded
    frame. No student, blend, lateral-offset, or route-inferred candidate is
    added here. The unchanged UniAD native PID is the sole execution boundary.
    """
    del prediction
    if tuple(teacher.shape) != (6, 2):
        raise ValueError("Teacher target must be a complete 6x2 trajectory")
    bank = metadata.get("teacher_runtime_candidate_bank")
    if not isinstance(bank, (list, tuple)) or not bank:
        raise ValueError("frame lacks captured teacher_runtime candidate bank")
    if len(bank) > int(candidate_count):
        raise ValueError("captured Teacher candidate bank exceeds spec upper bound")
    teacher_np = teacher.detach().cpu().numpy().astype(np.float64, copy=False)
    rows = []
    seen = set()
    for index, item in enumerate(bank):
        if not isinstance(item, Mapping):
            raise ValueError("Teacher runtime candidate {} is not an object".format(index))
        trajectory = np.asarray(item.get("trajectory"), dtype=np.float64)
        if trajectory.shape != (6, 2) or not np.isfinite(trajectory).all():
            raise ValueError("Teacher runtime candidate {} must be finite 6x2".format(index))
        digest = hashlib.sha256(np.ascontiguousarray(trajectory).tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        controls = _native_control_sequence(trajectory, metadata["controller_input"], ticks)
        policy = _LiveNativePolicy(trajectory, metadata["controller_input"],
                                   metadata["reset"], ticks)
        blocker = item.get("blocker")
        source = str(item.get("source", "teacher_runtime"))
        rows.append(RailsCandidate(
            "teacher_runtime_{:02d}".format(index), tuple(map(tuple, trajectory)),
            controls, source, policy))
    if len(rows) < 2:
        raise ValueError("Teacher runtime candidate bank has fewer than two distinct trajectories")
    if not any(np.allclose(np.asarray(row.trajectory), teacher_np, rtol=0, atol=1e-5)
               for row in rows):
        raise ValueError("Teacher target is absent from captured runtime candidate bank")
    return tuple(rows)



def build_live_teacher_runtime_candidate_set(
    prediction: Tensor,
    teacher: Tensor,
    metadata: Mapping[str, Any],
    backend: WorldBackend,
    *,
    ticks: int,
    candidate_count: int,
    lifecycle: Any,
    root: Path,
    seed_manifest: Path,
    route_id: str,
    worker: Mapping[str, Any],
) -> Tuple[RailsCandidate, ...]:
    """Generate the pinned v4 Teacher bank on the restored CARLA state.

    This function deliberately does not reconstruct candidates from cached
    UniAD features and never adds a student/blend/lateral fallback. The
    official route lifecycle has already restored the raw frame; the existing
    shadow loader then runs the same v4 planner and native PID snapshot against
    that live state.
    """
    del backend
    session = getattr(lifecycle, "_session", None)
    if not isinstance(session, Mapping):
        raise RuntimeError("official route lifecycle has no active reset session")
    scenario = session.get("scenario")
    world = session.get("world")
    if scenario is None or world is None:
        raise RuntimeError("official route lifecycle session lacks scenario/world")
    gps_route = getattr(scenario, "gps_route", None)
    dense_route = getattr(scenario, "route", None)
    if not gps_route or not dense_route:
        raise RuntimeError("official RouteScenario lacks complete GPS/world route")
    controller_input = metadata.get("controller_input")
    pid, speed, target = _native_pid(controller_input)
    from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame
    controller = UniADControllerFrame(pid, speed, target)
    from src.onsite_common.experiments.seeds import read_seed_manifest
    from src.onsite_common.teacher.versions import resolve_teacher
    from src.onsite_common.teacher.v4.control_backend.scenario_bridge import install as install_teacher_bridge
    from src.onsite_uniad.collection.shadow_agent import (
        ShadowRuntimeConfig, _load_shadow_adapter,
    )
    seed = read_seed_manifest(seed_manifest, route_id=route_id)
    owner = SimpleNamespace(
        _carla_host="127.0.0.1",
        _carla_port=int(worker["rpc_port"]),
        _carla_debug=False,
        _shadow_plan_gps=tuple(gps_route),
        _shadow_dense_route=tuple(dense_route),
    )
    runtime_config = ShadowRuntimeConfig(
        root=Path(root).resolve(),
        runtime_dir=Path(root).resolve(),
        seed_manifest=Path(seed_manifest).resolve(),
        route_id=route_id,
        teacher_seed=int(seed["teacher_candidate_seed"]),
        teacher_version="teacher_v4_multimodal",
        takeover_mode="off",
    )
    spec = resolve_teacher("teacher_v4_multimodal", root=Path(root).resolve())
    adapter = None
    import os
    import sys
    garage_team = (
        Path(root).resolve()
        / spec.registration.upstream_repo_relative
        / "leaderboard"
        / "team_code"
    )
    if not garage_team.is_dir():
        raise RuntimeError("pinned Garage team_code directory is missing")
    path_added = str(garage_team) not in sys.path
    if path_added:
        sys.path.insert(0, str(garage_team))
    previous_bench2drive = os.environ.get("IS_BENCH2DRIVE")
    if previous_bench2drive is None:
        # Reuse the existing closed-loop runtime contract. Garage's pinned
        # setup otherwise reaches an upstream branch with an unbound variable;
        # this only selects its normal evaluator naming path and does not
        # enable data generation or alter the upstream source.
        os.environ["IS_BENCH2DRIVE"] = "1"
    try:
        # The canonical seeded evaluator installs this bridge before importing
        # Garage AutoPilot. This live World-on-Rails path constructs the same
        # pinned Teacher inside an already running official lifecycle, so it
        # must reuse that exact initialization contract before setup().
        # An already-created empty Garage registry is safe and is accepted by
        # the bridge's existing audit guard; non-empty or drifted registries
        # still fail closed there.
        try:
            install_teacher_bridge(root=Path(root).resolve())
        except RuntimeError as error:
            if "scenario provider already defines active_scenarios" not in str(error):
                raise
        adapter = _load_shadow_adapter(owner, runtime_config, spec)
        adapter._agent._onsite_collect_candidate_bank = True
        snapshot = world.get_snapshot()
        live_frame = int(snapshot.frame)
        # Route replay advances CARLA from a fresh world, so its absolute
        # snapshot clock is unrelated to the immutable source episode clock.
        # The pinned Teacher receives the source row's timestamp/frame in the
        # official shadow path; reuse those values here while retaining the
        # live snapshot frame for sensor/IMU provenance.
        recorded_frame = int(metadata["world_frame"])
        timestamp = float(metadata["carla_elapsed_seconds"])
        ego = session.get("ego")
        if ego is None:
            raise RuntimeError("official route lifecycle session lacks ego")
        yaw = math.radians(float(ego.get_transform().rotation.yaw))
        # CARLA IMU compass is CARLA yaw + 90 degrees; Garage preprocessing
        # converts it back to the CARLA yaw used by the native planner.
        compass = yaw + math.pi / 2.0
        input_data = {
            "imu": (
                live_frame,
                np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, compass], dtype=np.float32),
            )
        }
        observation = adapter.step(input_data, timestamp, recorded_frame, controller)
        bank = adapter.runtime_candidate_bank()
        if not bank:
            diagnostics = observation.planning_diagnostics or {}
            blocker = diagnostics.get("execution_blocker")
            raise ValueError(
                "live Teacher runtime candidate bank is empty for raw frame {}"
                " (blocker={})".format(metadata.get("world_frame"), blocker)
            )
        observed = np.asarray(observation.trajectory_xy, dtype=np.float64)
        if observed.shape != (6, 2) or not np.isfinite(observed).all():
            raise ValueError("live Teacher trajectory is not a finite 6x2 array")
        # v4 observations are the shared forward/right frame; UniAD's native
        # regression target and PID consume right/forward. Convert both the
        # live target and every live bank member once at this boundary.
        # ``[:, ::-1]`` is a negative-stride view, which Torch rejects; make
        # the ownership and layout explicit before constructing the tensor.
        observed_native = np.ascontiguousarray(observed[:, ::-1], dtype=np.float64)
        # The current Teacher source is allowed to evolve after a raw episode
        # was collected. Keep the old target as immutable provenance, but train
        # the world-on-rails candidate set from the Teacher output produced by
        # this exact restored CARLA state.
        native_bank = []
        for item in bank:
            native_item = dict(item)
            native_item["trajectory"] = [
                [float(point[1]), float(point[0])] for point in item["trajectory"]
            ]
            native_bank.append(native_item)
        live_metadata = dict(metadata)
        live_metadata["teacher_runtime_candidate_bank"] = native_bank
        live_teacher = teacher.new_tensor(observed_native)
        return build_teacher_runtime_candidate_set(
            prediction,
            live_teacher,
            live_metadata,
            ticks=ticks,
            candidate_count=candidate_count,
        )
    finally:
        if adapter is not None:
            adapter.destroy()
        if path_added:
            try:
                sys.path.remove(str(garage_team))
            except ValueError:
                pass
        if previous_bench2drive is None:
            os.environ.pop("IS_BENCH2DRIVE", None)
        else:
            os.environ["IS_BENCH2DRIVE"] = previous_bench2drive


def load_world_on_rails_frames(root: Path, adapter: Any, data_config: Mapping[str, Any],
                               episode: Path, map_identity: MapAssetIdentity,
                               route_id: str, frame_ids: Sequence[int],
                               seed_manifest: Path) -> Tuple[CachedRegressionFrame, ...]:
    """Join verified cached planning inputs with immutable world resets."""
    episode = Path(episode).resolve(strict=True)
    sample = adapter.read_episode(episode, data_config)
    selected = {int(frame) for frame in frame_ids}
    if not selected.issubset({int(frame) for frame in sample.frames.tolist()}):
        raise ValueError("World-on-Rails frame selection is outside verified training rows")
    resets = load_recorded_resets(episode, map_identity, route_id,
                                  frame_ids=tuple(sorted(selected)),
                                  seed_manifest=seed_manifest)
    reset_by_frame = {item.frame_id: item for item in resets}
    try:
        import pyarrow.parquet as parquet
        teacher_rows = parquet.read_table(
            episode / "teacher_observation.parquet").to_pylist()
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for World-on-Rails frame loading") from exc
    teacher_by_frame = {int(row["world_frame"]): row for row in teacher_rows}
    frames = []
    for index, frame in enumerate(sample.frames.tolist()):
        frame = int(frame)
        if frame not in selected:
            continue
        reset = reset_by_frame.get(frame)
        teacher = teacher_by_frame.get(frame)
        if reset is None or teacher is None:
            raise ValueError("frame {} lacks complete reset or controller row".format(frame))
        controller_input = teacher.get("controller_input")
        _native_pid(controller_input)
        frames.append(CachedRegressionFrame(
            sample_id="{}:{}".format(episode.name, frame),
            planning_attn_256=torch.as_tensor(sample.features[index], dtype=torch.float32),
            teacher_trajectory=torch.as_tensor(sample.targets[index], dtype=torch.float32),
            reset=reset,
            metadata={
                "world_frame": frame,
                "carla_elapsed_seconds": float(teacher["carla_elapsed_seconds"]),
                "controller_input": controller_input,
                "reset": reset,
                "input_sha256": sample.provenance.get("input_sha256", {}),
                "teacher_runtime_candidate_bank": teacher.get("teacher_runtime_candidate_bank"),
            },
        ))
    if len(frames) != len(selected):
        raise ValueError("World-on-Rails frame join is incomplete")
    return tuple(frames)


def _rollout_ledger(evaluation: WorldOnRailsEvaluation, *, epoch: int,
                    map_identity: MapAssetIdentity, worker: Mapping[str, Any],
                    checkpoint_sha256: str, traffic_manager_seed: int,
                    sample_offset: int = 0, batch_index: int = 0,
                    update_indices: Sequence[int] = ()) -> list[Mapping[str, Any]]:
    import hashlib
    rows = []
    for row_index, rollouts in enumerate(evaluation.rollouts):
        for rollout in rollouts:
            reset_blob = json.dumps(rollout.reset.world_state, sort_keys=True,
                                    separators=(",", ":"), default=str).encode()
            rows.append({
                "epoch": int(epoch), "batch_index": int(batch_index),
                "sample_index": int(sample_offset + row_index),
                "model_snapshot_sha256": checkpoint_sha256,
                "optimizer_update_indices": [int(item) for item in update_indices],
                "episode_id": rollout.reset.episode_id,
                "source_frame_id": int(rollout.reset.frame_id),
                "map_asset": map_identity.asset,
                "opendrive_sha256": map_identity.opendrive_sha256,
                "worker_id": str(worker["worker_id"]),
                "rpc_port": int(worker["rpc_port"]),
                "traffic_manager_port": int(worker["traffic_manager_port"]),
                "carla_gpu": int(worker.get("carla_gpu", 0)),
                "model_gpu": int(worker.get("model_gpu", 0)),
                "checkpoint_sha256": checkpoint_sha256,
                "traffic_manager_seed": int(traffic_manager_seed),
                "route_id": rollout.reset.route_id,
                "seed": rollout.reset.seed,
                "snapshot_sha256": hashlib.sha256(reset_blob).hexdigest(),
                "candidate": {"name": rollout.candidate.name,
                              "source": rollout.candidate.source,
                              "trajectory": rollout.candidate.trajectory,
                              "controls": rollout.candidate.controls},
                "discounted_return": rollout.discounted_return,
                "terminal": rollout.terminal,
                "backend_capabilities": rollout.transitions[0].after.world_state.get(
                    "capabilities", {}),
                "map_reference": rollout.transitions[0].after.world_state.get(
                    "map_reference", {}),
                "transitions": [{
                    "tick_index": int(item.tick_index),
                    "sim_time_before": item.before.sim_time_seconds,
                    "sim_time_after": item.after.sim_time_seconds,
                    "before_world_frame": item.before.world_state.get("world_frame"),
                    "after_world_frame": item.after.world_state.get("world_frame"),
                    "events": list(item.after.events), "route_progress": item.after.route_progress,
                    "reward": item.reward, "components": dict(item.components),
                    "executed_control": dict(item.control),
                    "next_state_key": item.next_state_key,
                } for item in rollout.transitions],
            })
    return rows


def _model_snapshot_sha256(state: Mapping[str, Any]) -> str:
    """Hash the exact trainable model snapshot used for one candidate batch."""
    import hashlib
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(repr(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def validate_world_on_rails_budget(*, epochs: int, batch_size: int,
                                   updates_per_batch: int) -> tuple[int, int, int]:
    """Validate the bounded online training budget before any CARLA work."""
    if isinstance(epochs, bool) or int(epochs) <= 0:
        raise ValueError("epochs must be positive")
    if isinstance(batch_size, bool) or not 1 <= int(batch_size) <= 32:
        raise ValueError("batch_size must be between 1 and 32")
    if isinstance(updates_per_batch, bool) or not 1 <= int(updates_per_batch) <= 4:
        raise ValueError("updates_per_batch must be between 1 and 4")
    return int(epochs), int(batch_size), int(updates_per_batch)


def run_world_on_rails(root: Path, spec_path: Path, checkpoint: Path,
                       native_config: Path, *, device: str, run_id: str,
                       epochs: int = 1, batch_size: int = 8,
                       updates_per_batch: int = 1) -> Mapping[str, Any]:
    """Execute sequential verified frame batches with online CARLA updates.

    Each batch is evaluated under one immutable in-memory model snapshot.  The
    complete candidate rollout ledger records that snapshot hash; optimizer
    updates happen only after the batch rollouts finish and a native checkpoint
    snapshot is published before the next batch.
    """
    import hashlib
    import os
    import torch
    root = Path(root).resolve(strict=True)
    # RouteScenario discovers scenario classes through this official absolute
    # root. The normal evaluator exports it in its shell wrapper; the bounded
    # World-on-Rails runner must establish the same contract before importing
    # RouteScenario, otherwise valid official scenarios are silently skipped.
    official_root = root / "third_party" / "official" / "competition" / "onsite-train-test-integration"
    scenario_runner_root = official_root / "scenario_runner"
    leaderboard_root = official_root / "leaderboard"
    if not scenario_runner_root.is_dir() or not leaderboard_root.is_dir():
        raise RuntimeError("pinned official evaluator roots are missing")
    for name, value in (("SCENARIO_RUNNER_ROOT", scenario_runner_root),
                        ("LEADERBOARD_ROOT", leaderboard_root)):
        existing = os.environ.get(name)
        if existing and Path(existing).resolve() != value.resolve():
            raise RuntimeError(
                "{} is bound to a different evaluator root: {}".format(name, existing)
            )
        os.environ[name] = str(value)
    os.environ.setdefault("CHALLENGE_TRACK_CODENAME", "SENSORS")
    spec_path = Path(spec_path).resolve(strict=True)
    evidence = validate_world_on_rails_spec(root, spec_path)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("World-on-Rails spec must be an object")
    epochs, batch_size, updates_per_batch = validate_world_on_rails_budget(
        epochs=epochs, batch_size=batch_size, updates_per_batch=updates_per_batch)
    workers = payload["workers"]
    if len(workers) != 1:
        raise ValueError("one live runner invocation requires exactly one worker binding; run workers separately")
    worker = workers[0]
    episode = (root / payload["episode"]).resolve(strict=True)
    route_id = str(payload["route"]["id"])
    map_identity = _canonical_map_identity(payload["map"])
    seed_path = (root / payload["seed_manifest"]["path"]).resolve(strict=True)
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    tm_seed, _ = _seed_binding(metadata, route_id, seed_path)
    if tm_seed is None:
        raise ValueError("World-on-Rails requires a bound Traffic Manager seed")
    frame_ids = tuple(int(item) for item in payload["frame_ids"])
    from src.onsite_common.runtime.official_route_lifecycle import (
        OfficialRouteLifecycleConfig, OfficialRouteLifecycleFactory,
        read_timeline_controls, expand_timeline_hold_last,
        timeline_control_gap_evidence)
    from src.onsite_common.runtime.carla_backend import CarlaWorldBackend, CarlaWorldBackendConfig
    from src.onsite_common.runtime.carla_evidence import CarlaEvidenceProvider
    from src.onsite_common.runtime.world_on_rails import RailsRewardConfig
    import carla
    client = carla.Client("127.0.0.1", int(worker["rpc_port"]))
    client.set_timeout(30.0)
    recorded_timeline = read_timeline_controls(episode / "timeline.parquet")
    timeline = expand_timeline_hold_last(recorded_timeline)
    timeline_gap_provenance = timeline_control_gap_evidence(recorded_timeline, timeline)
    evidence = dict(evidence)
    evidence["timeline_gap_provenance"] = dict(timeline_gap_provenance)
    lifecycle_config = OfficialRouteLifecycleConfig(
        root=root, route_xml=(root / payload["route"]["xml"]).resolve(strict=True),
        route_id=route_id, client=client,
        traffic_manager_port=int(worker["traffic_manager_port"]),
        traffic_manager_seed=int(tm_seed), timeline_controls=timeline,
        timeline_gap_provenance=timeline_gap_provenance,
        carla_api=carla)
    # Match the seeded official evaluator's import order. The pinned Teacher
    # scenario bridge must be installed before RouteScenario imports its bare
    # scenario modules; installing it inside the per-frame provider is too
    # late and is rejected by the bridge's provenance guard.
    candidate_source = str(payload["rollout"].get("candidate_source", "native_synthetic"))
    if candidate_source == "teacher_runtime":
        from src.onsite_common.teacher.versions import load_entrypoint, resolve_teacher
        teacher_spec = resolve_teacher("teacher_v4_multimodal", root=root)
        bridge_entrypoint = teacher_spec.scenario_bridge_entrypoint
        if bridge_entrypoint:
            project_env = os.environ.get("ONSITE_PROJECT_ROOT")
            if project_env and Path(project_env).resolve() != root:
                raise RuntimeError(
                    "ONSITE_PROJECT_ROOT is bound to a different project root: {}".format(project_env)
                )
            os.environ["ONSITE_PROJECT_ROOT"] = str(root)
            load_entrypoint(bridge_entrypoint)(root=root)
    lifecycle = OfficialRouteLifecycleFactory(lifecycle_config)
    data_config = {"source": "b", "target_steps": 6, "target_interval_seconds": 0.5,
                   "capture_interval_seconds": 0.05,
                   "accepted_control_authorities": ["teacher_takeover"]}
    from src.onsite_uniad.training.posttraining_adapter import UniADPostTrainingAdapter
    adapter = UniADPostTrainingAdapter(root, Path(checkpoint).resolve(strict=True),
                                       Path(native_config).resolve(strict=True), "regression")
    frames = load_world_on_rails_frames(root, adapter, data_config, episode,
                                        map_identity, route_id, frame_ids, seed_path)
    geometry = frames[0].reset.world_state["route_geometry"]
    events = CarlaEvidenceProvider(geometry)
    def route_plan(_route):
        return lifecycle.route_plan(map_identity)
    backend = CarlaWorldBackend(CarlaWorldBackendConfig(
        root=root, worker_id=str(worker["worker_id"]), rpc_port=int(worker["rpc_port"]),
        traffic_manager_port=int(worker["traffic_manager_port"]), traffic_manager_seed=int(tm_seed),
        map_asset_root=root / "data/raw/posttraining_v1",
        runtime_tuple_path=(root / payload["runtime_tuple"]).resolve(strict=True),
        route_plan_provider=route_plan, event_provider=events,
        route_progress_provider=events.progress,
        route_replay_reset=lifecycle.route_replay_reset,
        route_replay_tick=lifecycle.route_replay_tick,
        route_pin_by_map={map_identity.key: route_id}, carla_api=carla),
        client=client)
    from src.onsite_common.runtime.world_on_rails import WorldOnRailsEngine, WorldOnRailsTrainer
    engine = WorldOnRailsEngine(backend, reward=RailsRewardConfig(), discount=0.99)
    candidate_count = int(payload["rollout"]["candidate_count"])
    candidate_source = str(payload["rollout"].get("candidate_source", "native_synthetic"))
    ticks = int(payload["rollout"]["ticks"])
    tail = adapter.build_model().to(device)
    optimizer = torch.optim.AdamW(tail.parameters(), lr=1e-4)
    trainer = WorldOnRailsTrainer(tail, optimizer)
    out_dir = root / "experiments" / "stage1" / "b" / route_id / run_id
    snapshot_dir = root / "weights" / "checkpoints" / run_id / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    ledger = []
    losses = []
    snapshots = []
    batches = [frames[i:i + int(batch_size)] for i in range(0, len(frames), int(batch_size))]
    try:
        for epoch in range(int(epochs)):
            for batch_index, batch in enumerate(batches):
                model_snapshot_sha256 = _model_snapshot_sha256(tail.state_dict())
                def current_builder(prediction, teacher, _rows=batch):
                    index = getattr(current_builder, "index", 0)
                    if index >= len(_rows):
                        raise RuntimeError("candidate builder consumed more rows than batch")
                    current_builder.index = index + 1
                    frame_metadata = _rows[index].metadata or {}
                    if candidate_source == "teacher_runtime":
                        return build_teacher_runtime_candidate_set(
                            prediction, teacher, frame_metadata,
                            ticks=ticks, candidate_count=candidate_count)
                    return build_native_candidate_set(
                        prediction, teacher, frame_metadata,
                        ticks=ticks, candidate_count=candidate_count)
                current_builder.index = 0
                live_builder = None
                if candidate_source == "teacher_runtime":
                    live_builder = lambda prediction, teacher, row, backend: (
                        build_live_teacher_runtime_candidate_set(
                            prediction,
                            teacher,
                            row.metadata or {},
                            backend,
                            ticks=ticks,
                            candidate_count=candidate_count,
                            lifecycle=lifecycle,
                            root=root,
                            seed_manifest=seed_path,
                            route_id=route_id,
                            worker=worker,
                        )
                    )
                objective = WorldOnRailsObjective(
                    engine,
                    current_builder,
                    live_candidate_builder=live_builder,
                )
                evaluation = objective(tail, batch)
                parameter = next(tail.parameters(), None)
                runtime_caps = [t.after.world_state.get("capabilities", {}) for rs in evaluation.rollouts for r in rs for t in r.transitions]
                runtime_evidence = {"carla_started": bool(runtime_caps), "world_rollout_executed": bool(runtime_caps), "transition_count": sum(len(r.transitions) for rs in evaluation.rollouts for r in rs), "rollout_count": len(evaluation.rollouts), "no_rendering_verified": bool(runtime_caps) and all(c.get("no_rendering", {}).get("world_setting_verified") is True for c in runtime_caps), "official_route_replay_verified": bool(runtime_caps) and all(c.get("official_route_replay", {}).get("official_lifecycle") is True and c.get("official_route_replay", {}).get("tick_mode") == "official_scenario_manager" for c in runtime_caps), "event_provider_verified": bool(runtime_caps) and all(c.get("events", {}).get("available") is True for c in runtime_caps), "route_progress_verified": bool(runtime_caps) and all(c.get("route_progress", {}).get("available") is True for c in runtime_caps)}
                evidence.update({
                    "method_scope": "single_window_value_guided_regression",
                    "continuation": False,
                    "exact_world_on_rails": False,
                    "live_teacher_state_trajectory": candidate_source == "teacher_runtime",
                    "execution": dict(runtime_evidence),
                    "carla_started": bool(runtime_evidence["carla_started"]),
                    "world_rollout_executed": bool(runtime_evidence["world_rollout_executed"]),
                })
                if parameter is None:
                    raise ValueError("World-on-Rails tail must expose trainable parameters")
                features = torch.stack([row.planning_attn_256 for row in batch]).to(
                    device=parameter.device, dtype=parameter.dtype)
                # Rollout Q values must affect the update. The lexicographic
                # selection is retained only as audit metadata; it is not the
                # training target.
                update_indices = tuple(
                    int(index) for index in torch.argmax(
                        evaluation.q_values.detach(), dim=1).cpu().tolist())
                for update_index in range(int(updates_per_batch)):
                    loss = trainer.awr_update(
                        features, evaluation.candidate_targets, evaluation.q_values)
                    losses.append(float(loss))
                ledger.extend(_rollout_ledger(
                    evaluation, epoch=epoch, map_identity=map_identity, worker=worker,
                    checkpoint_sha256=model_snapshot_sha256, traffic_manager_seed=int(tm_seed),
                    sample_offset=batch_index * int(batch_size), batch_index=batch_index,
                    update_indices=update_indices))
                snapshot_path = snapshot_dir / f"epoch{epoch:03d}-batch{batch_index:04d}.pth"
                snapshot_meta = {
                    "schema_version": "world_on_rails_snapshot_v1",
                    "source_checkpoint": str(Path(checkpoint).resolve().relative_to(root)),
                    "source_checkpoint_sha256": adapter.checkpoint_sha256,
                    "model_snapshot_sha256": model_snapshot_sha256,
                    "epoch": int(epoch), "batch_index": int(batch_index),
                    "batch_size": len(batch), "updates": int(updates_per_batch),
                    "method_scope": "single_window_value_guided_regression",
                    "continuation": False,
                    "training_algorithm": "awr_q_weighted_full_horizon",
                    "route_id": route_id, "worker": dict(worker),
                }
                audit = adapter.export(tail.state_dict(), snapshot_path, snapshot_meta)
                published_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
                snapshots.append({"epoch": epoch, "batch_index": batch_index,
                                  "pre_update_sha256": model_snapshot_sha256,
                                  "checkpoint": str(snapshot_path),
                                  "checkpoint_sha256": published_sha256,
                                  "frame_count": len(batch), "updates": int(updates_per_batch),
                                  "weight_audit": audit})
    finally:
        lifecycle.close()
        backend.close()
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "report").mkdir(parents=True, exist_ok=True)
    checkpoint_out = root / "weights" / "checkpoints" / run_id / "world_on_rails.pth"
    metadata_out = {"schema_version": "world_on_rails_training_v1",
                    "source_checkpoint": str(Path(checkpoint).resolve().relative_to(root)),
                    "source_checkpoint_sha256": adapter.checkpoint_sha256,
                    "run_spec": str(spec_path.relative_to(root)),
                    "run_spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                    "map_identity": {"asset": map_identity.asset,
                                     "opendrive_sha256": map_identity.opendrive_sha256},
                    "route_id": route_id, "epochs": int(epochs),
                    "batch_size": int(batch_size), "updates_per_batch": int(updates_per_batch),
                    "batch_count": len(batches), "optimizer_updates": len(losses),
                    "training_scope": "planning_head.reg_branch",
                    "world_on_rails": False, "method_scope": "single_window_value_guided_regression", "exact_world_on_rails": False, "live_teacher_state_trajectory": candidate_source == "teacher_runtime", "continuation": False, "no_rendering": True,
                    "training_algorithm": "awr_q_weighted_full_horizon",
                    "rollout_ticks": ticks, "candidate_count": candidate_count,
                    "traffic_manager_seed": int(tm_seed), "worker": dict(worker),
                    "timeline_gap_fill": dict(evidence.get("gap_fill", {})),
                    "timeline_gap_provenance": dict(timeline_gap_provenance),
                    "traffic_gap_fill": dict(evidence.get("traffic_gap_fill", {})),
                    "losses": losses, "snapshots": snapshots}
    audit = adapter.export(tail.state_dict(), checkpoint_out, metadata_out)
    final_sha256 = hashlib.sha256(checkpoint_out.read_bytes()).hexdigest()
    ledger_path = out_dir / "results" / "world_on_rails_ledger.json"
    ledger_path.write_text(json.dumps({"schema_version": "world_on_rails_ledger_v1",
                                       "evidence": evidence, "training": metadata_out,
                                       "rollouts": ledger}, indent=2, default=str) + "\n",
                           encoding="utf-8")
    report_path = out_dir / "report" / "world_on_rails.json"
    result = {"status": "PASS", "mode": "single_window_value_guided_regression", "checkpoint": str(checkpoint_out),
              "checkpoint_sha256": final_sha256, "ledger": str(ledger_path),
              "report": str(report_path), "frame_count": len(frames),
              "rollout_count": len(ledger), "batch_count": len(batches),
              "optimizer_updates": len(losses), "batch_size": int(batch_size),
              "updates_per_batch": int(updates_per_batch), "losses": losses,
              "snapshots": snapshots, "weight_audit": audit, "evidence": evidence,
              "carla_started": bool(ledger), "world_rollout_executed": bool(ledger), "method_scope": "single_window_value_guided_regression", "exact_world_on_rails": False, "live_teacher_state_trajectory": candidate_source == "teacher_runtime", "continuation": False}
    result.update({"carla_started": bool(runtime_evidence["carla_started"]), "world_rollout_executed": bool(runtime_evidence["world_rollout_executed"]), "execution_evidence": dict(runtime_evidence), "training_algorithm": "awr_q_weighted_full_horizon"})
    report_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return result


__all__ = [
    "CachedRegressionFrame",
    "NATIVE_CANDIDATE_BANK_SIZE",
    "WorldOnRailsEvaluation",
    "WorldOnRailsObjective",
    "native_increments_to_trajectory",
    "ContinuationProvider",
    "load_recorded_resets",
    "validate_world_on_rails_spec",
    "build_native_candidate_set",
    "build_teacher_runtime_candidate_set",
    "build_live_teacher_runtime_candidate_set",
    "load_world_on_rails_frames",
    "run_world_on_rails",
]
