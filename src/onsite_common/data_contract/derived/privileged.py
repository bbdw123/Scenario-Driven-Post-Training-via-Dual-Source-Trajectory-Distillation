"""Model-neutral privileged target derivation from immutable raw episodes.

The collector already records actor/world/ego/traffic/route facts.  This module
aligns those facts to exact model-forward references without modifying raw data
or inventing empty observations.  Outputs are derived, versioned, and safe to
consume from UniAD or VAD adapters.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..raw.map_provenance import require_episode_official_map


SCHEMA_VERSION = "privileged_targets_v1"
DEFAULT_HORIZONS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
_REQUIRED_CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError("not JSON serializable: {}".format(type(value).__name__))


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=_json_default)


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _read_parquet(path: Path, required: Iterable[str]):
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required for privileged target derivation") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError("{} missing columns: {}".format(path, missing))
    return frame


def _timeline_state(row: Mapping[str, Any]) -> Mapping[str, Any]:
    state = row.get("state")
    if not isinstance(state, Mapping):
        raise ValueError("timeline state missing at agent_step {}".format(row.get("agent_step")))
    location = state.get("location")
    rotation = state.get("rotation")
    if location is None or rotation is None or len(location) < 3 or len(rotation) < 3:
        raise ValueError("timeline ego pose incomplete at agent_step {}".format(row.get("agent_step")))
    return state


def _nearest_index(times: np.ndarray, target: float, tolerance: float) -> Optional[int]:
    if times.size == 0:
        return None
    index = int(np.searchsorted(times, target, side="left"))
    candidates = [candidate for candidate in (index - 1, index)
                  if 0 <= candidate < len(times)]
    if not candidates:
        return None
    selected = min(candidates, key=lambda candidate: abs(float(times[candidate]) - target))
    if abs(float(times[selected]) - target) > tolerance:
        return None
    return selected


def _rotation_matrix_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """CARLA actor rotation matrix, matching the official B2D transform order."""
    r, p, y = (math.radians(float(value)) for value in (roll, pitch, yaw))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.asarray(((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
                       (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
                       (-sp, cp * sr, cp * cr)), dtype=np.float64)


def _provenance_actor_boxes(episode: Path) -> Tuple[Dict[Tuple[int, int], Mapping[str, Any]], Dict[str, Any]]:
    """Recover bbox local transforms from immutable lossless CARLA provenance.

    The flattened actor parquet intentionally omits the local bbox offset.  A
    formal native target must use this sidecar; missing zstd/provenance is a
    hard data-quality signal rather than a reason to guess a box center.
    """
    path = Path(episode) / "provenance" / "carla_world_observation_v2.jsonl.zst"
    if not path.is_file():
        return {}, {"available": False, "reason": "provenance_world_observation_v2_missing"}
    if not shutil.which("zstd"):
        return {}, {"available": False, "reason": "zstd_executable_missing"}
    boxes: Dict[Tuple[int, int], Mapping[str, Any]] = {}
    rows = 0
    try:
        process = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            if not line.strip():
                continue
            payload = json.loads(line)
            frame = int(payload["world_frame"])
            for actor in payload.get("actor_state", {}).get("actors", []):
                bbox = actor.get("bounding_box") or {}
                location = bbox.get("location")
                extent = bbox.get("extent")
                rotation = bbox.get("rotation") or {"roll": 0.0, "pitch": 0.0, "yaw": 0.0}
                if location is None or extent is None:
                    continue
                boxes[(frame, int(actor["actor_id"]))] = {
                    "location": [float(location.get(axis, 0.0)) for axis in ("x", "y", "z")],
                    "rotation": [float(rotation.get(axis, 0.0)) for axis in ("roll", "pitch", "yaw")],
                    "extent": [float(extent.get(axis, 0.0)) for axis in ("x", "y", "z")],
                }
                rows += 1
        stderr = process.stderr.read() if process.stderr is not None else ""
        rc = process.wait()
        if rc != 0:
            return {}, {"available": False, "reason": "zstd_decode_failed", "detail": stderr[-400:]}
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return {}, {"available": False, "reason": "provenance_parse_failed", "detail": str(exc)}
    return boxes, {"available": True, "row_count": rows, "path": str(path), "sha256": _sha256(path)}


def _actor_record(row: Mapping[str, Any], bbox: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    fields = ("x", "y", "z", "rot_roll", "rot_pitch", "rot_yaw",
              "vel_x", "vel_y", "vel_z", "bbox_extent_x",
              "bbox_extent_y", "bbox_extent_z")
    missing = [field for field in fields if not _finite(row.get(field))]
    if missing:
        raise ValueError("actor row missing finite fields: {}".format(missing))
    actor_world = np.asarray([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
    actor_rotation = [float(row["rot_roll"]), float(row["rot_pitch"]), float(row["rot_yaw"])]
    extent = [float(row["bbox_extent_x"]), float(row["bbox_extent_y"]), float(row["bbox_extent_z"])]
    center = actor_world.copy()
    local_rotation = [0.0, 0.0, 0.0]
    center_source = "actor_transform_approximation"
    rotation_source = "actor_transform_approximation"
    if bbox is not None:
        local = np.asarray(bbox["location"], dtype=np.float64)
        center = actor_world + _rotation_matrix_xyz(*actor_rotation).dot(local)
        local_rotation = [float(value) for value in bbox["rotation"]]
        extent = [float(value) for value in bbox["extent"]]
        center_source = "carla_provenance_bbox_transform"
        rotation_source = "carla_provenance_bbox_transform"
    world_rotation = [actor_rotation[i] + local_rotation[i] for i in range(3)]
    return {
        "actor_id": int(row["actor_id"]),
        "type_id": str(row.get("type_id", "")),
        "semantic_class": str(row.get("semantic_class", "")),
        "is_ego": bool(row.get("is_ego", False)),
        "world_xyz": [float(value) for value in actor_world],
        "bbox_center_world_xyz": [float(value) for value in center],
        "rotation_rpy": actor_rotation,
        "bbox_local_location_xyz": ([float(value) for value in bbox["location"]] if bbox is not None else None),
        "bbox_local_rotation_rpy": local_rotation,
        "bbox_world_rotation_rpy": world_rotation,
        "bbox_center_source": center_source,
        "bbox_rotation_source": rotation_source,
        "bbox_provenance_complete": bbox is not None,
        "velocity_xyz": [float(row["vel_x"]), float(row["vel_y"]), float(row["vel_z"])],
        "acceleration_xyz": [
            float(row.get("acc_x", 0.0) or 0.0),
            float(row.get("acc_y", 0.0) or 0.0),
            float(row.get("acc_z", 0.0) or 0.0),
        ],
        "extent_xyz": extent,
    }


def _write_parquet(path: Path, rows: Sequence[Mapping[str, Any]], overwrite: bool) -> str:
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(list(rows)).to_parquet(temporary, compression="zstd", index=False)
    os.replace(str(temporary), str(path))
    return _sha256(path)


def derive_privileged_targets(
    episode: Path,
    output: Path,
    *,
    horizons: Sequence[float] = DEFAULT_HORIZONS,
    tolerance_seconds: float = 0.11,
    overwrite: bool = False,
    selected_forward_ids: Optional[Sequence[int]] = None,
    sample_ids: Optional[Mapping[int, str]] = None,
) -> Dict[str, Any]:
    """Derive only requested temporal samples from one immutable episode.

    The raw episode remains the storage boundary.  ``selected_forward_ids``
    makes the derived boundary sample-driven, so unused CARLA frames never
    become accidental training examples.
    """
    episode = Path(episode).resolve(strict=True)
    require_episode_official_map(episode)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    meta_path = episode / "episode.json"
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actor_path = episode / "actor_state_stream_v1.parquet"
    observer_path = episode / "world_observer_index_v1.parquet"
    timeline_path = episode / "timeline.parquet"
    refs_path = episode / "model_input_refs_v1.parquet"
    traffic_path = episode / "traffic_control_stream_v1.parquet"
    route_path = episode / "route_geometry_v1.npz"
    actors = _read_parquet(actor_path, (
        "world_frame", "agent_step", "carla_elapsed_seconds", "actor_id",
        "is_ego", "x", "y", "z", "rot_roll", "rot_pitch", "rot_yaw",
        "vel_x", "vel_y", "vel_z", "bbox_extent_x", "bbox_extent_y", "bbox_extent_z",
    ))
    observers = _read_parquet(observer_path, (
        "carla_world_frame", "agent_step", "carla_elapsed_seconds",
        "actor_observation_valid", "actor_count", "traffic_observation_valid",
        "route_observation_valid",
    ))
    timeline = _read_parquet(timeline_path, (
        "agent_step", "carla_world_frame", "carla_elapsed_seconds", "state",
    ))
    refs = _read_parquet(refs_path, (
        "agent_step", "model_forward_id", "carla_world_frame",
        "carla_elapsed_seconds", "history_forward_ids", "history_length",
        "history_complete",
    ))
    if refs.empty:
        raise ValueError("model_input_refs_v1 is empty: {}".format(episode))
    if refs["model_forward_id"].duplicated().any():
        raise ValueError("duplicate model_forward_id: {}".format(episode))
    if timeline["carla_world_frame"].duplicated().any():
        raise ValueError("duplicate timeline carla_world_frame: {}".format(episode))
    if observers["carla_world_frame"].duplicated().any():
        raise ValueError("duplicate observer carla_world_frame: {}".format(episode))
    if selected_forward_ids is not None:
        requested = {int(value) for value in selected_forward_ids}
        available = {int(value) for value in refs["model_forward_id"].tolist()}
        missing = sorted(requested - available)
        if missing:
            raise ValueError("selected model_forward_id missing from raw refs: {}".format(missing[:16]))
        refs = refs[refs["model_forward_id"].isin(requested)].copy()
        refs = refs.sort_values("model_forward_id").reset_index(drop=True)
        if refs.empty:
            raise ValueError("selected sample set is empty: {}".format(episode))

    timeline_rows = {
        int(row["carla_world_frame"]): row
        for row in timeline.to_dict("records")
    }
    observer_rows = {
        int(row["carla_world_frame"]): row
        for row in observers.to_dict("records")
    }
    frame_times = np.asarray(
        sorted(float(row["carla_elapsed_seconds"])
               for row in timeline.to_dict("records")), dtype=np.float64)
    frame_by_time = sorted(
        ((float(row["carla_elapsed_seconds"]), int(row["carla_world_frame"]))
         for row in timeline.to_dict("records")),
        key=lambda item: item[0],
    )
    frame_time_values = np.asarray([item[0] for item in frame_by_time], dtype=np.float64)
    frame_ids_by_time = [item[1] for item in frame_by_time]
    provenance_boxes, provenance_meta = _provenance_actor_boxes(episode)
    actor_by_frame: Dict[int, list] = {}
    for row in actors.to_dict("records"):
        key = (int(row["world_frame"]), int(row["actor_id"]))
        actor_by_frame.setdefault(int(row["world_frame"]), []).append(
            _actor_record(row, provenance_boxes.get(key)))
    traffic_by_frame: Dict[int, list] = {}
    if traffic_path.is_file():
        traffic = _read_parquet(traffic_path, (
            "world_frame", "traffic_light_id", "state", "lights_present",
        ))
        for row in traffic.to_dict("records"):
            traffic_by_frame.setdefault(int(row["world_frame"]), []).append({
                "traffic_light_id": int(row["traffic_light_id"]),
                "state": str(row["state"]),
                "lights_present": bool(row["lights_present"]),
                "affects_ego_available": bool(row.get("affects_ego_available", False)),
                "affects_ego": (None if row.get("affects_ego") is None
                                else bool(row.get("affects_ego"))),
            })
    route_context = {}
    if route_path.is_file():
        with np.load(route_path, allow_pickle=False) as archive:
            for key in ("waypoint_xyz", "waypoint_yaw", "road_id", "lane_id", "command"):
                if key in archive:
                    route_context[key] = np.asarray(archive[key])
    rows = []
    unavailable = {}
    current_actor_ids = []
    current_actor_xyz = []
    current_actor_velocity = []
    current_actor_extents = []
    current_actor_yaw = []
    current_offsets = [0]
    future_actor_ids = []
    future_actor_xyz = []
    future_actor_velocity = []
    future_actor_extents = []
    future_actor_yaw = []
    future_offsets = np.zeros((len(refs), len(horizons) + 1), dtype=np.int64)
    future_world_frames = np.full((len(refs), len(horizons)), -1, dtype=np.int64)
    target_world_frames = np.zeros((len(refs),), dtype=np.int64)
    target_times = np.zeros((len(refs),), dtype=np.float64)
    for sample_index, ref in enumerate(refs.to_dict("records")):
        forward_id = int(ref["model_forward_id"])
        world_frame = int(ref["carla_world_frame"])
        target_time = float(ref["carla_elapsed_seconds"])
        timeline_row = timeline_rows.get(world_frame)
        observer = observer_rows.get(world_frame)
        status = "ready"
        reasons = []
        if timeline_row is None:
            status = "unavailable"
            reasons.append("timeline_frame_missing")
        if observer is None:
            status = "unavailable"
            reasons.append("observer_frame_missing")
        elif not bool(observer["actor_observation_valid"]):
            status = "unavailable"
            reasons.append("actor_observation_invalid")
        actors_now = actor_by_frame.get(world_frame, [])
        # A valid empty actor list is meaningful; invalid observation is not.
        non_ego = [actor for actor in actors_now if not actor["is_ego"]]
        target_world_frames[sample_index] = world_frame
        target_times[sample_index] = target_time
        for actor in non_ego:
            current_actor_ids.append(int(actor["actor_id"]))
            current_actor_xyz.append(actor["bbox_center_world_xyz"])
            current_actor_velocity.append(actor["velocity_xyz"])
            current_actor_extents.append(actor["extent_xyz"])
            current_actor_yaw.append(float(actor["rotation_rpy"][2]))
        current_offsets.append(len(current_actor_ids))
        future_rows = []
        future_masks = []
        for delta in horizons:
            desired = target_time + float(delta)
            index = _nearest_index(frame_time_values, desired, tolerance_seconds)
            if index is None:
                future_rows.append([])
                future_masks.append(False)
                continue
            future_frame = frame_ids_by_time[index]
            future_observer = observer_rows.get(future_frame)
            valid = (future_observer is not None and
                     bool(future_observer["actor_observation_valid"]))
            future_actors = [actor for actor in actor_by_frame.get(future_frame, [])
                             if not actor["is_ego"]] if valid else []
            future_rows.append(future_actors)
            future_masks.append(bool(valid))
            if valid:
                future_world_frames[sample_index, len(future_masks) - 1] = future_frame
                for actor in future_actors:
                    future_actor_ids.append(int(actor["actor_id"]))
                    future_actor_xyz.append(actor["bbox_center_world_xyz"])
                    future_actor_velocity.append(actor["velocity_xyz"])
                    future_actor_extents.append(actor["extent_xyz"])
                    future_actor_yaw.append(float(actor["rotation_rpy"][2]))
            future_offsets[sample_index, len(future_masks)] = len(future_actor_ids)
        if not all(future_masks):
            reasons.append("future_horizon_incomplete")
        if reasons and status == "ready":
            status = "partial"
        state = _timeline_state(timeline_row) if timeline_row is not None else {}
        route_row = {}
        if state and route_context.get("waypoint_xyz") is not None:
            location = np.asarray(state["location"], dtype=np.float32)
            waypoints = np.asarray(route_context["waypoint_xyz"], dtype=np.float32)
            if waypoints.ndim == 2 and len(waypoints):
                index = int(np.argmin(np.sum((waypoints[:, :2] - location[:2][None, :2]) ** 2, axis=1)))
                route_row = {
                    "nearest_waypoint_index": index,
                    "nearest_road_id": (int(route_context["road_id"][index])
                                        if "road_id" in route_context else None),
                    "nearest_lane_id": (int(route_context["lane_id"][index])
                                        if "lane_id" in route_context else None),
                    "nearest_command": (int(route_context["command"][index])
                                        if "command" in route_context else None),
                    "nearest_waypoint_xyz": waypoints[index].tolist(),
                }
        lights = traffic_by_frame.get(world_frame, [])
        traffic_row = {
            "light_count": len(lights),
            "red_count": sum(light["state"].lower() == "red" for light in lights),
            "yellow_count": sum(light["state"].lower() in ("yellow", "orange") for light in lights),
            "green_count": sum(light["state"].lower() == "green" for light in lights),
            "affects_ego_known_count": sum(light["affects_ego_available"] for light in lights),
            "affects_ego_true_count": sum(light["affects_ego"] is True for light in lights),
        }
        if observer is not None and not bool(observer["traffic_observation_valid"]):
            reasons.append("traffic_observation_invalid")
        if observer is not None and not bool(observer["route_observation_valid"]):
            reasons.append("route_observation_invalid")
        row = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": str(meta.get("identity", {}).get("episode_id", episode.name)),
            "sample_id": (str(sample_ids[forward_id]) if sample_ids and forward_id in sample_ids
                          else "{}::forward{:08d}".format(
                              meta.get("identity", {}).get("episode_id", episode.name), forward_id)),
            "model_forward_id": forward_id,
            "agent_step": int(ref["agent_step"]),
            "carla_world_frame": world_frame,
            "carla_elapsed_seconds": target_time,
            "history_forward_ids_json": _json([int(item) for item in ref["history_forward_ids"]]),
            "history_complete": bool(ref["history_complete"]),
            "observer_status": status,
            "observer_reasons_json": _json(sorted(set(reasons))),
            "actor_observation_valid": bool(observer is not None and observer["actor_observation_valid"]),
            "actor_count": (int(observer["actor_count"]) if observer is not None else None),
            "actor_row_count": len(actors_now),
            "actors_json": _json(non_ego),
            "future_horizons_seconds_json": _json([float(value) for value in horizons]),
            "future_actors_json": _json(future_rows),
            "future_valid_mask_json": _json(future_masks),
            "future_complete": bool(all(future_masks)),
            "route_observation_valid": bool(observer is not None and observer["route_observation_valid"]),
            "route_context_json": _json(route_row),
            "traffic_observation_valid": bool(observer is not None and observer["traffic_observation_valid"]),
            "traffic_context_json": _json(traffic_row),
            "ego_state_json": _json(state),
        }
        rows.append(row)
        unavailable[str(forward_id)] = {
            "status": status, "reasons": sorted(set(reasons)),
            "future_complete": bool(all(future_masks)),
        }
    numeric_path = output / "privileged_targets_v1.npz"
    np.savez_compressed(
        numeric_path,
        target_world_frames=target_world_frames,
        target_carla_elapsed_seconds=target_times,
        current_frame_offsets=np.asarray(current_offsets, dtype=np.int64),
        current_actor_ids=np.asarray(current_actor_ids, dtype=np.int64),
        current_actor_world_xyz=np.asarray(current_actor_xyz, dtype=np.float32).reshape((-1, 3)),
        current_actor_bbox_center_world_xyz=np.asarray(current_actor_xyz, dtype=np.float32).reshape((-1, 3)),
        current_actor_velocity_xyz=np.asarray(current_actor_velocity, dtype=np.float32).reshape((-1, 3)),
        current_actor_extent_xyz=np.asarray(current_actor_extents, dtype=np.float32).reshape((-1, 3)),
        current_actor_yaw_deg=np.asarray(current_actor_yaw, dtype=np.float32),
        future_frame_offsets=future_offsets,
        future_world_frames=future_world_frames,
        future_actor_ids=np.asarray(future_actor_ids, dtype=np.int64),
        future_actor_world_xyz=np.asarray(future_actor_xyz, dtype=np.float32).reshape((-1, 3)),
        future_actor_bbox_center_world_xyz=np.asarray(future_actor_xyz, dtype=np.float32).reshape((-1, 3)),
        future_actor_velocity_xyz=np.asarray(future_actor_velocity, dtype=np.float32).reshape((-1, 3)),
        future_actor_extent_xyz=np.asarray(future_actor_extents, dtype=np.float32).reshape((-1, 3)),
        future_actor_yaw_deg=np.asarray(future_actor_yaw, dtype=np.float32),
        future_valid_mask=np.asarray([[bool(value) for value in row]
                                      for row in (json.loads(item["future_valid_mask_json"]) for item in rows)], dtype=np.bool_),
    )
    table_path = output / "privileged_targets_v1.parquet"
    table_sha = _write_parquet(table_path, rows, overwrite=overwrite)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "source_episode": str(episode),
        "source_episode_sha256": _sha256(meta_path),
        "source_files": {
            name: _sha256(episode / name)
            for name in ("episode.json", "timeline.parquet",
                         "actor_state_stream_v1.parquet",
                         "world_observer_index_v1.parquet",
                         "model_input_refs_v1.parquet",
                         "provenance/carla_world_observation_v2.jsonl.zst")
        },
        "output": str(table_path),
        "output_sha256": table_sha,
        "numeric_output": str(numeric_path),
        "numeric_output_sha256": _sha256(numeric_path),
        "sample_count": len(rows),
        "ready_count": sum(row["observer_status"] == "ready" for row in rows),
        "partial_count": sum(row["observer_status"] == "partial" for row in rows),
        "unavailable_count": sum(row["observer_status"] == "unavailable" for row in rows),
        "future_complete_count": sum(bool(row["future_complete"]) for row in rows),
        "horizons_seconds": [float(value) for value in horizons],
        "source_of_truth": "immutable_raw_world_observer_actor_timeline_traffic_route",
        "dynamic_actor_scope": True,
        "static_level_boxes_available": False,
        "native_detection_parity": False,
        "native_detection_parity_reason": "raw observer lacks official static level boxes and visibility/LiDAR filtering",
        "bbox_provenance_available": bool(provenance_meta.get("available", False)),
        "bbox_provenance_meta": provenance_meta,
        "bbox_provenance_coverage_count": sum(bool(actor.get("bbox_provenance_complete")) for row in rows for actor in json.loads(row["actors_json"])),
        "bbox_provenance_total_count": sum(len(json.loads(row["actors_json"])) for row in rows),
        "fail_closed": True,
    }
    (output / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "status.json").write_text(
        json.dumps(unavailable, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def derive_batch_privileged_targets(
    batch_root: Path,
    output_root: Path,
    *,
    sample_manifest: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Derive a sample-indexed target table from immutable raw episodes.

    ``sample_manifest`` is required for production use.  It selects exact
    ``(episode_id, target_forward_id)`` pairs and prevents all raw forwards
    from silently entering training.
    """
    import pandas as pd
    batch_root = Path(batch_root).resolve(strict=True)
    output_root = Path(output_root).resolve()
    episodes = {
        path.parent.name: path.parent
        for path in batch_root.rglob("episode.json")
    }
    if not episodes:
        raise FileNotFoundError("no episodes under {}".format(batch_root))
    if sample_manifest is None:
        raise ValueError("sample_manifest is required for sample-driven target derivation")
    manifest = pd.read_parquet(Path(sample_manifest))
    required = {"episode_id", "target_forward_id", "sample_id"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError("sample manifest missing columns: {}".format(missing))
    selected = {}
    for row in manifest.to_dict("records"):
        episode_id = str(row["episode_id"])
        if episode_id not in episodes:
            continue
        key = int(row["target_forward_id"])
        if (episode_id, key) in selected:
            raise ValueError("duplicate sample identity: {}:{}".format(episode_id, key))
        selected[(episode_id, key)] = str(row["sample_id"])
    if not selected:
        raise ValueError("sample manifest selects no raw episodes")

    for episode_id in sorted({key[0] for key in selected}):
        require_episode_official_map(episodes[episode_id])

    rows, results = [], []
    for episode_id in sorted({key[0] for key in selected}):
        episode = episodes[episode_id]
        forward_to_sample = {
            forward: sample_id
            for (current_episode, forward), sample_id in selected.items()
            if current_episode == episode_id
        }
        target_dir = output_root / "samples" / episode_id
        try:
            result = derive_privileged_targets(
                episode, target_dir, overwrite=overwrite,
                selected_forward_ids=sorted(forward_to_sample),
                sample_ids=forward_to_sample,
            )
        except Exception as exc:
            result = {
                "schema_version": SCHEMA_VERSION,
                "source_episode": str(episode),
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc), "sample_count": 0,
            }
        results.append(result)
        target_path = target_dir / "privileged_targets_v1.parquet"
        if target_path.is_file():
            episode_rows = pd.read_parquet(target_path).to_dict("records")
            for row in episode_rows:
                row["derived_target_ref"] = str(target_path)
                row["derived_numeric_target_ref"] = str(target_dir / "privileged_targets_v1.npz")
                rows.append(row)
    aggregate = output_root / "manifests" / "privileged_targets_v1.parquet"
    aggregate_sha = _write_parquet(aggregate, rows, overwrite=overwrite)
    errors = [result for result in results if result.get("status") == "ERROR"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "source_batch": str(batch_root),
        "source_sample_manifest": str(Path(sample_manifest).resolve()),
        "source_sample_manifest_sha256": _sha256(Path(sample_manifest)),
        "output_root": str(output_root), "aggregate": str(aggregate),
        "aggregate_sha256": aggregate_sha,
        "episode_count": len(episodes),
        "selected_episode_count": len(results),
        "episode_success_count": len(results) - len(errors),
        "episode_error_count": len(errors),
        "sample_count": len(rows),
        "selected_sample_count": len(selected),
        "ready_count": sum(row["observer_status"] == "ready" for row in rows),
        "partial_count": sum(row["observer_status"] == "partial" for row in rows),
        "unavailable_count": sum(row["observer_status"] == "unavailable" for row in rows),
        "future_complete_count": sum(bool(row["future_complete"]) for row in rows),
        "errors": errors, "immutable_raw_unchanged": True, "fail_closed": True,
        "selection_policy": "sample_manifest_exact_episode_and_target_forward_id",
    }
    (output_root / "manifests" / "privileged_targets_v1.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return summary


def _parquet_actor_rows(stream: Path) -> dict:
    """Legacy helper retained for the existing one-episode NPZ export."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow required to read actor_state_stream_v1.parquet") from exc
    by_step = {}
    required = ("agent_step", "carla_elapsed_seconds", "actor_id",
                "x", "y", "z", "vel_x", "vel_y", "vel_z",
                "bbox_extent_x", "bbox_extent_y", "bbox_extent_z")
    table = pq.read_table(stream)
    missing = [name for name in required if name not in table.schema.names]
    if missing:
        raise ValueError("actor state stream missing required numeric columns: {}".format(
            ",".join(missing)))
    for row in table.to_pylist():
        actor = {"actor_id": int(row["actor_id"]),
                 "carla_elapsed_seconds": float(row["carla_elapsed_seconds"])}
        actor["location"] = {axis: float(row[axis]) for axis in ("x", "y", "z")}
        actor["velocity"] = {axis: float(row["vel_" + axis]) for axis in ("x", "y", "z")}
        actor["bounding_box"] = {"extent": {
            axis: float(row["bbox_extent_" + axis]) for axis in ("x", "y", "z")}}
        by_step.setdefault(int(row["agent_step"]), []).append(actor)
    return by_step



def derive_privileged(ep: Path, out: Path) -> Dict[str, Any]:
    """Legacy dense NPZ export retained for the UniAD episode builder.

    The richer per-forward contract is privileged_targets_v1.parquet;
    this compact NPZ is kept as a derived compatibility artifact only.
    """
    require_episode_official_map(ep)
    parquet = Path(ep) / "actor_state_stream_v1.parquet"
    if not parquet.is_file():
        return {"available": False, "reason": "actor_state_stream_v1.parquet unavailable"}
    if not parquet.stat().st_size:
        raise ValueError("actor_state_stream_v1.parquet is empty")
    by_step = _parquet_actor_rows(parquet)
    frame_steps = sorted(by_step)
    if not frame_steps:
        raise ValueError("actor state stream contains no actor rows")
    actors_by_step = {
        step: {int(actor["actor_id"]): actor for actor in actors}
        for step, actors in by_step.items()
    }
    flat_ids, flat_pos, flat_vel, flat_extent, offsets = [], [], [], [], [0]
    for step in frame_steps:
        for actor in by_step[step]:
            flat_ids.append(int(actor["actor_id"]))
            flat_pos.append([float(actor["location"][key]) for key in ("x", "y", "z")])
            flat_vel.append([float(actor["velocity"][key]) for key in ("x", "y", "z")])
            flat_extent.append([
                float(actor["bounding_box"]["extent"][key])
                for key in ("x", "y", "z")
            ])
        offsets.append(len(flat_ids))
    horizons = tuple(DEFAULT_HORIZONS)
    frame_times = [float(by_step[step][0]["carla_elapsed_seconds"])
                   for step in frame_steps]
    if any(next_time <= current_time
           for current_time, next_time in zip(frame_times, frame_times[1:])):
        raise ValueError("actor state elapsed timestamps must be strictly increasing")

    def step_at_time(target: float) -> Optional[int]:
        index = int(np.searchsorted(np.asarray(frame_times), target, side="left"))
        candidates = [candidate for candidate in (index - 1, index)
                      if 0 <= candidate < len(frame_times)]
        if not candidates:
            return None
        selected = min(candidates, key=lambda candidate:
                       abs(frame_times[candidate] - target))
        return (frame_steps[selected]
                if abs(frame_times[selected] - target) <= 0.026 else None)

    future, future_valid = [], []
    for step in frame_steps:
        for actor in by_step[step]:
            actor_id = int(actor["actor_id"])
            trajectory, mask = [], []
            base_time = float(actor["carla_elapsed_seconds"])
            for delta in horizons:
                future_step = step_at_time(base_time + float(delta))
                match = (actors_by_step.get(future_step, {}).get(actor_id)
                         if future_step is not None else None)
                if match is None:
                    trajectory.append([0.0, 0.0, 0.0])
                    mask.append(False)
                else:
                    trajectory.append([
                        float(match["location"][key])
                        for key in ("x", "y", "z")
                    ])
                    mask.append(True)
            future.append(trajectory)
            future_valid.append(mask)
    Path(out).mkdir(parents=True, exist_ok=True)
    output = Path(out) / "privileged_gt_v1.npz"
    np.savez_compressed(
        output,
        actor_ids=np.asarray(flat_ids, dtype=np.int64),
        positions=np.asarray(flat_pos, dtype=np.float32),
        velocities=np.asarray(flat_vel, dtype=np.float32),
        box_extents=np.asarray(flat_extent, dtype=np.float32),
        frame_steps=np.asarray(frame_steps, dtype=np.int64),
        frame_offsets=np.asarray(offsets, dtype=np.int64),
        future_positions=np.asarray(future, dtype=np.float32),
        future_valid_mask=np.asarray(future_valid, dtype=np.bool_),
    )
    return {
        "available": True,
        "source_format": "parquet",
        "frame_count": len(frame_steps),
        "actor_state_count": len(flat_ids),
        "future_horizon_seconds": list(horizons),
        "output": str(output),
        "output_sha256": _sha256(output),
    }
