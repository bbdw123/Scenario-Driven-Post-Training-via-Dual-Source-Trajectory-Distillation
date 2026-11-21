"""Canonical NPZ scorer context plus a separate human-readable raw audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...data_contract.raw.storage import write_npz_strict
from ...teacher.context_snapshot import verify_score_context

_SIGNAL_CODES = {"none": 0, "green": 1, "yellow": 2, "red": 3}


def write_teacher_context(
    stage: Path, step: int, snapshot: Mapping[str, Any], digest: str,
    *, world_frame: int, timestamp: float,
) -> dict[str, Any]:
    """Persist numeric views and exact trajectory-independent context in NPZ.

    The uint8 UTF-8 payload preserves categorical and double-precision inputs
    omitted by numeric views; provenance JSON is audit-only.
    """
    context = verify_score_context(
        snapshot, digest, world_frame=world_frame, timestamp=timestamp)
    scenario = context["scenario_context"]
    state = context["privileged_state"]
    route = scenario["route"]
    traffic = scenario["traffic"]
    actors = scenario["actors"]
    canonical_bytes = json.dumps(context, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False).encode("utf-8")
    if hashlib.sha256(canonical_bytes).hexdigest() != digest:
        raise ValueError("canonical scorer context bytes differ from supplied SHA-256")
    arrays = {
        "canonical_scorer_context_utf8": np.frombuffer(canonical_bytes, dtype=np.uint8),
        "world_frame": np.asarray(world_frame, dtype=np.int64),
        "carla_elapsed_seconds": np.asarray(timestamp, dtype=np.float64),
        "actor_count": np.asarray(len(actors), dtype=np.int32),
        "time_offsets_s": np.asarray(traffic["relative_timestamps_s"], dtype=np.float32),
        "route_centerline_xy": np.asarray(route["centerline_xy"], dtype=np.float32),
        "route_legal_half_width_m": np.asarray(route["legal_half_width_m"], dtype=np.float32),
        "route_expected_progress_m": np.asarray(route["expected_progress_m"], dtype=np.float32),
        "ego_speed_mps": np.asarray(state["ego_speed_mps"], dtype=np.float32),
        "ego_half_length_m": np.asarray(scenario["ego_half_length_m"], dtype=np.float32),
        "ego_half_width_m": np.asarray(scenario["ego_half_width_m"], dtype=np.float32),
        "traffic_signal_codes": np.asarray(
            [_SIGNAL_CODES[name] for name in traffic["signal_states"]], dtype=np.uint8),
        "traffic_stop_line_valid": np.asarray(
            traffic["stop_line_progress_m"] is not None, dtype=np.uint8),
        "traffic_stop_line_progress_m": np.asarray(
            traffic["stop_line_progress_m"] if traffic["stop_line_progress_m"] is not None
            else 0.0, dtype=np.float32),
    }
    if actors:
        arrays.update({
            "actor_ids": np.asarray([actor["actor_id"] for actor in actors], dtype=np.int32),
            "forecast_xy": np.asarray(
                [actor["positions_xy"] for actor in actors], dtype=np.float32),
            "forecast_heading_rad": np.asarray(
                [actor["heading_rad"] for actor in actors], dtype=np.float32),
            "forecast_half_length_m": np.asarray(
                [actor["half_length_m"] for actor in actors], dtype=np.float32),
            "forecast_half_width_m": np.asarray(
                [actor["half_width_m"] for actor in actors], dtype=np.float32),
        })
    target = Path(stage) / "teacher_context" / "{:08d}.npz".format(step)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_npz_strict(target, arrays)
    return {
        "agent_step": step, "carla_world_frame": world_frame,
        "carla_elapsed_seconds": timestamp,
        "scoring_context_sha256": digest,
        "numeric_context_ref": str(target.relative_to(stage)),
        "schema_version": "teacher_score_context_storage_v2",
        "canonical_replay_available": True,
    }


def read_teacher_context(path: Path, digest: str, *, world_frame: int,
                         timestamp: float) -> dict[str, Any]:
    """Read trajectory-independent context; explicit old v1 bytes stay readable."""
    with np.load(path, allow_pickle=False) as stored:
        new = "canonical_scorer_context_utf8" in stored.files
        old = "canonical_scorer_input_utf8" in stored.files
        if not new and not old:
            raise ValueError("legacy numeric Teacher context has no exact scorer context bytes")
        if new and old:
            raise ValueError("Teacher context has ambiguous canonical byte fields")
        # v1 is a bounded immutable format, never a fallback for malformed v2.
        encoded = stored["canonical_scorer_context_utf8" if new
                         else "canonical_scorer_input_utf8"]
        if encoded.dtype != np.uint8 or encoded.ndim != 1 or encoded.size == 0:
            raise ValueError("canonical Teacher scorer bytes must be nonempty uint8")
        raw = encoded.tobytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Teacher context NPZ scorer SHA-256 mismatch")
    snapshot = json.loads(raw.decode("utf-8"))
    return verify_score_context(snapshot, digest, world_frame=world_frame,
                                timestamp=timestamp)
