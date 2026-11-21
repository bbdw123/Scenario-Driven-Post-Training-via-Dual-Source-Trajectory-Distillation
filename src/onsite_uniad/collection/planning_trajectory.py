"""Convert the single-mode UniAD ego plan into the shared v4 scorer contract.

UniAD emits six LiDAR-frame waypoints at 0.5 s intervals.  This adapter only
changes representation: it adds the current origin, swaps axes into CARLA ego
``x-forward, y-right`` coordinates, and linearly samples the same polyline at
10 Hz.  It does not run the network again or create extra planning modes.
"""
from __future__ import annotations

import math
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from src.onsite_common.teacher.contracts import TeacherProposal, TeacherProposalBatch
from src.onsite_common.teacher.contracts import TeacherScorerAdapter
from src.onsite_common.teacher.candidate_capture import scorer_config_sha256
from src.onsite_common.teacher.context_snapshot import (
    canonical_score_context, score_context_sha256,
)
from src.onsite_common.teacher.v4.generator import (
    COORDINATE_FRAME,
    headings_from_xy,
)

_UNIAD_TIMES_S = np.arange(0.5, 3.0 + 1e-9, 0.5, dtype=np.float64)


def uniad_plan_to_scorer_batch(
    plan: Sequence[Sequence[float]],
    *,
    world_frame: int,
    timestamp: float,
    dt_s: float = 0.1,
) -> TeacherProposalBatch:
    """Return one dense student proposal suitable for the v4 proxy scorer.

    The returned batch contains exactly one proposal because the UniAD planning
    head is single-mode.  ``speed_profile`` is derived from the predicted
    polyline itself; current measured ego speed remains separate state evidence.
    """
    if isinstance(world_frame, bool) or not isinstance(world_frame, int) or world_frame < 0:
        raise ValueError("UniAD plan requires a nonnegative integer world_frame")
    if isinstance(timestamp, bool) or not math.isfinite(float(timestamp)):
        raise ValueError("UniAD plan requires a finite timestamp")
    if not math.isfinite(float(dt_s)) or not math.isclose(float(dt_s), 0.1, abs_tol=1e-9):
        raise ValueError("UniAD v4 scoring requires dt_s=0.1")

    sparse = np.asarray(plan, dtype=np.float64)
    if sparse.shape != (6, 2) or not np.isfinite(sparse).all():
        raise ValueError("UniAD single-mode plan must be finite 6x2")

    # UniAD/PID: [lateral-right, longitudinal-forward].
    # Shared scorer: [CARLA ego x-forward, y-right].
    carla_sparse = sparse[:, [1, 0]]
    source_times = np.concatenate(([0.0], _UNIAD_TIMES_S))
    source_xy = np.vstack((np.zeros((1, 2), dtype=np.float64), carla_sparse))
    dense_times = np.arange(0.0, 3.0 + 1e-9, float(dt_s), dtype=np.float64)
    dense_xy = np.column_stack(
        [np.interp(dense_times, source_times, source_xy[:, axis]) for axis in range(2)]
    )

    segment_lengths = np.linalg.norm(np.diff(dense_xy, axis=0), axis=1)
    arclength = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    speeds = np.gradient(arclength, dense_times)
    if not np.isfinite(speeds).all() or np.any(speeds < -1e-9):
        raise ValueError("UniAD dense plan produced invalid derived speed")
    speeds = np.maximum(speeds, 0.0)
    trajectory = dense_xy.tolist()
    headings = headings_from_xy(trajectory, initial_heading_rad=0.0)

    proposal = TeacherProposal(
        proposal_id="student",
        trajectory=trajectory,
        speed_profile=speeds.tolist(),
        source="uniad_single_mode_plan",
        timestamp=float(timestamp),
        metadata={
            "world_frame": world_frame,
            "coordinate_frame": COORDINATE_FRAME,
            "relative_timestamps_s": dense_times.tolist(),
            "heading_rad": headings,
            "generator_version": "uniad_plan_adapter_v1",
            "native_uniad_plan": True,
            "source_sample_times_s": _UNIAD_TIMES_S.tolist(),
            "resampling": "piecewise_linear",
            "speed_source": "predicted_polyline_arclength",
        },
    )
    return TeacherProposalBatch(
        proposals=(proposal,),
        timestamp=float(timestamp),
        source="uniad_single_mode_plan",
    )


def score_uniad_plan(
    plan: Sequence[Sequence[float]],
    scorer: TeacherScorerAdapter,
    *,
    world_frame: int,
    agent_step: int,
    timestamp: float,
    privileged_state: Mapping[str, Any],
    scenario_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Score the student plan with the exact proxy used for Teacher candidates."""
    if isinstance(agent_step, bool) or not isinstance(agent_step, int) or agent_step < 0:
        raise ValueError("student trajectory score requires nonnegative agent_step")
    batch = uniad_plan_to_scorer_batch(
        plan, world_frame=world_frame, timestamp=timestamp
    )
    result = scorer.score(batch, privileged_state, scenario_context, reject_hard_constraints=False)
    if (result.scorer_namespace == "competition_v1" or len(result.scores) != 1
            or result.scores[0].proposal_id != "student"):
        raise ValueError("student scorer returned a mismatched or official result")
    raw_score = result.scores[0]
    if (raw_score.scorer_namespace != result.scorer_namespace
            or raw_score.scorer_version != result.scorer_version):
        raise ValueError("student score identity differs from score batch")
    score = raw_score
    if (not score.valid or score.total_score is None
            or not math.isfinite(float(score.total_score))
            or score.hard_rejection_reason is not None):
        raise ValueError("Student scoring must return a finite unfiltered total")
    violations = score.diagnostics.get("hard_constraint_violations", [])
    hard_constraint_reason = violations[0] if violations else None
    proposal = batch.proposals[0]
    dense = np.asarray(proposal.trajectory, dtype=np.float32)
    shared_context = canonical_score_context(
        privileged_state, scenario_context, world_frame=world_frame, timestamp=timestamp
    )
    context_bytes = json.dumps(
        {
            "proposal": {
                "trajectory": proposal.trajectory,
                "speed_profile": proposal.speed_profile,
                "metadata": proposal.metadata,
            },
            "privileged_state": privileged_state,
            "scenario_context": scenario_context,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "world_frame": world_frame,
        "agent_step": agent_step,
        "carla_elapsed_seconds": float(timestamp),
        "trajectory_sha256": hashlib.sha256(dense.tobytes()).hexdigest(),
        "input_context_sha256": hashlib.sha256(context_bytes).hexdigest(),
        "scoring_context_sha256": score_context_sha256(shared_context),
        "scorer_config_sha256": scorer_config_sha256(scorer),
        "trajectory_adapter_version": "uniad_plan_adapter_v1",
        "score_total": float(score.total_score) if score.total_score is not None else None,
        "component_scores": dict(score.component_scores),
        "score_valid": bool(score.valid),
        "hard_rejection_reason": score.hard_rejection_reason,
        "student_hard_constraint_reason": hard_constraint_reason,
        "student_score_policy": "competition_v1_aligned_proxy_v1",
        "diagnostics": dict(score.diagnostics),
        "scorer_namespace": score.scorer_namespace,
        "scorer_version": score.scorer_version,
    }
