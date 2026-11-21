"""Serialize same-frame candidate proxy evidence for the shared raw collector.

This is diagnostic data. It never supplies a formal Teacher target or changes
vehicle control. The episode writer keeps the proposal NPZ and score Parquet
separate from teacher/<step>.npz.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .contracts import (TeacherPolicyAdapter, TeacherProposalBatch, TeacherScoreBatch,
                        TeacherScorerAdapter, strict_json_mapping)
from .context_snapshot import (
    canonical_score_context, score_context_sha256, verify_score_context)

def scorer_config_sha256(scorer: TeacherScorerAdapter) -> str:
    """Hash only the validated scorer parameters, independent of generator."""
    config = getattr(scorer, "config", None)
    if not is_dataclass(config):
        raise ValueError("Teacher scorer needs a dataclass config for replay")
    encoded = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


LIVE_SCORE_SIDECAR_NAME = "teacher_v4_live_scores_v1.jsonl"
LIVE_SCORE_SCHEMA_VERSION = "teacher_v4_live_scores_v2"
LEGACY_LIVE_SCORE_SCHEMA_VERSION = "teacher_v4_live_scores_v1"


def candidate_capture_payload(
    proposals: TeacherProposalBatch,
    scores: TeacherScoreBatch,
    *,
    agent_step: int,
    world_frame: int,
    carla_elapsed_seconds: float,
    privileged_state: Mapping[str, Any],
    route_context: Mapping[str, Any],
    scenario_context: Mapping[str, Any],
    proposal_config_sha256: Optional[str],
    scorer_config_digest: Optional[str] = None,
) -> dict[str, Any]:
    """Build the optional EpisodeCollector.observe(teacher_candidates=...) payload.

    The caller must have run the registered scorer on these exact proposals and
    same-frame context. Missing or rejected scores remain explicit nulls in the
    Parquet table; they are never interpreted as zero or official points.
    """
    if scores.scorer_namespace == "competition_v1":
        raise ValueError("candidate proxy cannot claim the official competition score")
    if isinstance(agent_step, bool) or not isinstance(agent_step, int) or agent_step < 0:
        raise ValueError("candidate capture requires nonnegative agent_step")
    if isinstance(world_frame, bool) or not isinstance(world_frame, int) or world_frame < 0:
        raise ValueError("candidate capture requires nonnegative world_frame")
    timestamp = float(carla_elapsed_seconds)
    if not math.isfinite(timestamp) or not math.isclose(timestamp, float(proposals.timestamp), abs_tol=1e-5):
        raise ValueError("candidate capture timestamp differs from proposals")
    if not proposals.proposals or len(proposals.proposals) != len(scores.scores):
        raise ValueError("every candidate requires one score record")
    ids = [item.proposal_id for item in proposals.proposals]
    if len(set(ids)) != len(ids) or ids != [item.proposal_id for item in scores.scores]:
        raise ValueError("candidate score order or identity differs from proposals")
    versions = {str(item.metadata.get("generator_version")) for item in proposals.proposals}
    seeds = {item.metadata.get("candidate_seed") for item in proposals.proposals}
    if len(versions) != 1 or "None" in versions or len(seeds) != 1:
        raise ValueError("candidate generator version and seed must agree")
    for item in proposals.proposals:
        if (item.metadata.get("world_frame") != world_frame or item.timestamp is None
                or not math.isclose(float(item.timestamp), timestamp, abs_tol=1e-5)):
            raise ValueError("candidate proposal does not match the observed world frame")
    score_diagnostics = []
    for score in scores.scores:
        if (score.scorer_namespace != scores.scorer_namespace
                or score.scorer_version != scores.scorer_version):
            raise ValueError("candidate score namespace/version differs from score batch")
        if score.valid != (score.total_score is not None):
            raise ValueError("candidate score validity and nullable total disagree")
        if not score.valid and not score.hard_rejection_reason:
            raise ValueError("rejected candidate requires a reason")
        if score.total_score is not None and not math.isfinite(float(score.total_score)):
            raise ValueError("candidate total score must be finite")
        if any(not math.isfinite(float(value)) for value in score.component_scores.values()):
            raise ValueError("candidate component scores must be finite")
        score_diagnostics.append(strict_json_mapping(
            score.diagnostics, label="candidate diagnostics"))
    try:
        trajectories = np.asarray([item.trajectory for item in proposals.proposals], dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("candidate trajectories must share a numeric shape") from exc
    if trajectories.ndim != 3 or trajectories.shape[2] != 2 or not np.isfinite(trajectories).all():
        raise ValueError("candidate trajectories must be finite N x T x 2")
    if scenario_context.get("world_frame") != world_frame or privileged_state.get("world_frame") != world_frame:
        raise ValueError("candidate context world_frame differs from observed frame")
    if any(not math.isclose(float(context.get("timestamp")), timestamp, abs_tol=1e-5)
           for context in (privileged_state, scenario_context)):
        raise ValueError("candidate context timestamp differs from observed frame")
    score_context = canonical_score_context(
        privileged_state, scenario_context, world_frame=world_frame,
        timestamp=timestamp)
    score_context_digest = score_context_sha256(score_context)
    source = {
        "privileged_state": privileged_state,
        "route_context": route_context,
        "scenario_context": scenario_context,
        "proposals": [{"proposal_id": item.proposal_id, "trajectory": item.trajectory,
                       "speed_profile": item.speed_profile, "metadata": item.metadata}
                      for item in proposals.proposals],
    }
    source_bytes = json.dumps(source, sort_keys=True, separators=(",", ":"),
                              allow_nan=False).encode("utf-8")
    rows = [{
        "proposal_id": score.proposal_id,
        "total_score": score.total_score,
        "component_scores": dict(score.component_scores),
        "valid": score.valid,
        "hard_rejection_reason": score.hard_rejection_reason,
        "scorer_namespace": score.scorer_namespace,
        "scorer_version": score.scorer_version,
        "diagnostics": diagnostic,
    } for score, diagnostic in zip(scores.scores, score_diagnostics)]
    return {
        "candidate_trajectories": trajectories,
        "candidate_ids": ids,
        "candidate_score_records": rows,
        "scoring_context": score_context,
        "candidate_score_audit": {
            "agent_step": agent_step,
            "world_frame": world_frame,
            "carla_elapsed_seconds": timestamp,
            "generator_version": "{}:{}".format(proposals.source, versions.pop()),
            "candidate_seed": seeds.pop(),
            "input_context_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "scoring_context_sha256": score_context_digest,
            "proposal_config_sha256": proposal_config_sha256,
            "scorer_config_sha256": scorer_config_digest,
        },
    }


def score_candidate_frame(
    generator: TeacherPolicyAdapter,
    scorer: TeacherScorerAdapter,
    *,
    agent_step: int,
    world_frame: int,
    carla_elapsed_seconds: float,
    privileged_state: Mapping[str, Any],
    route_context: Mapping[str, Any],
    generation_context: Mapping[str, Any],
    scoring_context: Mapping[str, Any],
    proposal_config_sha256: Optional[str],
) -> dict[str, Any]:
    """One reusable version-independent candidate generation/scoring entrypoint."""
    proposals = generator.propose(privileged_state, route_context, generation_context)
    scores = scorer.score(proposals, privileged_state, scoring_context)
    return candidate_capture_payload(
        proposals, scores, agent_step=agent_step, world_frame=world_frame,
        carla_elapsed_seconds=carla_elapsed_seconds,
        privileged_state=privileged_state, route_context=route_context,
        scenario_context=scoring_context, proposal_config_sha256=proposal_config_sha256,
        scorer_config_digest=scorer_config_sha256(scorer),
    )


def json_compatible(value: Any) -> Any:
    """Convert a validated diagnostic payload to strict JSON primitives."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): json_compatible(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(child) for child in value]
    return value


def live_score_sidecar_row(
    *,
    agent_step: int,
    world_frame: int,
    carla_elapsed_seconds: float,
    teacher_candidate_evidence: Mapping[str, Any],
    scoring_context: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Bind Teacher candidate evidence to one exact scorer context.

    Student qS is recomputed from the same pinned scorer when the derived
    training view is built; it is not a second raw score table or label.
    """
    candidate = strict_json_mapping(
        json_compatible(teacher_candidate_evidence), label="Teacher score evidence")
    candidate = dict(candidate)
    audit = candidate.get("candidate_score_audit")
    if not isinstance(audit, Mapping):
        raise ValueError("live v4 score sidecar requires candidate_score_audit")
    context = scoring_context if scoring_context is not None else candidate.get("scoring_context")
    if context is None:
        raise ValueError("live v4 score sidecar requires full scoring context")
    digest = audit.get("scoring_context_sha256")
    context = verify_score_context(
        context, digest, world_frame=world_frame, timestamp=carla_elapsed_seconds)
    score_rows = candidate.get("candidate_score_records")
    if not isinstance(score_rows, list) or not score_rows:
        raise ValueError("live v4 score sidecar requires candidate score records")
    candidate.pop("scoring_context", None)
    elapsed = audit.get("carla_elapsed_seconds")
    if (audit.get("agent_step") != agent_step
            or audit.get("world_frame") != world_frame
            or isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
            or not math.isclose(float(elapsed), float(carla_elapsed_seconds), abs_tol=1e-5)):
        raise ValueError("live v4 score identity differs from heavy frame")
    return {
        "schema_version": LIVE_SCORE_SCHEMA_VERSION,
        "agent_step": agent_step,
        "world_frame": world_frame,
        "carla_elapsed_seconds": float(carla_elapsed_seconds),
        "scoring_context": context,
        "scoring_context_sha256": digest,
        "teacher_candidate_evidence": candidate,
    }


def read_live_score_sidecar(path: Path) -> list[dict[str, Any]]:
    """Read the strict heavy-frame score stream without filling gaps."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid v4 score JSONL at {}:{}".format(
                    source, line_number)) from exc
            if (not isinstance(row, Mapping) or row.get("schema_version") not in
                    (LIVE_SCORE_SCHEMA_VERSION, LEGACY_LIVE_SCORE_SCHEMA_VERSION)):
                raise ValueError("unsupported live v4 score row")
            step, frame = row.get("agent_step"), row.get("world_frame")
            elapsed = row.get("carla_elapsed_seconds")
            if (isinstance(step, bool) or not isinstance(step, int) or step < 0
                    or isinstance(frame, bool) or not isinstance(frame, int) or frame < 0
                    or isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                    or not math.isfinite(float(elapsed))):
                raise ValueError("invalid live v4 score frame identity")
            if rows and (step <= rows[-1]["agent_step"]
                         or frame <= rows[-1]["world_frame"]
                         or float(elapsed) <= rows[-1]["carla_elapsed_seconds"]):
                raise ValueError("live v4 score frames must increase")
            if row["schema_version"] == LEGACY_LIVE_SCORE_SCHEMA_VERSION:
                # Historical immutable v1 rows contain only proposal-inclusive
                # hashes. They remain readable evidence, never rescorable input.
                legacy = dict(row)
                legacy["score_context_available"] = False
                rows.append(legacy)
                continue
            rows.append(live_score_sidecar_row(
                agent_step=step, world_frame=frame,
                carla_elapsed_seconds=float(elapsed),
                teacher_candidate_evidence=row.get("teacher_candidate_evidence", {}),
                scoring_context=row.get("scoring_context"),
            ))
    if not rows:
        raise ValueError("live v4 score sidecar is empty")
    return rows


def join_live_scores_to_metric(
    sidecar_rows: Sequence[Mapping[str, Any]],
    metric_rows: Sequence[Mapping[str, Any]],
) -> dict[int, Mapping[str, Any]]:
    """Match one v4 score row to every captured heavy metric frame."""
    by_frame = {int(row["world_frame"]): row for row in sidecar_rows}
    if len(by_frame) != len(sidecar_rows):
        raise ValueError("live v4 score sidecar has duplicate world frames")
    metric_by_frame = {}
    expected_heavy = set()
    for metric in metric_rows:
        frame = metric.get("carla_world_frame", metric.get("world_frame"))
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise ValueError("metric row lacks integer CARLA world frame")
        if frame in metric_by_frame:
            raise ValueError("metric stream has duplicate CARLA world frame")
        metric_by_frame[frame] = metric
        if metric.get("heavy_capture_index") is not None:
            expected_heavy.add(frame)
    if set(by_frame) != expected_heavy:
        raise ValueError("live v4 scores do not match every captured heavy frame")
    for frame, row in by_frame.items():
        metric = metric_by_frame[frame]
        if (metric.get("agent_step") != row["agent_step"]
                or not math.isclose(float(metric.get("carla_elapsed_seconds")),
                                    float(row["carla_elapsed_seconds"]), abs_tol=1e-5)):
            raise ValueError("live v4 score/metric frame identity mismatch")
    return by_frame
