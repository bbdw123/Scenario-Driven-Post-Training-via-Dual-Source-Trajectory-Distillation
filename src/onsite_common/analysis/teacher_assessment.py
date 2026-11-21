"""Score a student's observed plan with a registered Teacher scorer.

A score is a derived diagnostic. The raw CARLA episode and official competition
results remain immutable. Missing world context is an explicit null, while a
claimed-complete but malformed context raises instead of manufacturing safety.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from src.onsite_common.data_contract.raw.storage import write_parquet_zstd
from src.onsite_common.teacher.contracts import (
    TeacherProposal, TeacherProposalBatch, TeacherScorerAdapter,
)

ROOT = Path(__file__).resolve().parents[3]
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plan_and_digest(plan: Any) -> tuple[np.ndarray, str]:
    array = np.asarray(plan, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] < 2:
        raise ValueError("student plan must be a nonempty Nx2 trajectory")
    if not np.isfinite(array).all():
        raise ValueError("student plan must be finite")
    return array, hashlib.sha256(array.tobytes()).hexdigest()


@dataclass(frozen=True)
class StudentScoreContext:
    """Explicit, verified conversion of one UniAD plan to the scorer's frame."""

    proposal: TeacherProposal
    privileged_state: Mapping[str, Any]
    scenario_context: Mapping[str, Any]
    source_plan_sha256: str


ContextProvider = Callable[[Mapping[str, Any]], Optional[StudentScoreContext]]


def assess_student_frame(frame: Mapping[str, Any], *, teacher_version: str,
                         generator_version: str, scorer: Optional[TeacherScorerAdapter] = None,
                         context: Optional[StudentScoreContext] = None) -> dict[str, Any]:
    """Return one schema row; score only if one same-frame context is complete."""
    plan, digest = _plan_and_digest(frame["plan"])
    world = frame.get("carla_world_frame")
    step = int(frame["agent_step"])
    timestamp = float(frame["carla_elapsed_seconds"])
    if not math.isfinite(timestamp) or step < 0:
        raise ValueError("invalid student frame identity")
    if world is not None:
        world = int(world)
    namespace = getattr(scorer, "namespace", "not_scored")
    version = getattr(scorer, "version", "not_scored")
    if namespace == "competition_v1":
        raise ValueError("Teacher candidate proxy cannot claim official competition_v1")
    row = {
        "episode_id": str(frame["episode_id"]),
        "agent_step": step,
        "carla_world_frame": world,
        "carla_elapsed_seconds": timestamp,
        "student_trajectory_sha256": digest,
        "student_coordinate_frame": "uniad_native_x_lateral_y_forward",
        "teacher_version": str(teacher_version),
        "generator_version": str(generator_version),
        "evaluator_namespace": str(namespace),
        "scorer_namespace": str(namespace),
        "scorer_version": str(version),
        "scorer_available": scorer is not None,
        "score_valid": False,
        "score_total": None,
        "component_scores_json": None,
        "unavailable_reason": None,
        "input_context_sha256": None,
    }
    if scorer is None:
        row["unavailable_reason"] = "teacher_has_no_registered_trajectory_scorer"
        return row
    if context is None:
        row["unavailable_reason"] = "same_frame_world_context_unavailable"
        return row
    if world is None or context.source_plan_sha256 != digest:
        raise ValueError("score context does not match the source student plan/world frame")
    proposal = context.proposal
    scenario = context.scenario_context
    if (proposal.proposal_id != "student" or proposal.timestamp is None
            or abs(float(proposal.timestamp) - timestamp) > 1e-5
            or proposal.metadata.get("world_frame") != world
            or scenario.get("world_frame") != world
            or abs(float(scenario["timestamp"]) - timestamp) > 1e-5
            or scenario.get("coordinate_frame") != "carla_ego_x_forward_y_right"
            or scenario.get("context_complete") is not True):
        raise ValueError("Teacher score context is not complete and frame-aligned")
    # Serialize exactly the inputs passed to the scorer for reproducibility.
    context_bytes = json.dumps({
        "proposal": {
            "trajectory": proposal.trajectory,
            "speed_profile": proposal.speed_profile,
            "metadata": proposal.metadata,
        },
        "privileged_state": context.privileged_state,
        "scenario_context": scenario,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    row["input_context_sha256"] = hashlib.sha256(context_bytes).hexdigest()
    batch = TeacherProposalBatch([proposal], timestamp, "student_observed_plan")
    scored = scorer.score(batch, context.privileged_state, scenario, reject_hard_constraints=False)
    if (scored.scorer_namespace != namespace or scored.scorer_version != version
            or len(scored.scores) != 1 or scored.scores[0].proposal_id != "student"):
        raise ValueError("Teacher scorer returned a mismatched student score")
    raw_score = scored.scores[0]
    if raw_score.scorer_namespace != namespace or raw_score.scorer_version != version:
        raise ValueError("Teacher score identity differs from selected scorer")
    if raw_score.total_score is not None and not math.isfinite(float(raw_score.total_score)):
        raise ValueError("Teacher score is nonfinite")
    if any(not math.isfinite(float(value)) for value in raw_score.component_scores.values()):
        raise ValueError("Teacher component score is nonfinite")
    score = raw_score
    if (not score.valid or score.total_score is None
            or not math.isfinite(float(score.total_score))
            or score.hard_rejection_reason is not None):
        raise ValueError("Student scoring must return a finite unfiltered total")
    violations = score.diagnostics.get("hard_constraint_violations", [])
    hard_constraint_reason = violations[0] if violations else None
    row["score_valid"] = True
    row["score_total"] = float(score.total_score)
    row["component_scores_json"] = json.dumps(dict(score.component_scores), sort_keys=True)
    row["student_hard_constraint_reason"] = hard_constraint_reason
    row["student_score_policy"] = "competition_v1_aligned_proxy_v1"
    row["unavailable_reason"] = None
    row["student_coordinate_frame"] = "carla_ego_x_forward_y_right"
    return row


def assess_episode(episode: Path, derived_root: Path, *, teacher_version: str,
                   generator_version: str, proposal_config_sha256: Optional[str] = None,
                   scorer: Optional[TeacherScorerAdapter] = None,
                   context_provider: Optional[ContextProvider] = None) -> Path:
    """Build an immutable derived Parquet table for every actual model forward."""
    import pyarrow.parquet as pq

    episode = Path(episode).resolve(strict=True)
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    manifest_path = episode / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episode_id = metadata["identity"]["episode_id"]
    if (episode_id != episode.name or manifest.get("episode_id") != episode_id
            or manifest.get("status") != "complete"):
        raise ValueError("only a complete identity-matched raw episode may be assessed")
    namespace = str(getattr(scorer, "namespace", "not_scored"))
    version = str(getattr(scorer, "version", "not_scored"))
    if any(not _SAFE_NAME.fullmatch(name) for name in (episode_id, namespace, version)):
        raise ValueError("unsafe assessment identity")
    from src.onsite_common.data_contract.derived.derived_paths import derived_episode_path
    output = derived_episode_path(derived_root, episode, metadata) / "teacher_assessment" / namespace / version
    if output.exists():
        raise FileExistsError(output)
    table = pq.read_table(episode / "timeline.parquet", columns=[
        "agent_step", "carla_world_frame", "carla_elapsed_seconds", "model_forward", "plan",
    ])
    rows = []
    for frame in table.to_pylist():
        if frame["model_forward"] is not True:
            continue
        frame["episode_id"] = episode_id
        context = context_provider(frame) if context_provider is not None else None
        rows.append(assess_student_frame(frame, teacher_version=teacher_version,
                                         generator_version=generator_version,
                                         scorer=scorer, context=context))
    if not rows:
        raise ValueError("raw episode contains no scored student forward frames")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".building-", dir=str(output.parent)))
    try:
        scores = stage / "frame_scores.parquet"
        write_parquet_zstd(rows, scores)
        record = {
            "schema_version": "frame_score_assessment_v1",
            "source_episode_id": episode_id,
            "source_manifest_sha256": _sha256(manifest_path),
            "teacher_version": teacher_version,
            "generator_version": generator_version,
            "proposal_config_sha256": proposal_config_sha256,
            "evaluator_namespace": namespace,
            "scorer_namespace": namespace,
            "scorer_version": version,
            "scored_frames": len(rows),
            "valid_scores": sum(bool(row["score_valid"]) for row in rows),
            "score_file_sha256": _sha256(scores),
            "official_competition_score": False,
        }
        (stage / "manifest.json").write_text(
            json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    except Exception:
        shutil.rmtree(stage)
        raise
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--derived-root", type=Path, default=ROOT / "data/derived")
    parser.add_argument("--teacher-version")
    parser.add_argument("--scorer-namespace")
    args = parser.parse_args()
    from src.onsite_common.configuration.project import ProjectConfig
    from src.onsite_common.teacher.versions import get_teacher_version
    project = ProjectConfig.load(ROOT)
    teacher_version = args.teacher_version or project.default_teacher
    registration = get_teacher_version(teacher_version)
    if args.scorer_namespace is not None and args.scorer_namespace != registration.scorer_namespace:
        raise ValueError("requested scorer namespace disagrees with selected Teacher version")
    scorer = registration.create_scorer(ROOT)
    config_sha = _sha256(ROOT / registration.candidate_config_relative)
    output = assess_episode(args.episode, args.derived_root,
                            teacher_version=teacher_version,
                            generator_version=registration.version,
                            proposal_config_sha256=config_sha, scorer=scorer)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
