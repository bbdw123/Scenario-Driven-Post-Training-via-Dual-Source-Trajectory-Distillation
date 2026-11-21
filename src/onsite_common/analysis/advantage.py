"""Derive candidate credit assignment from immutable, same-frame proxy scores.

This model-neutral analysis never invents an official competition score or a
formal Teacher label. Invalid scorer rows remain in every frame's denominator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..data_contract.raw.episode import sha256_file, validate_episode_manifest
from ..data_contract.raw.storage import write_parquet_zstd

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = "candidate_advantage_v1"


def _student_quality_score(student: Mapping[str, Any]) -> tuple[float | None, str]:
    if student.get("score_valid"):
        value = student.get("score_total")
        if value is None or not math.isfinite(float(value)):
            raise ValueError("valid Student score must be finite")
        return float(value), "scored"
    return None, "unavailable"


def _candidate_geometry(path: Path, rows: list[Mapping[str, Any]]) -> dict[str, float | None]:
    """Measure actual trajectory diversity using only shared valid points."""
    with np.load(path, allow_pickle=False) as stored:
        trajectories = stored["candidate_trajectories"]
        mask = (stored["trajectory_valid_mask"] if "trajectory_valid_mask" in stored.files
                else np.ones(trajectories.shape[:2], dtype=np.uint8))
        ids = (stored["candidate_ids"] if "candidate_ids" in stored.files else None)
    if (trajectories.ndim != 3 or trajectories.shape[2] != 2
            or mask.shape != trajectories.shape[:2]
            or len(trajectories) != len(rows)
            or not np.isfinite(trajectories).all()):
        raise ValueError("candidate geometry/score table shape mismatch")
    if ids is not None and any(str(ids[index]) != row["candidate_id"]
                               for index, row in enumerate(rows)):
        raise ValueError("formal candidate IDs differ from score rows")
    for index, row in enumerate(rows):
        digest = hashlib.sha256(np.ascontiguousarray(trajectories[index]).tobytes()).hexdigest()
        if row["trajectory_sha256"] != digest:
            raise ValueError("candidate trajectory SHA differs from score row")
    distances = []
    for first in range(len(trajectories)):
        for second in range(first + 1, len(trajectories)):
            common = np.asarray(mask[first], dtype=bool) & np.asarray(mask[second], dtype=bool)
            if not common.any():
                continue
            distances.append(float(np.linalg.norm(
                trajectories[first, common] - trajectories[second, common],
                axis=1).mean()))
    return {
        "mean_pairwise_trajectory_distance_m": (float(np.mean(distances)) if distances else None),
        "minimum_pairwise_trajectory_distance_m": (float(np.min(distances)) if distances else None),
    }


def _frame_rows(candidates: list[Mapping[str, Any]], student: Mapping[str, Any],
                candidate_file: Path, metadata: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not candidates or not candidate_file.is_file():
        raise ValueError("candidate score frame lacks paired NPZ")
    ordered = sorted(candidates, key=lambda item: item["candidate_order_index"])
    if [item["candidate_order_index"] for item in ordered] != list(range(len(ordered))):
        raise ValueError("candidate score order is not contiguous")
    set_digest = sha256_file(candidate_file)
    source = ordered[0]["candidate_set_source"]
    identity = (student["scorer_namespace"], student["scorer_version"],
                student.get("scoring_context_sha256"),
                student.get("proposal_config_sha256"),
                student.get("scorer_config_sha256"))
    expected_teacher_id = ordered[0]["teacher_id"]
    expected_teacher_version = ordered[0]["teacher_version"]
    for item in ordered:
        if (item["agent_step"] != student["agent_step"]
                or item["world_frame"] != student["world_frame"]
                or abs(float(item["carla_elapsed_seconds"]) -
                       float(student["carla_elapsed_seconds"])) > 1e-5):
            raise ValueError("Teacher/Student candidate frame or CARLA time differs")
        if (item["candidate_set_sha256"] != set_digest
                or item["candidate_set_source"] != source
                or item["teacher_id"] != expected_teacher_id
                or item["teacher_version"] != expected_teacher_version
                or (item["scorer_namespace"], item["scorer_version"],
                    item.get("scoring_context_sha256"),
                    item.get("proposal_config_sha256"),
                    item.get("scorer_config_sha256")) != identity):
            raise ValueError("Teacher/Student candidate identity, context or NPZ SHA mismatch")
        if item["score_valid"]:
            value = item["score_total"]
            if value is None or not math.isfinite(float(value)) or item["hard_rejection_reason"] is not None:
                raise ValueError("valid candidate score is malformed")
        elif item["score_total"] is not None or not item["hard_rejection_reason"]:
            raise ValueError("hard-rejected candidate must retain null score and reason")
    if identity[0] == "competition_v1":
        raise ValueError("per-candidate proxy scores cannot claim official competition_v1")
    student_score, student_quality_source = _student_quality_score(student)
    valid = [float(item["score_total"]) for item in ordered if item["score_valid"]]
    mean = float(np.mean(valid)) if valid else None
    variance = float(np.var(valid)) if valid else None
    teacher_best = max(valid) if valid else None
    gap = (teacher_best - student_score
           if teacher_best is not None and student_score is not None else None)
    geometry = _candidate_geometry(candidate_file, ordered)
    step = int(ordered[0]["agent_step"])
    frame = {
        "agent_step": step, "world_frame": ordered[0]["world_frame"],
        "carla_elapsed_seconds": float(ordered[0]["carla_elapsed_seconds"]),
        "candidate_set_source": source, "candidate_set_sha256": set_digest,
        "teacher_id": ordered[0]["teacher_id"],
        "teacher_version": ordered[0]["teacher_version"],
        "evaluator_namespace": identity[0], "scorer_version": identity[1],
        "scoring_context_sha256": identity[2],
        "candidate_count": len(ordered), "valid_candidate_count": len(valid),
        "rejected_candidate_count": len(ordered) - len(valid),
        "score_variance_valid_candidates": variance,
        "teacher_best_valid_score": teacher_best,
        "student_score_valid": bool(student["score_valid"]),
        "student_score_total": student_score,
        "student_quality_source": student_quality_source,
        "teacher_best_minus_student": gap,
        **geometry,
    }
    rows = []
    for item in ordered:
        rows.append({
            "agent_step": step, "world_frame": item["world_frame"],
            "candidate_order_index": item["candidate_order_index"],
            "candidate_id": item["candidate_id"],
            "candidate_set_source": source,
            "candidate_set_sha256": set_digest,
            "evaluator_namespace": identity[0],
            "score_valid": bool(item["score_valid"]),
            "score_total": item["score_total"],
            "hard_rejection_reason": item["hard_rejection_reason"],
            "group_centered_advantage": (
                float(item["score_total"]) - mean
                if item["score_valid"] and mean is not None else None),
            "teacher_student_advantage": (
                float(item["score_total"]) - student_score
                if item["score_valid"] and student_score is not None else None),
        })
    return rows, frame


def derive_advantage(episode: Path, derived_root: Path, score_manifest: Path) -> Path:
    """Build advantages from an explicit derived Teacher/qS score manifest."""
    import pyarrow.parquet as pq
    episode = Path(episode).resolve(strict=True)
    validate_episode_manifest(episode)
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    if metadata["identity"]["episode_id"] != episode.name:
        raise ValueError("derived episode identity differs from raw directory")
    manifest = json.loads(Path(score_manifest).resolve(strict=True).read_text(encoding="utf-8"))
    if Path(manifest.get("episode_root", "")).resolve() != episode:
        raise ValueError("score manifest episode identity differs from raw episode")
    if manifest.get("source_replay_verified") is not True:
        raise ValueError("score manifest is not replay verified")
    score_file = Path(manifest["teacher_scores"]).resolve(strict=True)
    frame_score_file = Path(manifest["frame_scores"]).resolve(strict=True)
    if sha256_file(score_file) != manifest["teacher_scores_sha256"] or sha256_file(frame_score_file) != manifest["frame_scores_sha256"]:
        raise ValueError("derived score artifact SHA mismatch")
    candidates = pq.read_table(score_file).to_pylist()
    frame_scores = pq.read_table(frame_score_file).to_pylist()
    if not candidates or not frame_scores:
        raise ValueError("derived score tables are empty")
    by_step: dict[int, list[Mapping[str, Any]]] = {}
    for item in candidates:
        if any(field not in item for field in (
                "candidate_set_source", "candidate_set_sha256", "teacher_id",
                "teacher_version")):
            raise ValueError("score table lacks frozen candidate-set link")
        by_step.setdefault(int(item["agent_step"]), []).append(item)
    frame_by_step = {int(item["agent_step"]): item for item in frame_scores}
    if len(frame_by_step) != len(frame_scores) or set(frame_by_step) != set(by_step):
        raise ValueError("Teacher and qS scored-frame sets differ")
    candidate_rows, frame_rows = [], []
    for step, records in sorted(by_step.items()):
        source = records[0]["candidate_set_source"]
        if source not in ("formal", "diagnostic"):
            raise ValueError("unknown candidate set source")
        directory = "teacher" if source == "formal" else "teacher_candidates"
        rows, frame = _frame_rows(records, frame_by_step[step],
                                  episode / directory / "{:08d}.npz".format(step),
                                  metadata)
        candidate_rows.extend(rows)
        frame_rows.append(frame)
    if len({frame["candidate_set_source"] for frame in frame_rows}) != 1:
        raise ValueError("episode mixes formal and diagnostic candidate sources")
    from src.onsite_common.data_contract.derived.derived_paths import derived_episode_path
    output = derived_episode_path(derived_root, episode, metadata) / SCHEMA_VERSION
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".building-", dir=str(output.parent)))
    try:
        write_parquet_zstd(candidate_rows, stage / "candidate_advantages.parquet")
        write_parquet_zstd(frame_rows, stage / "frame_summary.parquet")
        record = {
            "schema_version": SCHEMA_VERSION,
            "generator_version": "candidate_advantage_builder_v2",
            "source_generator_version": metadata["teacher"]["teacher_version"],
            "ready": True,
            "source_episode_id": metadata["identity"]["episode_id"],
            "source_manifest_sha256": sha256_file(episode / "manifest.json"),
            "candidate_score_sha256": sha256_file(score_file),
            "frame_score_sha256": sha256_file(frame_score_file),
            "evaluator_namespace": frame_rows[0]["evaluator_namespace"],
            "candidate_set_source": frame_rows[0]["candidate_set_source"],
            "official_competition_score": False,
            "frame_count": len(frame_rows),
            "candidate_count": len(candidate_rows),
            "valid_candidate_count": sum(row["score_valid"] for row in candidate_rows),
            "frames_with_teacher_qs_gap": sum(
                row["teacher_best_minus_student"] is not None for row in frame_rows),
            "files": {name: sha256_file(stage / name) for name in (
                "candidate_advantages.parquet", "frame_summary.parquet")},
        }
        (stage / "manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stage.rename(output)
    except Exception:
        shutil.rmtree(stage)
        raise
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--derived-root", type=Path, default=ROOT / "data/derived")
    parser.add_argument("--score-manifest", type=Path, required=True)
    args = parser.parse_args()
    output = derive_advantage(args.episode, args.derived_root, args.score_manifest)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
