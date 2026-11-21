"""Student trajectory score is a same-frame derived proxy, never an official result."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from src.onsite_common.analysis.teacher_assessment import (
    StudentScoreContext, _plan_and_digest, assess_episode, assess_student_frame,
)
from src.onsite_common.collection import EpisodeCollector
from src.onsite_common.teacher.contracts import (
    TeacherProposal, TeacherScore, TeacherScoreBatch, TeacherScorerAdapter,
)
from tests.test_episode_collector import _metadata


class TestScorer(TeacherScorerAdapter):
    namespace = "teacher_candidate_proxy_v4"
    version = "1"

    def score(self, batch, privileged_state, scenario_context, *, reject_hard_constraints=True):
        assert reject_hard_constraints is False
        assert scenario_context["context_complete"] is True
        assert len(batch.proposals) == 1
        return TeacherScoreBatch([
            TeacherScore("student", 72.0, {"safety": 80.0, "comfort": 64.0},
                         True, None, self.namespace, self.version)
        ], self.namespace, self.version)


def _frame():
    return {"episode_id": "e1", "agent_step": 2, "carla_world_frame": 24,
            "carla_elapsed_seconds": 1.0, "model_forward": True,
            "plan": [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]}


def _context(frame):
    _, digest = _plan_and_digest(frame["plan"])
    return StudentScoreContext(
        proposal=TeacherProposal(
            "student", [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]],
            speed_profile=[5.0, 5.0, 5.0], timestamp=1.0,
            metadata={"world_frame": 24, "relative_timestamps_s": [0.0, 0.1, 0.2]}),
        privileged_state={"ego_speed_mps": 5.0},
        scenario_context={"world_frame": 24, "timestamp": 1.0,
                          "coordinate_frame": "carla_ego_x_forward_y_right",
                          "context_complete": True},
        source_plan_sha256=digest,
    )


def test_student_score_requires_same_frame_context_and_keeps_namespace():
    frame = _frame()
    no_world = assess_student_frame(frame, teacher_version="teacher_v4", generator_version="teacher_v4_multimodal",
                                    scorer=TestScorer())
    assert no_world["score_total"] is None
    assert no_world["unavailable_reason"] == "same_frame_world_context_unavailable"
    scored = assess_student_frame(frame, teacher_version="teacher_v4", generator_version="teacher_v4_multimodal",
                                  scorer=TestScorer(), context=_context(frame))
    assert scored["score_total"] == 72.0 and scored["score_valid"] is True
    assert scored["scorer_namespace"] == "teacher_candidate_proxy_v4"
    assert scored["input_context_sha256"]
    bad = _context(frame)
    bad.scenario_context["world_frame"] = 25
    with pytest.raises(ValueError, match="frame-aligned"):
        assess_student_frame(frame, teacher_version="teacher_v4", generator_version="teacher_v4_multimodal",
                             scorer=TestScorer(), context=bad)


def test_assessment_writes_immutable_derived_table(tmp_path: Path):
    metadata = _metadata()
    metadata["identity"]["episode_id"] = "e1"
    collector = EpisodeCollector(tmp_path / "raw", metadata)
    frame = _frame()
    collector.observe(frame, images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
                      privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None)
    episode = collector.finalize()
    output = assess_episode(episode, tmp_path / "derived", teacher_version="teacher_v4", generator_version="teacher_v4_multimodal",
                            scorer=TestScorer(), context_provider=_context)
    rows = pq.read_table(output / "frame_scores.parquet").to_pylist()
    assert len(rows) == 1 and rows[0]["score_total"] == 72.0
    with pytest.raises(FileExistsError):
        assess_episode(episode, tmp_path / "derived", teacher_version="teacher_v4", generator_version="teacher_v4_multimodal",
                       scorer=TestScorer(), context_provider=_context)
    assert (episode / "manifest.json").exists()
