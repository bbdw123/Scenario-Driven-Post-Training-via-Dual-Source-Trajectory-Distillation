"""The NPZ scorer context must reproduce the exact same candidate scores."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.onsite_common.collection.observations.teacher_context import (
    read_teacher_context, write_teacher_context,
)
from src.onsite_common.teacher.context_snapshot import (
    canonical_score_context, score_context_sha256,
)
from src.onsite_common.teacher.v4 import TeacherV4Generator, TeacherV4Scorer


def test_npz_is_lossless_canonical_scorer_replay_input(tmp_path: Path) -> None:
    timestamp, world_frame = 12.5, 1250
    frame = "carla_ego_x_forward_y_right"
    offsets = [round(index * 0.1, 10) for index in range(31)]
    actor = {
        "world_frame": world_frame, "actor_id": 42,
        "semantic_class": "vehicle",
        "positions_xy": [[50.0 + t, 0.0] for t in offsets],
        "relative_timestamps_s": offsets,
        "heading_rad": [0.0] * 31,
        "half_length_m": [2.0] * 31,
        "half_width_m": [0.8] * 31,
    }
    state = {
        "world_frame": world_frame, "timestamp": timestamp,
        "coordinate_frame": frame, "ego_speed_mps": 8.0,
    }
    scenario = {
        "world_frame": world_frame, "timestamp": timestamp,
        "coordinate_frame": frame, "context_complete": True,
        "actor_prediction_complete": True,
        "ego_half_length_m": 2.0, "ego_half_width_m": 0.8,
        "actors": [actor],
        "route": {"centerline_xy": [[0.0, 0.0], [100.0, 0.0]],
                  "legal_half_width_m": 3.0, "expected_progress_m": 30.0},
        "traffic": {"relative_timestamps_s": offsets,
                    "signal_states": ["none"] * 31,
                    "stop_line_progress_m": None},
    }
    snapshot = canonical_score_context(
        state, scenario, world_frame=world_frame, timestamp=timestamp)
    digest = score_context_sha256(snapshot)
    row = write_teacher_context(tmp_path, 7, snapshot, digest,
                                world_frame=world_frame, timestamp=timestamp)
    assert row["canonical_replay_available"] is True
    path = tmp_path / row["numeric_context_ref"]
    with np.load(path, allow_pickle=False) as stored:
        assert stored["canonical_scorer_context_utf8"].dtype == np.uint8
        assert stored["actor_count"].item() == 1
    replay = read_teacher_context(path, digest, world_frame=world_frame,
                                  timestamp=timestamp)
    assert replay == json.loads(json.dumps(snapshot))
    batch = TeacherV4Generator().propose(
        state, {"centerline_xy": [(0.0, 0.0), (100.0, 0.0)],
                "target_speed_mps": 8.0, "coordinate_frame": frame},
        {"world_frame": world_frame, "timestamp": timestamp,
         "coordinate_frame": frame, "candidate_seed": 73})
    scorer = TeacherV4Scorer()
    original = scorer.score(batch, state, scenario)
    restored = scorer.score(batch, replay["privileged_state"],
                            replay["scenario_context"])
    assert [(item.proposal_id, item.valid, item.total_score,
             item.hard_rejection_reason) for item in original.scores] == [
                (item.proposal_id, item.valid, item.total_score,
                 item.hard_rejection_reason) for item in restored.scores]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_teacher_context(path, "0" * 64, world_frame=world_frame,
                             timestamp=timestamp)


def test_legacy_numeric_only_context_cannot_claim_exact_replay(tmp_path: Path) -> None:
    path = tmp_path / "old.npz"
    np.savez_compressed(path, actor_count=np.asarray(0, np.int32))
    with pytest.raises(ValueError, match="legacy numeric"):
        read_teacher_context(path, "0" * 64, world_frame=1, timestamp=1.0)


def test_common_scorer_context_rejects_candidate_trajectory() -> None:
    from src.onsite_common.teacher.context_snapshot import verify_score_context
    state = {"world_frame": 1, "timestamp": 1.0,
             "coordinate_frame": "carla_ego_x_forward_y_right", "ego_speed_mps": 0.0}
    scenario = {"world_frame": 1, "timestamp": 1.0,
                "coordinate_frame": "carla_ego_x_forward_y_right",
                "context_complete": True, "actor_prediction_complete": True,
                "actors": [], "route": {"centerline_xy": [[0.0, 0.0], [1.0, 0.0]],
                                      "legal_half_width_m": 2.0,
                                      "expected_progress_m": 1.0},
                "traffic": {"relative_timestamps_s": [round(i * 0.1, 10) for i in range(31)],
                            "signal_states": ["none"] * 31,
                            "stop_line_progress_m": None},
                "ego_half_length_m": 2.0, "ego_half_width_m": 1.0,
                "candidate_trajectories": [[[0.0, 0.0], [1.0, 0.0]]]}
    with pytest.raises(ValueError, match="scored trajectory field"):
        canonical_score_context(state, scenario, world_frame=1, timestamp=1.0)
    scenario.pop("candidate_trajectories")
    snapshot = canonical_score_context(state, scenario, world_frame=1, timestamp=1.0)
    snapshot["scenario_context"]["candidate_trajectories"] = [[[0.0, 0.0], [1.0, 0.0]]]
    with pytest.raises(ValueError, match="scored trajectory field"):
        verify_score_context(snapshot, None, world_frame=1, timestamp=1.0)
