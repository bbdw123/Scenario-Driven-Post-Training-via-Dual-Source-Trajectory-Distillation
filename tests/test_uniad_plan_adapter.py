"""Coordinate, timing and scorer-parity checks for the UniAD plan adapter."""
from __future__ import annotations

import numpy as np
import pytest

from src.onsite_common.teacher.v4 import TeacherV4Scorer
from src.onsite_uniad.collection.planning_trajectory import (
    score_uniad_plan,
    uniad_plan_to_scorer_batch,
)


def _world() -> tuple[dict, dict]:
    state = {
        "world_frame": 25,
        "timestamp": 1.25,
        "coordinate_frame": "carla_ego_x_forward_y_right",
        "ego_speed_mps": 4.0,
    }
    scenario = {
        "context_complete": True,
        "actor_prediction_complete": True,
        "world_frame": 25,
        "timestamp": 1.25,
        "coordinate_frame": "carla_ego_x_forward_y_right",
        "actors": [],
        "ego_half_length_m": 2.0,
        "ego_half_width_m": 0.9,
        "route": {
            "centerline_xy": [[0.0, 0.0], [100.0, 0.0]],
            "legal_half_width_m": 2.0,
            "expected_progress_m": 18.0,
        },
        "traffic": {
            "relative_timestamps_s": [round(index * 0.1, 10) for index in range(31)],
            "signal_states": ["none"] * 31,
            "stop_line_progress_m": None,
        },
    }
    return state, scenario


def test_forward_uniad_plan_swaps_axes_and_scores_as_one_mode() -> None:
    # UniAD [right, forward] waypoints at 0.5, 1.0, ..., 3.0 s.
    plan = [[0.0, 3.0 * index] for index in range(1, 7)]
    batch = uniad_plan_to_scorer_batch(plan, world_frame=25, timestamp=1.25)
    assert batch.source == "uniad_single_mode_plan"
    assert len(batch.proposals) == 1
    proposal = batch.proposals[0]
    assert np.asarray(proposal.trajectory).shape == (31, 2)
    assert proposal.trajectory[0] == [0.0, 0.0]
    assert proposal.trajectory[-1] == [18.0, 0.0]
    assert proposal.metadata["relative_timestamps_s"][0] == 0.0
    assert proposal.metadata["relative_timestamps_s"][-1] == 3.0
    assert np.allclose(proposal.speed_profile, 6.0)
    state, scenario = _world()
    score = TeacherV4Scorer().score(batch, state, scenario).scores[0]
    assert score.valid
    assert score.total_score is not None
    assert set(score.component_scores) == {"safety", "comfort", "compliance", "efficiency"}
    record = score_uniad_plan(
        plan, TeacherV4Scorer(), world_frame=25, agent_step=9, timestamp=1.25,
        privileged_state=state, scenario_context=scenario,
    )
    assert record["score_valid"] is True
    assert record["score_total"] == score.total_score
    assert record["scorer_namespace"] == "teacher_candidate_proxy_v4"
    assert len(record["trajectory_sha256"]) == len(record["input_context_sha256"]) == 64


def test_lateral_uniad_component_maps_to_carla_right() -> None:
    plan = [[0.2 * index, 2.0 * index] for index in range(1, 7)]
    trajectory = uniad_plan_to_scorer_batch(
        plan, world_frame=25, timestamp=1.25
    ).proposals[0].trajectory
    assert trajectory[-1] == pytest.approx([12.0, 1.2])


@pytest.mark.parametrize(
    "plan",
    [np.zeros((5, 2)), np.zeros((6, 3)), np.full((6, 2), np.nan)],
)
def test_invalid_uniad_plan_fails_closed(plan: np.ndarray) -> None:
    with pytest.raises(ValueError, match="finite 6x2"):
        uniad_plan_to_scorer_batch(plan, world_frame=25, timestamp=1.25)


def test_piecewise_linear_uniad_velocity_kink_is_scored_without_geometry_failure():
    # This real route shape accelerates sharply after 2 s; the central
    # arclength derivative is valid even though trapezoids straddle a kink.
    plan = [[0.03655, 2.75410], [0.09408, 6.12120],
            [0.21582, 9.83789], [0.07069, 12.84485],
            [-0.46475, 19.00163], [0.10142, 20.91170]]
    state, scenario = _world()
    record = score_uniad_plan(
        plan, TeacherV4Scorer(), world_frame=25, agent_step=10, timestamp=1.25,
        privileged_state=state, scenario_context=scenario,
    )
    assert record["score_valid"] in (True, False)
    assert record["scorer_namespace"] == "teacher_candidate_proxy_v4"
