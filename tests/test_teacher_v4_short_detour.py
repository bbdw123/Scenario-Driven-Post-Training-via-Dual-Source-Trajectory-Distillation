"""A truncated bypass candidate must never be published as a swept path."""
import numpy as np
import pytest

from src.onsite_common.teacher.v4.control_backend import shadow
from test_teacher_v4_shadow import _Actor, _Location, _Waypoint, _static_obstacle_agent, road_options


@pytest.fixture
def scene():
    obstacle = _Actor(2, _Location(30.0, 0.0), hand_brake=True)
    lane = _Waypoint(_Location(30.0, 3.5), lane_id=2)
    agent, _ = _static_obstacle_agent(obstacle, lane, None)
    return agent, obstacle


@pytest.mark.parametrize("count", [0, 1])
def test_short_candidate_is_rejected(scene, count):
    agent, obstacle = scene
    points = np.zeros((count, 3))
    assert not shadow._detour_body_is_clear(agent, points, (obstacle,))


@pytest.mark.parametrize("count", [2, 5])
def test_checkable_candidates_still_require_body_and_lane_clearance(scene, count):
    agent, obstacle = scene
    points = np.zeros((count, 3))
    points[:, 0] = np.linspace(0.0, 1.0, count)
    assert shadow._detour_body_is_clear(agent, points, (obstacle,))
    assert not shadow._detour_body_is_clear(agent, points + [30.0, 0.0, 0.0], (obstacle,))
    assert not shadow._detour_body_is_clear(agent, points + [0.0, 15.0, 0.0], (obstacle,))


def test_search_continues_after_a_truncated_candidate(scene, monkeypatch):
    agent, obstacle = scene
    planner = agent._waypoint_planner
    before = planner.route_points.copy()
    check_body = shadow._detour_body_is_clear
    accepted = []

    def check_with_truncated_first(agent, points, obstacles, parking_lane_type):
        np.testing.assert_array_equal(planner.route_points, before)
        if not accepted:
            points = points[:1]
        result = check_body(agent, points, obstacles, parking_lane_type)
        accepted.append(result)
        return result

    monkeypatch.setattr(shadow, "_detour_body_is_clear", check_with_truncated_first)
    assert shadow._shift_static_obstacle_route(agent, obstacle, 400, "left", 25.0)
    assert not accepted[0] and accepted[-1]
    assert planner.route_points[400, 1] == pytest.approx(3.5)
