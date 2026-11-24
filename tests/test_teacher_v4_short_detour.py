"""A truncated bypass candidate must never be published as a swept path."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.onsite_common.teacher.v4.control_backend import shadow


def point(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def vehicle(x):
    box = SimpleNamespace(location=point(0, 0), extent=point(2, 1), rotation=SimpleNamespace(yaw=0))
    return SimpleNamespace(bounding_box=box, get_location=lambda: point(x, 0),
                           get_transform=lambda: SimpleNamespace(rotation=box.rotation))


class Waypoint:
    """Two parallel, same-direction driving lanes, each 3.5 m wide."""
    road_id = 1
    lane_width = 3.5
    lane_type = "Driving"

    def __init__(self, x, lane_id):
        self.lane_id = lane_id
        self.transform = SimpleNamespace(location=point(x, (lane_id - 1) * self.lane_width))

    def get_left_lane(self):
        return Waypoint(self.transform.location.x, 2) if self.lane_id == 1 else None


@pytest.fixture
def scene(monkeypatch):
    commands = SimpleNamespace(CHANGELANELEFT=5, CHANGELANERIGHT=6)
    monkeypatch.setitem(sys.modules, "agents.navigation.local_planner", SimpleNamespace(RoadOption=commands))
    x = np.arange(1101) / 10.0 - 10.0
    base = np.column_stack((x, np.zeros((len(x), 2))))
    planner = SimpleNamespace(route_index=100, points_per_meter=10, original_route_points=base,
                              route_points=base.copy(), commands=np.full(len(x), 4),
                              route_waypoints=[Waypoint(station, 1) for station in x],
                              _onsite_route_signals=(), compute_rotation_angles=lambda points: np.rad2deg(
                                  np.arctan2(np.gradient(points[:, 1]), np.gradient(points[:, 0]))))

    def project(location, project_to_road=True):
        return Waypoint(location.x, 1 if location.y <= 1.75 else 2)

    return SimpleNamespace(_vehicle=vehicle(0), _waypoint_planner=planner,
                           world_map=SimpleNamespace(get_waypoint=project),
                           config=SimpleNamespace(transition_smoothness_distance=80)), vehicle(30)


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
