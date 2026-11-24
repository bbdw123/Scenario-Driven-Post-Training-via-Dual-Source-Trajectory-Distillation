"""Compare the nonterminal detour search to its pre-cache implementation."""
import hashlib
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from src.onsite_common.teacher.v4.control_backend import shadow


def _uncached_shadow():
    # Pin the original Git blob so that both searches use the same NumPy and
    # platform. A future change to HEAD cannot silently change this oracle.
    repo = Path(__file__).resolve().parents[1]
    blob = "0e7b792d0cdc9e195d8d9d2e37b4900f5b7a307b"
    source = subprocess.check_output(["git", "-C", str(repo), "cat-file", "blob", blob])
    namespace = vars(shadow).copy()
    exec(compile(source, "uncached_shadow.py", "exec"), namespace)
    return namespace


def _scene(late_success):
    x = np.arange(96, dtype=float)
    base = np.column_stack((x, np.zeros((len(x), 2))))
    waypoints = []
    for station in x:
        neighbor = NS(lane_id=2, road_id=1, lane_type="Driving",
                      transform=NS(location=(station, 3.5, 0)))
        # A gap on the longest return exercises both connectivity outcomes.
        if station == 46:
            neighbor = None
        waypoints.append(NS(lane_id=1, road_id=1, transform=NS(location=(station, 0, 0)),
                            get_left_lane=lambda lane=neighbor: lane))
    planner = NS(original_route_points=base, route_points=base.copy(), route_index=0,
                 commands=np.full(len(x), 4), points_per_meter=1, route_waypoints=waypoints,
                 _onsite_route_signals=(), compute_rotation_angles=lambda p:
                 np.arctan2(np.gradient(p[:, 1]), np.gradient(p[:, 0])))
    box = NS(extent=NS(x=2., y=1.), location=NS(x=0., y=0.))
    # An 8 m transition with an 8 m minimum repeats one return length nine
    # times. With a 4 m minimum all nine lengths are distinct.
    agent = NS(_vehicle=NS(bounding_box=box), _waypoint_planner=planner,
               config=NS(transition_smoothness_distance=8.0 if late_success else 4.0))
    return agent, NS(bounding_box=box)


def _run_search(namespace, late_success):
    agent, obstacle = _scene(late_success)
    planner = agent._waypoint_planner
    checks = []
    curves = []
    connectivity = namespace["_detour_lane_connections_are_usable"]

    def check_interval(planner, first, arc, begin, before, after, end, side):
        usable = connectivity(planner, first, arc, begin, before, after, end, side)
        checks.append((first, len(arc), begin, before, after, end, side, usable))
        return usable

    def check_curve(_agent, points, _blockers, _parking_lane):
        curves.append(hashlib.sha256(points.tobytes()).digest())
        # All full-width proposals fail. The first 75%-width curve succeeds
        # in the late-success case. Acceptance depends only on the geometry.
        return late_success and np.max(points[:, 1]) < 3.0

    road = NS(RoadOption=NS(CHANGELANELEFT=5, CHANGELANERIGHT=6))
    with patch.dict(sys.modules, {"agents.navigation.local_planner": road}), patch.dict(
        namespace, _detour_lane_connections_are_usable=check_interval,
        _detour_body_is_clear=check_curve,
    ):
        result = namespace["_shift_static_obstacle_route"](
            agent, obstacle, 30, "left", 8.0, route_waypoint=planner.route_waypoints[30],
            lateral_fractions=(1.0, 0.75))
    if not result:
        np.testing.assert_array_equal(planner.route_points, planner.original_route_points)
        assert not hasattr(agent, "_onsite_detour_borrowed_corridor")
    return result, planner, checks, curves


class DetourSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uncached = _uncached_shadow()

    def compare_searches(self, late_success):
        old, old_planner, old_checks, old_curves = _run_search(self.uncached, late_success)
        new, planner, checks, curves = _run_search(vars(shadow), late_success)
        self.assertEqual(old, late_success)
        self.assertEqual(new, old)
        self.assertEqual({check[-1] for check in old_checks}, {False, True})
        self.assertEqual(set(checks), set(old_checks))
        self.assertLess(len(checks), len(old_checks))
        # The trace contains every body check, including the selected curve.
        # Only consecutive, byte-identical reference queries can be removed.
        distinct_old = [curve for i, curve in enumerate(old_curves)
                        if i == 0 or curve != old_curves[i - 1]]
        self.assertGreater(len(distinct_old), 1)
        self.assertEqual(curves, distinct_old)
        if late_success:
            self.assertLess(len(curves), len(old_curves))
            self.assertAlmostEqual(np.max(planner.route_points[:, 1]), 0.75 * 3.5)
            np.testing.assert_array_equal(planner.rotation_angles, old_planner.rotation_angles)
        np.testing.assert_array_equal(planner.commands, old_planner.commands)
        np.testing.assert_array_equal(planner.route_points, old_planner.route_points)

    def test_late_success(self):
        self.compare_searches(True)

    def test_all_fail(self):
        self.compare_searches(False)
