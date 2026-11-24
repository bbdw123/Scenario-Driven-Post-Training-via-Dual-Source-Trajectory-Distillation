"""Exercise standalone navigation with controlled MINPACK outputs and no CARLA."""
import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np


class TeacherNavigationConvergenceTest(unittest.TestCase):
    def test_solver_result_reaches_route_planner(self):
        source = Path(__file__).resolve().parents[1] / "src/onsite_uniad/collection/teacher_agent.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        agent_class = next(node for node in tree.body
                           if isinstance(node, ast.ClassDef) and node.name == "OfficialTeacherV4Agent")
        method = next(node for node in agent_class.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_navigation_target")
        # Run the production method in isolation from the simulator's agent loader.
        solver, planner = Mock(), Mock()
        planner.return_value.gps_to_location.return_value = np.zeros(2)
        planner.return_value.run_step.return_value = (np.ones(2), None)
        scope = dict(math=math, np=np, fsolve=solver, RoutePlanner=planner)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
        location = SimpleNamespace(x=1., y=2.)
        solution = (42., 2.)
        for status, result, residual, accepted in (
            (1, solution, (2e-8, .002), True),
            (5, solution, (1e-10, 1e-6), True),
            (5, solution, (2e-8, 0.), False),
            (5, solution, (0., .002), False),
            (1, (math.nan, 2.), (0., 0.), False),
            (1, solution, (0., math.inf), False),
        ):
            with self.subTest(status=status, result=result, residual=residual):
                planner.reset_mock()
                solver.return_value = (result, {"fvec": residual}, status, "solver outcome")
                agent = SimpleNamespace(
                    _navigation=None,
                    _global_plan_world_coord=[(SimpleNamespace(location=location), None)],
                    _global_plan=[({"lon": 2., "lat": 42.}, None)],
                )
                if accepted:
                    scope["_navigation_target"](agent, np.zeros(2), 0.)
                    planner.assert_called_once_with(4., 50., lat_ref=result[0], lon_ref=result[1])
                    planner.return_value.set_route.assert_called_once_with(agent._global_plan, True)
                else:
                    with self.assertRaisesRegex(ValueError, "georeference failed"):
                        scope["_navigation_target"](agent, np.zeros(2), 0.)
                    planner.assert_not_called()
