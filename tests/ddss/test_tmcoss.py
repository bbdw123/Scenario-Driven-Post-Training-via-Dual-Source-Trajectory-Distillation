"""Test the LP model and the discrete offline budget independently of data loading."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from src.onsite_common.ddss.tmcoss_selector import select_tmcoss


class TmcossTest(unittest.TestCase):
    def setUp(self):
        self.features = np.array([[0.0], [0.1], [10.0], [10.1], [20.0], [20.1]])
        self.losses = np.array([2.0, 0.1, 1.0, 0.1, 3.0, 0.1])

    def test_joint_objective_and_correction(self):
        selected, report = select_tmcoss(self.features, self.losses, frac=0.5)
        repeat, other = select_tmcoss(self.features, self.losses, frac=0.5)
        self.assertEqual(selected, repeat)
        self.assertEqual(report["continuous_column_mass"], other["continuous_column_mass"])
        self.assertEqual(len(selected), 3)
        self.assertEqual(len(set(selected)), len(selected))
        self.assertEqual(report["solver_status"], "optimal")
        batch = report["batches"][0]
        self.assertEqual(batch["assignment_variables"], 36)
        self.assertEqual(batch["optimization_variables"], 48)
        self.assertAlmostEqual(sum(report["continuous_column_mass"]), 6)
        self.assertLessEqual(batch["continuous_budget_usage"], 3 + 1e-7)
        self.assertAlmostEqual(batch["objective"], 0.5 * (batch["pairwise_term"] - batch["pointwise_reward"]))
        self.assertTrue(all(0 <= idx < 6 for idx in report["continuous_assignment_argmax"]))
        json.dumps({"indices": selected, "evidence": report}, allow_nan=False)

    def test_quota_and_redundancy(self):
        selected, _ = select_tmcoss(
            self.features, self.losses, frac=0.5, strata=["A", "A", "A", "A", "B", "B"],
            min_per_stratum=1, redundancy_groups=[1, 1, 2, 2, 3, 3], max_per_group=1,
        )
        self.assertEqual(sorted(index // 2 for index in selected), [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "quota exceeds"):
            select_tmcoss(
                self.features, self.losses, frac=0.5, strata=["A", "A", "A", "A", "B", "B"],
                min_per_stratum=2,
            )
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            select_tmcoss(
                self.features, self.losses, frac=0.5, redundancy_groups=["same"] * 6, max_per_group=1,
            )

    def test_pairwise_and_pointwise_terms_change_the_representation(self):
        features = [[0], [0.1], [0.2], [10]]
        losses = [0, 0, 0, 10]
        pointwise, _ = select_tmcoss(features, losses, frac=0.25, rho=0.0)
        pairwise, _ = select_tmcoss(features, losses, frac=0.25, rho=1.0)
        _, joint = select_tmcoss(features, losses, frac=0.25, rho=0.5)
        self.assertEqual(pointwise, [3])
        self.assertIn(pairwise[0], (1, 2))
        self.assertAlmostEqual(joint["continuous_column_mass"][3], 0.9)

    def test_native_modes_keep_distinct_budgets(self):
        selected, report = select_tmcoss(
            self.features, self.losses, frac=0.55, budget_mode="native_upper",
        )
        self.assertAlmostEqual(report["optimizer_budget"], 3.3)
        self.assertLessEqual(len(selected), 3)
        self.assertTrue(all(report["continuous_column_mass"][i] + 1e-8 >= 0.9 for i in selected))
        _, report = select_tmcoss(
            self.features, self.losses, frac=0.5, budget_mode="native_upper", group_norm="1",
            existing_features=[[0.0], [10.0]], existing_losses=[3.0, 2.0],
        )
        self.assertLessEqual(sum(report["continuous_column_mass"]), 3 + 1e-7)
        self.assertTrue(any(i < 0 for i in report["continuous_assignment_argmax"]))
        with self.assertRaisesRegex(ValueError, "requires existing"):
            select_tmcoss(self.features, self.losses, frac=0.5, budget_mode="native", group_norm="1")

    def test_batching_and_degenerate_distances(self):
        selected, report = select_tmcoss(np.zeros((12, 2)), np.zeros(12), frac=0.5,
                                         batch_size=4, distance_metric="cosine")
        self.assertEqual(len(selected), 6)
        self.assertEqual(report["batch_count"], 3)
        self.assertEqual(sum(batch["optimizer_budget"] for batch in report["batches"]), 6)
        self.assertTrue(all(batch["distance_scale"] == 0 for batch in report["batches"]))
        self.assertTrue(all(batch["objective"] == 0 for batch in report["batches"]))

    def test_full_passthrough_and_memory_guard(self):
        selected, report = select_tmcoss(self.features, self.losses, frac=1.0, max_memory=1)
        self.assertEqual(selected, list(range(6)))
        self.assertEqual(report["solver_status"], "not_needed_full_pool")
        with patch("src.onsite_common.ddss.tmcoss_selector.cdist") as distance:
            with self.assertRaises(MemoryError):
                select_tmcoss(self.features, self.losses, frac=0.5, max_memory=1)
            distance.assert_not_called()
        with self.assertRaises(ValueError):
            select_tmcoss(self.features, [np.nan] * 6, frac=0.5)

    def test_solver_failure_never_returns_selection(self):
        with patch("src.onsite_common.ddss.tmcoss_selector.linprog") as solver:
            solver.return_value.status = 1
            solver.return_value.message = "time limit"
            with self.assertRaisesRegex(TimeoutError, "time limit"):
                select_tmcoss(self.features, self.losses, frac=0.5, timeout_seconds=10)
            self.assertGreater(solver.call_args.kwargs["options"]["time_limit"], 0)
            self.assertLessEqual(solver.call_args.kwargs["options"]["time_limit"], 10)


if __name__ == "__main__":
    unittest.main()
