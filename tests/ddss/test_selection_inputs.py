import unittest

import numpy as np

from src.onsite_common.ddss.build_manifest import trajectory_loss
from src.onsite_common.ddss.selectors import allocate, baseline, features


class SelectionInputTests(unittest.TestCase):
    def test_masked_six_point_loss(self):
        pred = np.zeros((1, 6, 2))
        targets = pred.copy()
        targets[0, :2] = [[3, 4], [1, 0]]
        targets[0, 2:] = 100
        masks = np.array([[True, True, False, False, False, False]])
        np.testing.assert_array_equal(trajectory_loss(pred, targets, masks), [6.5])
        with self.assertRaises(ValueError):
            trajectory_loss(pred, targets, np.zeros_like(masks))
        pred[0, 5] = np.nan
        with self.assertRaises(ValueError):
            trajectory_loss(pred, targets, masks)

    def test_missing_features_and_deterministic_r_selection(self):
        targets = np.zeros((4, 6, 2))
        targets[:, :, 1] = np.arange(4)[:, None]
        state = np.array([[0, 1, np.nan], [2, np.nan, np.nan], [4, 3, np.nan], [6, 5, np.nan]])
        matrix, stats = features(state, targets, np.ones((4, 6), dtype=bool))
        self.assertEqual(stats["angular_velocity_norm_native"]["policy"], "drop_all_missing")
        self.assertEqual(stats["acceleration_norm_mps2"]["missing_fraction"], 0.25)
        self.assertTrue(np.isfinite(matrix).all())
        labels = [("merge", 0), ("merge", 0), ("turn", 1), ("turn", 1)]
        call = lambda: baseline("diversity", matrix, None, labels, 2, 13, 1, "euclidean")
        selected = call()
        self.assertEqual(selected, call())
        self.assertEqual({labels[i] for i in selected}, set(labels))

    def test_scenario_quota_contradiction(self):
        with self.assertRaisesRegex(ValueError, "scenario quota"):
            allocate(["one", "two"], 1, 1)


if __name__ == "__main__":
    unittest.main()
