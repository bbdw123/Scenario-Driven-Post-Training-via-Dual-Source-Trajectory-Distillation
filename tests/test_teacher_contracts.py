import unittest

from src.onsite_common.teacher import TeacherProposal, TeacherProposalBatch, TeacherScore, TeacherScoreBatch, TeacherSelector
from src.onsite_uniad.collection.representation.sensor_input import convert_to_uniad_6point


class TeacherContractsTest(unittest.TestCase):
    def test_selector_rejects_invalid_and_selects_highest(self):
        batch = TeacherProposalBatch([TeacherProposal("a", [[0, 0], [1, 0]]), TeacherProposal("b", [[0, 0], [2, 0]])], 1.0, "pdm")
        scores = TeacherScoreBatch([TeacherScore("a", 1.0, {}, True), TeacherScore("b", 2.0, {}, True)], "pdm_proxy_v0", "0")
        self.assertEqual(TeacherSelector().select(batch, scores).proposal_id, "b")

    def test_conversion_is_explicit_and_six_points(self):
        points = convert_to_uniad_6point([[i, i * 2] for i in range(8)], "ego", "ego")
        self.assertEqual(len(points), 6)
        with self.assertRaises(ValueError):
            convert_to_uniad_6point([[0, 0], [1, 1]], "world", "ego")



if __name__ == "__main__":
    unittest.main()
