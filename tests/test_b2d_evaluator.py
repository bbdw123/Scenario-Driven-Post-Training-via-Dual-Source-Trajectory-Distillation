from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.onsite_common.evaluation.b2d_proxy import B2DProxyEvaluatorAdapter


class B2DProxyEvaluatorAdapterTest(unittest.TestCase):
    def test_normalizes_one_route_without_inventing_event_times(self) -> None:
        payload = {
            "entry_status": "Finished",
            "_checkpoint": {
                "records": [
                    {
                        "route_id": "RouteScenario_6501_rep0",
                        "status": "Failed - TickRuntime",
                        "scores": {
                            "score_route": 51.9,
                            "score_penalty": 0.61,
                            "score_composed": 31.659,
                        },
                        "infractions": {"collisions_layout": ["collision text"]},
                        "meta": {"duration_game": 200.0},
                    }
                ]
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            adapter = B2DProxyEvaluatorAdapter(path, "RouteScenario_6501_rep0")
            adapter.reset({"route_id": "6501"})
            adapter.update({"timestamp": 0.0})
            result = adapter.finalize()

        self.assertEqual(result["metadata"]["evaluator_namespace"], "b2d_proxy")
        self.assertEqual(result["episode_score"], 31.659)
        self.assertEqual(result["events"], [])
        self.assertFalse(result["metadata"]["event_timestamp_available"])

    def test_missing_route_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps({"_checkpoint": {"records": []}}), encoding="utf-8")
            result = B2DProxyEvaluatorAdapter(path, "missing").finalize()
        self.assertEqual(result["validity"], "unknown")
        self.assertIsNone(result["episode_score"])

    def test_part_a_route_hint_matches_explicit_b2d_record_alias(self) -> None:
        payload = {
            "entry_status": "Finished",
            "_checkpoint": {
                "records": [
                    {
                        "route_id": "RouteScenario_6501_rep0",
                        "scenario_name": "T_Junction_1",
                        "town_name": "Town01",
                        "status": "Failed - Collision",
                        "scores": {
                            "score_route": 50.0,
                            "score_penalty": 0.5,
                            "score_composed": 25.0,
                        },
                        "infractions": {},
                        "meta": {},
                    }
                ]
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = B2DProxyEvaluatorAdapter(path, "6501").finalize()

        self.assertEqual(result["validity"], "valid")
        self.assertEqual(result["metadata"]["route_id"], "6501")
        self.assertEqual(result["metadata"]["route_record_id"], "RouteScenario_6501_rep0")

    def test_route_alias_ambiguity_is_rejected(self) -> None:
        payload = {
            "entry_status": "Finished",
            "_checkpoint": {
                "records": [
                    {"route_id": "RouteScenario_6501_rep0", "scores": {}},
                    {"route_id": "RouteScenario_6501_rep1", "scores": {}},
                ]
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                B2DProxyEvaluatorAdapter(path, "6501").finalize()


if __name__ == "__main__":
    unittest.main()
