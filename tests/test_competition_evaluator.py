from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.onsite_common.evaluation.policy import (
    configured_evaluator_namespace,
    require_explicit_diagnostic,
)
from src.onsite_common.evaluation.competition_v1 import (
    CompetitionEvaluatorAdapter,
    OfficialEvaluatorUnavailable,
    audit_official_evaluator,
)


class CompetitionEvaluatorBoundaryTest(unittest.TestCase):
    def test_new_configs_default_to_official_namespace(self) -> None:
        self.assertEqual(configured_evaluator_namespace({}), "competition_v1")
        self.assertEqual(configured_evaluator_namespace({"evaluation": {"evaluator_namespace": "competition_v1"}}), "competition_v1")

    def test_proxy_requires_explicit_opt_in(self) -> None:
        with self.assertRaises(ValueError):
            require_explicit_diagnostic("b2d_proxy", explicit=False)
        require_explicit_diagnostic("b2d_proxy", explicit=True)

    def test_snapshot_is_namespaced_and_missing_dependency_is_explicit(self) -> None:
        report = audit_official_evaluator()
        self.assertEqual(report["evaluator_namespace"], "competition_v1")
        self.assertIn(report["status"], {"READY", "INCOMPLETE"})
        if report["status"] == "INCOMPLETE":
            self.assertTrue(report["missing_files"] or report["missing_modules"])

    def test_adapter_does_not_fallback_when_official_runner_is_unavailable(self) -> None:
        adapter = CompetitionEvaluatorAdapter()
        adapter.reset({"route_id": "6501"})
        with self.assertRaises(OfficialEvaluatorUnavailable):
            adapter.finalize()

    def test_existing_official_payload_keeps_namespace_and_dimensions(self) -> None:
        payload = {
            "schema_version": "4.0-competition-eval-sidecar",
            "scenario": "smoke",
            "result_status": "evaluated",
            "scores": {"safety": 90.0, "efficiency": 80.0, "comfort": 70.0, "compliance": 60.0},
            "total_score": 75.0,
            "metrics": {"compliance_violations": []},
        }
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory) / "smoke.json"
            result_path.write_text(json.dumps(payload), encoding="utf-8")
            adapter = CompetitionEvaluatorAdapter(result_path=result_path)
            adapter.reset({"route_id": "6501"})
            adapter.update({"frame": 1})
            result = adapter.finalize()
        self.assertEqual(result["metadata"]["evaluator_namespace"], "competition_v1")
        self.assertEqual(result["episode_score"], 75.0)
        self.assertEqual(result["dimensions"]["safety"], 90.0)
        self.assertEqual(result["metadata"]["frame_count"], 1)


if __name__ == "__main__":
    unittest.main()
