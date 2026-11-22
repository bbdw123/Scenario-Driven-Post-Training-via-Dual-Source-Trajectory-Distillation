import copy
import hashlib
import json
import unittest
from pathlib import Path

from scripts.posttraining.b2d220_pool_admission import (
    admit_b2d220_route,
    validate_inventory,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = REPO_ROOT / "protocol" / "manifests" / "inventory" / "b2d220" / "b2d220_route_inventory_v1.json"
POOL_PATH = REPO_ROOT / "src" / "onsite_common" / "posttraining" / "v1" / "pool.py"
COMPETITION_PATH = REPO_ROOT / "src" / "onsite_common" / "evaluation" / "competition_v1.py"


class B2D220PoolAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
        cls.route_id = next(
            route["route_id"]
            for family in cls.inventory["families"]
            for route in family["assignments"]
            if route["split"] == "train_seed"
        )
        cls.manifest = {
            "status": "complete",
            "files": [
                {
                    "path": "episode.json",
                    "size": 1,
                    "sha256": "a" * 64,
                    "size_verified": True,
                    "sha256_verified": True,
                }
            ],
            "native_decoder_replay_passed": True,
            "selected_sample_count": 2,
            "teacher_student_same_frame": True,
            "model": "vad",
            "checkpoint_sha256": "c" * 64,
            "route_version": "route-v1",
            "map_version": "map-v1",
            "seed": 1,
            "label_source": "teacher_actual_control",
        }
        cls.labels = {
            "candidate_count": 9,
            "feasible_count": 7,
            "complex_scene": False,
            "strong_teacher": True,
        }

    def result(self, **overrides):
        value = {
            "entry_status": "Finished",
            "eligible": True,
            "evaluator_namespace": "b2d_native",
            "route_id": self.route_id,
            "records": [
                {
                    "route_id": self.route_id,
                    "status": "Completed",
                    "scores": {"score_composed": 80.0},
                }
            ],
        }
        value.update(overrides)
        return value

    def decide(self, result=None, manifest=None, labels=None, inventory=None):
        return admit_b2d220_route(
            result or self.result(),
            inventory=inventory or self.inventory,
            raw_manifest=self.manifest if manifest is None else manifest,
            label_audit=self.labels if labels is None else labels,
        )

    def test_valid_train_seed_route_is_accepted(self):
        decision = self.decide()
        self.assertTrue(decision["accepted"], decision)
        self.assertEqual(decision["split"], "train_seed")
        self.assertEqual(decision["evaluator_namespace"], "b2d_native")

    def test_validation_route_is_rejected(self):
        inventory = copy.deepcopy(self.inventory)
        route = next(
            route
            for family in inventory["families"]
            for route in family["assignments"]
            if route["split"] == "iterative_validation"
        )
        decision = self.decide(result=self.result(route_id=route["route_id"]), inventory=inventory)
        self.assertFalse(decision["accepted"])
        self.assertIn("split_not_train_seed", decision["reasons"])

    def test_holdout_route_is_rejected(self):
        inventory = copy.deepcopy(self.inventory)
        route = next(
            route
            for family in inventory["families"]
            for route in family["assignments"]
            if route["split"] == "frozen_holdout"
        )
        decision = self.decide(result=self.result(route_id=route["route_id"]), inventory=inventory)
        self.assertFalse(decision["accepted"])
        self.assertIn("split_not_train_seed", decision["reasons"])

    def test_score_below_seventy_is_rejected(self):
        result = self.result()
        result["records"][0]["scores"]["score_composed"] = 69.99
        decision = self.decide(result=result)
        self.assertIn("route_score_below_minimum", decision["reasons"])

    def test_high_score_with_collision_is_rejected(self):
        result = self.result()
        result["records"][0]["collisions_vehicle"] = 1
        decision = self.decide(result=result)
        self.assertIn("hard_infraction:collisions_vehicle", decision["reasons"])

    def test_watchdog_is_rejected(self):
        result = self.result(external_watchdog={"timeout": 1})
        decision = self.decide(result=result)
        self.assertIn("infrastructure_failure_or_watchdog", decision["reasons"])

    def test_incomplete_manifest_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["status"] = "partial"
        decision = self.decide(manifest=manifest)
        self.assertIn("raw_manifest_incomplete", decision["reasons"])

    def test_decoder_replay_failure_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["native_decoder_replay_passed"] = False
        decision = self.decide(manifest=manifest)
        self.assertIn("native_decoder_replay_failed", decision["reasons"])

    def test_teacher_student_frame_mismatch_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["teacher_student_same_frame"] = False
        decision = self.decide(manifest=manifest)
        self.assertIn("teacher_student_frame_mismatch", decision["reasons"])

    def test_three_feasible_candidates_are_low_quality(self):
        labels = copy.deepcopy(self.labels)
        labels["feasible_count"] = 3
        decision = self.decide(labels=labels)
        self.assertIn("low_quality_reject", decision["reasons"])

    def test_complex_scene_four_feasible_candidates_are_accepted(self):
        labels = copy.deepcopy(self.labels)
        labels["complex_scene"] = True
        labels["feasible_count"] = 4
        decision = self.decide(labels=labels)
        self.assertTrue(decision["accepted"], decision)

    def test_inventory_must_be_exactly_220_unique_routes(self):
        inventory = copy.deepcopy(self.inventory)
        inventory["families"] = inventory["families"][:-1]
        _, errors = validate_inventory(inventory)
        self.assertIn("inventory_route_count_not_220", errors)
        self.assertIn("inventory_split_counts_invalid", errors)

    def test_inventory_is_pinned_to_official_v004_xml(self):
        self.assertEqual(self.inventory["schema_version"], "b2d220_official_v004_inventory_v2")
        self.assertEqual(self.inventory["source"]["xml_sha256"], "885debbc3d87f14351b521d8da0dc9d25fcee1f0d926ed1c92cc9ff62504ca45")
        self.assertEqual(self.inventory["inventory"]["family_count"], 42)
        self.assertEqual(self.inventory["split_policy"]["targets"], {
            "train_seed": 132,
            "iterative_validation": 44,
            "frozen_holdout": 44,
        })

    def test_original_pool_and_evaluator_sources_are_present_and_unchanged(self):
        self.assertTrue(POOL_PATH.is_file())
        self.assertTrue(COMPETITION_PATH.is_file())
        before_pool = hashlib.sha256(POOL_PATH.read_bytes()).hexdigest()
        before_competition = hashlib.sha256(COMPETITION_PATH.read_bytes()).hexdigest()
        self.decide()
        self.assertEqual(before_pool, hashlib.sha256(POOL_PATH.read_bytes()).hexdigest())
        self.assertEqual(before_competition, hashlib.sha256(COMPETITION_PATH.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
