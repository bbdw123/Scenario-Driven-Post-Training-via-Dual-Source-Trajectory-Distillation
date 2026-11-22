"""Tests for the round-level B2D220 DAgger contract."""

import copy
import json
import unittest
from pathlib import Path

from scripts.posttraining.b2d220_dagger_round import (
    SCHEMA_VERSION,
    validate_collection_plan,
    validate_dagger_round,
)
from scripts.posttraining.b2d220_pool_admission import validate_inventory


ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = ROOT / "protocol/manifests/inventory/b2d220/b2d220_route_inventory_v1.json"
CHECKPOINT = "a" * 64
NEXT_CHECKPOINT = "b" * 64


def _inventory():
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


def _split_ids(inventory, split):
    lookup, errors = validate_inventory(inventory)
    assert not errors, errors
    return [route_id for route_id, item in lookup.items() if item.get("split") == split]


def _plan(inventory, round_index=1):
    return {
        "schema_version": SCHEMA_VERSION,
        "round_index": round_index,
        "anchor_role": "official_m0" if round_index == 1 else "previous_student",
        "input_student_checkpoint_sha256": CHECKPOINT,
        "previous_selected_checkpoint_sha256": None if round_index == 1 else CHECKPOINT,
        "collection_split": "train_seed",
        "collection_route_ids": _split_ids(inventory, "train_seed")[:2],
        "collection_roles": ["teacher_takeover", "m0_anchor"] if round_index == 1 else ["teacher_takeover"],
        "validation_route_ids": _split_ids(inventory, "iterative_validation"),
        "holdout_route_ids": _split_ids(inventory, "frozen_holdout"),
        "drive_mode": "shadow",
        "takeover_mode": "teacher_2s",
        "collect_data": True,
        "validation_teacher_enabled": False,
        "holdout_collection_enabled": False,
        "rollout_id": "b2d220-r%02d-rollout" % round_index,
        "is_new_student_rollout": True,
    }


def _round(inventory, round_index=1):
    plan = _plan(inventory, round_index)
    return {
        "collection_plan": plan,
        "student_rollout": {
            "status": "complete",
            "student_checkpoint_sha256": CHECKPOINT,
            "episode_ids": [
                "episode-r%02d-teacher" % round_index,
                "episode-r%02d-anchor" % round_index,
            ],
        },
        "teacher_supervision": {
            "status": "complete",
            "episode_ids": ["episode-r%02d-teacher" % round_index],
        },
        "pool": {
            "status": "frozen",
            "source_checkpoint_sha256": CHECKPOINT,
            "accepted_episode_ids": [
                "episode-r%02d-teacher" % round_index,
                "episode-r%02d-anchor" % round_index,
            ],
            "new_episode_ids": [
                "episode-r%02d-teacher" % round_index,
                "episode-r%02d-anchor" % round_index,
            ],
            "prior_episode_ids": [],
            "new_role_counts": {
                "teacher_takeover": 1,
                "m0_anchor": 1 if round_index == 1 else 0,
            },
        },
        "training": {
            "status": "complete",
            "input_checkpoint_sha256": CHECKPOINT,
            "selected_checkpoint_sha256": NEXT_CHECKPOINT,
        },
        "validation": {
            "status": "complete",
            "pure_student": True,
            "takeover_mode": "off",
            "collection_disabled": True,
            "checkpoint_sha256": NEXT_CHECKPOINT,
            "route_split": "iterative_validation",
        },
        "holdout": {"status": "not_run"},
    }


class DaggerRoundTests(unittest.TestCase):
    def test_collection_plan_requires_training_routes_and_teacher_mode(self):
        inventory = _inventory()
        result = validate_collection_plan(_plan(inventory), inventory=inventory)
        self.assertTrue(result["accepted"], result)

        invalid = copy.deepcopy(_plan(inventory))
        invalid["collection_route_ids"] = _split_ids(inventory, "iterative_validation")[:1]
        result = validate_collection_plan(invalid, inventory=inventory)
        self.assertFalse(result["accepted"])
        self.assertIn("collection_routes_not_train_seed", result["reasons"])

    def test_completed_round_requires_new_rollout(self):
        inventory = _inventory()
        record = _round(inventory)
        result = validate_dagger_round(record, inventory=inventory)
        self.assertTrue(result["accepted"], result)

        record["collection_plan"]["is_new_student_rollout"] = False
        result = validate_dagger_round(record, inventory=inventory)
        self.assertFalse(result["accepted"])
        self.assertIn("new_student_rollout_not_attested", result["reasons"])

    def test_later_round_must_use_previous_selected_student(self):
        inventory = _inventory()
        previous = _round(inventory, 1)
        current = _round(inventory, 2)
        current["collection_plan"]["input_student_checkpoint_sha256"] = NEXT_CHECKPOINT
        current["collection_plan"]["previous_selected_checkpoint_sha256"] = NEXT_CHECKPOINT
        current["student_rollout"]["student_checkpoint_sha256"] = NEXT_CHECKPOINT
        current["pool"]["source_checkpoint_sha256"] = NEXT_CHECKPOINT
        current["training"]["input_checkpoint_sha256"] = NEXT_CHECKPOINT
        result = validate_dagger_round(
            current, inventory=inventory, previous_round=previous
        )
        self.assertTrue(result["accepted"], result)

        current["collection_plan"]["input_student_checkpoint_sha256"] = CHECKPOINT
        result = validate_dagger_round(
            current, inventory=inventory, previous_round=previous
        )
        self.assertFalse(result["accepted"])
        self.assertIn("round_input_not_previous_training_output", result["reasons"])

    def test_holdout_is_not_used_during_dagger(self):
        inventory = _inventory()
        record = _round(inventory)
        record["holdout"]["status"] = "complete"
        result = validate_dagger_round(record, inventory=inventory)
        self.assertFalse(result["accepted"])
        self.assertIn("holdout_used_before_final_round", result["reasons"])


if __name__ == "__main__":
    unittest.main()
