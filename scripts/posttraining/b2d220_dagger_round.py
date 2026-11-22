"""Validate the round-level B2D220 DAgger contract.

The route admission module validates one native route.  This module validates
the boundary between collection, training and pure-student validation so a
later round cannot be represented by extra epochs on an unchanged dataset.
It is intentionally pure and does not launch CARLA, mutate a pool, or change
the existing OnSite competition_v1 admission path.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from scripts.posttraining.b2d220_pool_admission import (
        EXPECTED_INVENTORY_ROUTE_COUNT,
        validate_inventory,
    )
except ImportError:  # Direct execution from scripts/posttraining.
    from b2d220_pool_admission import (  # type: ignore
        EXPECTED_INVENTORY_ROUTE_COUNT,
        validate_inventory,
    )


SCHEMA_VERSION = "b2d220_dagger_round_v1"
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


def _mapping(value: Any) -> Optional[Mapping[str, Any]]:
    return value if isinstance(value, Mapping) else None


def _strings(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _unique(values: Sequence[str]) -> bool:
    return len(values) == len(set(values))


def _sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256.fullmatch(value))


def _status(value: Any, expected: str, reasons: List[str], field: str) -> None:
    if not _mapping(value) or value.get("status") != expected:
        reasons.append("%s_status_not_%s" % (field, expected))


def _route_sets(inventory: Mapping[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    lookup, errors = validate_inventory(inventory)
    if len(lookup) != EXPECTED_INVENTORY_ROUTE_COUNT:
        errors = list(errors) + ["inventory_lookup_not_220"]
    return lookup, errors


def _check_routes(
    name: str,
    route_ids: Sequence[str],
    expected_split: str,
    lookup: Mapping[str, Mapping[str, Any]],
    reasons: List[str],
) -> None:
    if not route_ids:
        reasons.append("%s_routes_empty" % name)
        return
    if not _unique(route_ids):
        reasons.append("%s_routes_duplicate" % name)
    unknown = [route_id for route_id in route_ids if route_id not in lookup]
    if unknown:
        reasons.append("%s_routes_unknown" % name)
    wrong_split = [
        route_id for route_id in route_ids
        if route_id in lookup and lookup[route_id].get("split") != expected_split
    ]
    if wrong_split:
        reasons.append("%s_routes_not_%s" % (name, expected_split))


def _same_set(values: Sequence[str], expected: Sequence[str]) -> bool:
    return set(values) == set(expected) and _unique(values)


def validate_collection_plan(
    plan: Mapping[str, Any],
    *,
    inventory: Mapping[str, Any],
    previous_round: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate the pre-collection gate for one DAgger round."""

    reasons: List[str] = []
    lookup, inventory_errors = _route_sets(inventory)
    reasons.extend(inventory_errors)

    if plan.get("schema_version") != SCHEMA_VERSION:
        reasons.append("round_schema_invalid")
    try:
        round_index = int(plan.get("round_index"))
    except (TypeError, ValueError):
        round_index = 0
    if round_index < 1:
        reasons.append("round_index_invalid")

    train_routes = _strings(plan.get("collection_route_ids"))
    _check_routes("collection", train_routes, "train_seed", lookup, reasons)
    if plan.get("collection_split") != "train_seed":
        reasons.append("collection_split_not_train_seed")
    roles = set(_strings(plan.get("collection_roles")))
    if "teacher_takeover" not in roles:
        reasons.append("teacher_takeover_collection_missing")

    validation_routes = _strings(plan.get("validation_route_ids"))
    expected_validation = [
        route_id for route_id, entry in lookup.items()
        if entry.get("split") == "iterative_validation"
    ]
    if not _same_set(validation_routes, expected_validation):
        reasons.append("validation_routes_do_not_match_inventory")

    holdout_routes = _strings(plan.get("holdout_route_ids"))
    expected_holdout = [
        route_id for route_id, entry in lookup.items()
        if entry.get("split") == "frozen_holdout"
    ]
    if not _same_set(holdout_routes, expected_holdout):
        reasons.append("holdout_routes_do_not_match_inventory")

    checkpoint = plan.get("input_student_checkpoint_sha256")
    if not _sha(checkpoint):
        reasons.append("input_student_checkpoint_sha256_invalid")

    if round_index == 1:
        if plan.get("anchor_role") != "official_m0":
            reasons.append("round_one_anchor_not_official_m0")
        if plan.get("previous_selected_checkpoint_sha256") is not None:
            reasons.append("round_one_has_previous_checkpoint")
        if "m0_anchor" not in roles:
            reasons.append("round_one_m0_anchor_collection_missing")
    else:
        previous_sha = plan.get("previous_selected_checkpoint_sha256")
        if not _sha(previous_sha) or previous_sha != checkpoint:
            reasons.append("round_input_not_previous_selected_checkpoint")
        if previous_round is None:
            reasons.append("previous_round_manifest_missing")
        else:
            previous_plan = _mapping(previous_round.get("collection_plan"))
            previous_index_value = previous_round.get("round_index")
            if previous_index_value is None and previous_plan:
                previous_index_value = previous_plan.get("round_index")
            try:
                previous_index = int(previous_index_value)
            except (TypeError, ValueError):
                previous_index = 0
            if previous_index != round_index - 1:
                reasons.append("previous_round_index_not_consecutive")
            previous_training = _mapping(previous_round.get("training"))
            if not previous_training or previous_training.get("selected_checkpoint_sha256") != checkpoint:
                reasons.append("round_input_not_previous_training_output")

    if plan.get("drive_mode") != "shadow":
        reasons.append("collection_drive_mode_not_shadow")
    if plan.get("takeover_mode") != "teacher_2s":
        reasons.append("collection_takeover_mode_not_teacher_2s")
    if plan.get("collect_data") is not True:
        reasons.append("collection_data_disabled")
    if plan.get("validation_teacher_enabled") is not False:
        reasons.append("validation_teacher_not_disabled")
    if plan.get("holdout_collection_enabled") is not False:
        reasons.append("holdout_collection_not_disabled")
    rollout_id = plan.get("rollout_id")
    if not isinstance(rollout_id, str) or not rollout_id.strip():
        reasons.append("rollout_id_missing")
    if plan.get("is_new_student_rollout") is not True:
        reasons.append("new_student_rollout_not_attested")

    return {
        "schema_version": SCHEMA_VERSION,
        "accepted": not reasons,
        "reasons": reasons,
        "round_index": round_index,
        "collection_route_count": len(train_routes),
        "inventory_route_count": len(lookup),
    }


def validate_dagger_round(
    record: Mapping[str, Any],
    *,
    inventory: Mapping[str, Any],
    previous_round: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate a completed DAgger round and its pure-student gate."""

    reasons: List[str] = []
    plan = _mapping(record.get("collection_plan"))
    if plan is None:
        reasons.append("collection_plan_missing")
    else:
        plan_result = validate_collection_plan(
            plan, inventory=inventory, previous_round=previous_round
        )
        reasons.extend(plan_result["reasons"])

    input_sha = plan.get("input_student_checkpoint_sha256") if plan else None
    round_index = plan.get("round_index") if plan else 0

    pool = _mapping(record.get("pool"))
    _status(pool, "frozen", reasons, "pool")
    if pool:
        if pool.get("source_checkpoint_sha256") != input_sha:
            reasons.append("pool_source_checkpoint_mismatch")
        accepted = _strings(pool.get("accepted_episode_ids"))
        new_ids = _strings(pool.get("new_episode_ids"))
        prior_ids = _strings(pool.get("prior_episode_ids"))
        if not accepted or not _unique(accepted):
            reasons.append("pool_accepted_episode_ids_invalid")
        if not new_ids or not _unique(new_ids):
            reasons.append("pool_new_episode_ids_invalid")
        if not set(new_ids).issubset(set(accepted)):
            reasons.append("pool_new_episode_ids_not_accepted")
        if set(new_ids) & set(prior_ids):
            reasons.append("pool_reuses_prior_episode")
        new_role_counts = _mapping(pool.get("new_role_counts"))
        if not new_role_counts:
            reasons.append("pool_new_role_counts_missing")
        else:
            try:
                teacher_count = int(new_role_counts.get("teacher_takeover", 0))
                anchor_count = int(new_role_counts.get("m0_anchor", 0))
            except (TypeError, ValueError):
                teacher_count = anchor_count = 0
            if teacher_count < 1:
                reasons.append("pool_new_teacher_takeover_missing")
            if round_index == 1 and anchor_count < 1:
                reasons.append("pool_new_m0_anchor_missing")

    training = _mapping(record.get("training"))
    _status(training, "complete", reasons, "training")
    selected_sha = None
    if training:
        selected_sha = training.get("selected_checkpoint_sha256")
        if training.get("input_checkpoint_sha256") != input_sha:
            reasons.append("training_input_checkpoint_mismatch")
        if not _sha(selected_sha):
            reasons.append("selected_checkpoint_sha256_invalid")

    rollout = _mapping(record.get("student_rollout"))
    _status(rollout, "complete", reasons, "student_rollout")
    if rollout:
        if rollout.get("student_checkpoint_sha256") != input_sha:
            reasons.append("rollout_student_checkpoint_mismatch")
        if not _strings(rollout.get("episode_ids")):
            reasons.append("rollout_episode_ids_empty")

    teacher = _mapping(record.get("teacher_supervision"))
    _status(teacher, "complete", reasons, "teacher_supervision")
    if teacher:
        teacher_ids = _strings(teacher.get("episode_ids"))
        rollout_ids = _strings(rollout.get("episode_ids")) if rollout else []
        if not teacher_ids or not _unique(teacher_ids):
            reasons.append("teacher_episode_ids_invalid")
        if not set(teacher_ids).issubset(set(rollout_ids)):
            reasons.append("teacher_episode_not_from_current_rollout")

    validation = _mapping(record.get("validation"))
    _status(validation, "complete", reasons, "validation")
    if validation:
        if validation.get("pure_student") is not True:
            reasons.append("validation_not_pure_student")
        if validation.get("takeover_mode") != "off":
            reasons.append("validation_takeover_not_off")
        if validation.get("collection_disabled") is not True:
            reasons.append("validation_collection_not_disabled")
        if validation.get("checkpoint_sha256") != selected_sha:
            reasons.append("validation_checkpoint_mismatch")
        if validation.get("route_split") != "iterative_validation":
            reasons.append("validation_route_split_invalid")

    holdout = _mapping(record.get("holdout"))
    if holdout and holdout.get("status") not in ("not_run", "sealed_after_final_round"):
        reasons.append("holdout_used_before_final_round")

    return {
        "schema_version": SCHEMA_VERSION,
        "accepted": not reasons,
        "reasons": reasons,
        "round_index": round_index,
        "input_student_checkpoint_sha256": input_sha,
        "selected_checkpoint_sha256": selected_sha,
    }


def _load(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError("JSON root must be an object: %s" % path)
    return value


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-json", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--previous-round", type=Path)
    parser.add_argument("--phase", choices=("collection", "completed"), default="completed")
    args = parser.parse_args(argv)

    record = _load(args.round_json)
    inventory = _load(args.inventory)
    previous = _load(args.previous_round) if args.previous_round else None
    if args.phase == "collection":
        result = validate_collection_plan(record, inventory=inventory, previous_round=previous)
    else:
        result = validate_dagger_round(record, inventory=inventory, previous_round=previous)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
