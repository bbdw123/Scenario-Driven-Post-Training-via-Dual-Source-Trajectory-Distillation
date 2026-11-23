"""Named Stage-1 B2D220 route pools backed by reviewed source manifests.

A pool is a deterministic route selection prior. Its train_seed partition is
not by itself evidence of a current model failure or a valid Teacher label.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.onsite_common.routes import stage1_selection
from src.onsite_common.posttraining.engine.checkpoints import sha256_file

POOL_PATHS = {
    "uniad_27_train": stage1_selection.RELATIVE,
    "b2d220_train": "protocol/manifests/stages/stage1/route_sets/b2d220_train_route_set_v1.json",
    "vad_failure_prior": "protocol/manifests/stages/stage1/route_sets/vad_stage1_route_set_v1.json",
}
VAD_FAMILIES = "protocol/manifests/stages/stage1/families/vad_stage1_family_set_v1.json"
INVENTORY = stage1_selection.INVENTORY
ROLE_KEYS = stage1_selection.ROLE_KEYS


def build_vad_failure_prior(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    family_path, inventory_path = root / VAD_FAMILIES, root / INVENTORY
    family_set = json.loads(family_path.read_text(encoding="utf-8"))
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if (family_set.get("schema_version") != "vad_stage1_family_set_v1" or
            family_set.get("model") != "vad" or family_set.get("dataset") != "b2d220" or
            family_set.get("status") != "candidate_prior_not_training_authorization" or
            family_set.get("split_manifest") != INVENTORY or
            family_set.get("evaluator_namespace") != "b2d_proxy" or
            inventory.get("schema_version") != "shared_b2d220_split_v1" or
            inventory.get("project_seed") != family_set.get("project_seed")):
        raise ValueError("VAD candidate family set or B2D220 inventory contract is invalid")
    families = family_set.get("families")
    if not isinstance(families, list) or not families or len(families) != len(set(families)):
        raise ValueError("VAD failure prior families must be unique and nonempty")
    assignments = {row["family"]: row["assignments"] for row in inventory["families"]}
    route_details = {item["route_id"]: item
                     for rows in inventory["inventory"]["families"].values() for item in rows}
    roles: dict[str, list[dict[str, Any]]] = {key: [] for key in ROLE_KEYS}
    for family in families:
        assigned = assignments.get(family)
        if assigned is None or len(assigned) != 5:
            raise ValueError("VAD candidate family lacks its five frozen B2D220 routes: {}".format(family))
        counts = {key: 0 for key in ROLE_KEYS}
        for item in assigned:
            role, route_id = item["split"], item["route_id"]
            detail = route_details.get(route_id)
            if role not in roles or detail is None or detail["scenario_family"] != family:
                raise ValueError("VAD candidate split/inventory identity mismatch: {}".format(route_id))
            counts[role] += 1
            roles[role].append({"route_id": route_id, "scenario_family": family,
                                "town": detail["town"], "split_role": role})
        if counts != {"train_seed": 3, "iterative_validation": 1, "frozen_holdout": 1}:
            raise ValueError("VAD candidate family must preserve the frozen 3/1/1 split")
    route_ids = [row["route_id"] for rows in roles.values() for row in rows]
    if len(route_ids) != 5 * len(families) or len(set(route_ids)) != len(route_ids):
        raise ValueError("VAD candidate pool has overlapping train/validation/holdout routes")
    return {
        "schema_version": "vad_stage1_route_set_v1", "pool_name": "vad_failure_prior",
        "model": "vad", "dataset": "b2d220", "status": "candidate_prior_not_training_authorization",
        "capture_allowed": False, "training_allowed": False,
        "families": families, "family_count": len(families),
        "split_algorithm": inventory["algorithm_version"],
        "project_seed": inventory["project_seed"],
        "evaluator_namespace": family_set["evaluator_namespace"],
        "generator_version": "vad_family_prior_plus_fixed_b2d220_split_v1",
        "source_sha256": {VAD_FAMILIES: sha256_file(family_path), INVENTORY: sha256_file(inventory_path)},
        "roles": roles,
        "note": "VAD public failure prior is diagnostic; local failure, Teacher and VAD runtime gates are required before collection/training.",
    }


def build_b2d220_train(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    path = root / INVENTORY
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if (inventory.get("schema_version") != "b2d220_official_v004_inventory_v2"
            or inventory.get("dataset") != "b2d220"
            or inventory.get("inventory", {}).get("total_routes") != 220):
        raise ValueError("canonical B2D220 inventory is invalid")
    roles: dict[str, list[dict[str, Any]]] = {key: [] for key in ROLE_KEYS}
    for family in inventory.get("families", []):
        family_name = family.get("family")
        for assignment in family.get("assignments", []):
            route_id = assignment.get("route_id")
            split = assignment.get("split")
            if split not in roles or not isinstance(route_id, str):
                raise ValueError("canonical B2D220 assignment is invalid")
            detail = next((item for item in inventory["inventory"]["families"][family_name]
                           if item["route_id"] == route_id), None)
            if detail is None:
                raise ValueError("canonical B2D220 route identity is missing: " + route_id)
            roles[split].append({"route_id": route_id,
                                 "scenario_family": family_name,
                                 "town": detail["town"],
                                 "split_role": split})
    expected = {"train_seed": 132, "iterative_validation": 44, "frozen_holdout": 44}
    if {key: len(value) for key, value in roles.items()} != expected:
        raise ValueError("canonical B2D220 split counts are invalid")
    route_ids = [item["route_id"] for rows in roles.values() for item in rows]
    if len(route_ids) != 220 or len(set(route_ids)) != 220:
        raise ValueError("canonical B2D220 route IDs are not unique")
    return {
        "schema_version": "b2d220_route_set_v1",
        "pool_name": "b2d220_train",
        "model": "uniad",
        "dataset": "b2d220",
        "status": "canonical_train_validation_holdout",
        "capture_allowed": True,
        "training_allowed": True,
        "family_count": inventory["inventory"]["family_count"],
        "split_algorithm": inventory["split_policy"]["name"],
        "project_seed": inventory["split_policy"]["seed"],
        "evaluator_namespace": "b2d_native",
        "source_sha256": {INVENTORY: sha256_file(path)},
        "roles": roles,
    }


def load(root: Path, pool_name: str) -> tuple[dict[str, Any], Path]:
    """Return a validated fixed pool and its physical manifest path."""
    relative = POOL_PATHS.get(pool_name)
    if relative is None:
        raise ValueError("unknown Stage-1 route pool: {}; choices={}".format(
            pool_name, ",".join(sorted(POOL_PATHS))))
    root = Path(root).resolve()
    path = root / relative
    if pool_name == "b2d220_train":
        observed = json.loads(path.read_text(encoding="utf-8"))
        expected = build_b2d220_train(root)
        if observed != expected:
            raise ValueError("canonical B2D220 route set differs from inventory")
    elif pool_name == "uniad_27_train":
        observed = stage1_selection.load(root)
        if (observed.get("model") != "uniad" or observed.get("dataset") != "b2d220" or
                observed.get("capture_allowed") is not True or
                observed.get("training_allowed") is not False):
            raise ValueError("UniAD Stage-1 route pool model/dataset mismatch")
    else:
        if not path.is_file():
            raise FileNotFoundError("VAD candidate route set missing: {}".format(path))
        observed = json.loads(path.read_text(encoding="utf-8"))
        expected = build_vad_failure_prior(root)
        if observed != expected:
            raise ValueError("VAD candidate route set differs from reviewed family/inventory sources")
    return observed, path
