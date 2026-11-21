"""Frozen UniAD Stage-1 route partition from the published failure analysis.

Tier A is a 27-family selection prior, not a confirmed current M0 route score.
The existing B2D220 inventory owns its deterministic 3/1/1 assignment.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.onsite_common.posttraining.engine.checkpoints import sha256_file

RELATIVE = "protocol/manifests/stages/stage1/route_sets/uniad_stage1_route_set_v1.json"
PRIOR = "reports/b2d_public_failure_analysis_v1/tables/stage1_priority.csv"
INVENTORY = "protocol/manifests/inventory/b2d220/b2d220_route_inventory_v1.json"
LEGACY = "protocol/manifests/evidence/public_b2d/uniad_b2dzoo_legacy_route_scores_v1.json"
ROLE_KEYS = ("train_seed", "iterative_validation", "frozen_holdout")


def build(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    prior = root / PRIOR
    inventory = root / INVENTORY
    legacy = root / LEGACY
    with prior.open(newline="", encoding="utf-8") as stream:
        tier_a = [row["scenario_family"] for row in csv.DictReader(stream)
                  if row["model"] == "UniAD" and row["tier"] == "A"]
    if len(tier_a) != 27 or len(set(tier_a)) != 27:
        raise ValueError("UniAD Stage-1 published Tier A must have exactly 27 families")
    inv = json.loads(inventory.read_text(encoding="utf-8"))
    if (inv.get("schema_version") != "shared_b2d220_split_v1" or
            inv.get("inventory", {}).get("total_routes") != 220 or
            inv.get("inventory", {}).get("family_count") != 44):
        raise ValueError("B2D220 inventory/split provenance is invalid")
    assignments = {item["family"]: item["assignments"] for item in inv["families"]}
    route_details = {row["route_id"]: row
                     for family, rows in inv["inventory"]["families"].items()
                     for row in rows}
    compact = json.loads(legacy.read_text(encoding="utf-8"))
    if (compact.get("schema_version") != "uniad_b2dzoo_legacy_route_scores_v1" or
            compact.get("evaluator_namespace") != "legacy_b2d220" or
            compact.get("route_count") != len(compact.get("routes", {}))):
        raise ValueError("compact published legacy route prior is invalid")
    prior_results = compact["routes"]
    roles: dict[str, list[dict[str, Any]]] = {key: [] for key in ROLE_KEYS}
    for family in tier_a:
        rows = assignments.get(family)
        if rows is None or len(rows) != 5:
            raise ValueError("selected family lacks its five fixed route identities: {}".format(family))
        seen = {key: 0 for key in ROLE_KEYS}
        for row in rows:
            role = row["split"]
            if role not in roles or row["route_id"] not in route_details:
                raise ValueError("invalid fixed split route/role in {}".format(family))
            detail = route_details[row["route_id"]]
            if detail["scenario_family"] != family:
                raise ValueError("inventory family mismatch for {}".format(row["route_id"]))
            seen[role] += 1
            old = prior_results.get(row["route_id"])
            roles[role].append({
                "route_id": row["route_id"], "scenario_family": family,
                "town": detail["town"], "split_role": role,
                "published_legacy_status": old.get("status") if old else None,
                "published_legacy_b2d_score": (
                    old.get("score_composed") if old else None),
            })
        if seen != {"train_seed": 3, "iterative_validation": 1, "frozen_holdout": 1}:
            raise ValueError("family 3/1/1 partition is invalid: {}".format(family))
    if any(len(roles[key]) != n for key, n in (("train_seed", 81),
                                               ("iterative_validation", 27),
                                               ("frozen_holdout", 27))):
        raise ValueError("UniAD 27-family split cardinality is invalid")
    if len({item["route_id"] for group in roles.values() for item in group}) != 135:
        raise ValueError("Stage-1 train/validation/holdout route identities overlap")
    # Respect family priority; within a family prefer known weak M0 prior while
    # unknown legacy records remain eligible but are not invented as failures.
    family_rank = {family: index for index, family in enumerate(tier_a)}
    roles["train_seed"].sort(key=lambda row: (
        family_rank[row["scenario_family"]],
        row["published_legacy_b2d_score"] is None,
        float(row["published_legacy_b2d_score"] or 0),
        row["route_id"],
    ))
    return {
        "schema_version": "uniad_stage1_route_set_v1",
        "dataset": "b2d220", "model": "uniad",
        "status": "route_selection_prior_teacher_label_pending",
        "capture_allowed": True, "training_allowed": False,
        "family_selection": "published_failure_prior_tier_a",
        "family_count": 27, "families": tier_a,
        "split_algorithm": inv["algorithm_version"],
        "project_seed": inv["project_seed"],
        "evaluator_namespace": "b2d_proxy",
        "generator_version": "published_prior_plus_fixed_b2d220_split_v1",
        "source_sha256": {PRIOR: sha256_file(prior), INVENTORY: sha256_file(inventory),
                          LEGACY: sha256_file(legacy)},
        "roles": roles,
        "note": "Published old-protocol route score is a prior only; current M0 failure and Teacher solvability require real local verification. Frozen holdout is evaluation-only.",
    }


def load(root: Path) -> dict[str, Any]:
    path = Path(root).resolve() / RELATIVE
    if not path.is_file():
        raise FileNotFoundError("fixed Stage-1 UniAD route set missing: {}".format(path))
    observed = json.loads(path.read_text(encoding="utf-8"))
    expected = build(root)
    if observed != expected:
        raise ValueError("fixed UniAD Stage-1 route set differs from frozen sources/split")
    return observed


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    target = a.output or root / RELATIVE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build(root), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                      encoding="utf-8")
    print(target)
