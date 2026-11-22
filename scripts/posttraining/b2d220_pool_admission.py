"""Auditable, isolated admission checks for the B2D220 training pool.

This module deliberately does not import or modify the existing OnSite
competition_v1 pool implementation.  It validates one native B2D route at a
time against the frozen 220-route inventory and the raw/label provenance
contract used by the B2D M1 experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple


SCHEMA_VERSION = "b2d220_pool_admission_v1"
EVALUATOR_NAMESPACE = "b2d_native"
DEFAULT_MIN_ROUTE_SCORE = 70.0
EXPECTED_INVENTORY_ROUTE_COUNT = 220
EXPECTED_SPLIT_COUNTS = {
    "train_seed": 132,
    "iterative_validation": 44,
    "frozen_holdout": 44,
}
HARD_INFRACTION_FIELDS = (
    "collisions_layout",
    "collisions_pedestrian",
    "collisions_vehicle",
    "red_light",
    "stop_infraction",
    "outside_route_lanes",
    "route_dev",
    "vehicle_blocked",
    "route_timeout",
    "scenario_timeouts",
    "yield_emergency_vehicle_infractions",
)


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _nonempty_violation(value: Any) -> bool:
    """Return whether a violation field contains a real violation."""

    if value is None or value is False:
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return math.isfinite(float(value)) and float(value) > 0.0
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "none", "null", "[]"}
    return bool(value)


def _iter_inventory_entries(inventory: Mapping[str, Any]) -> Iterable[Dict[str, Any]]:
    """Yield normalized route entries from supported frozen inventory shapes."""

    yielded: Dict[str, Dict[str, Any]] = {}
    nested = inventory.get("inventory")

    def add(entry: Mapping[str, Any], family: Optional[str] = None) -> None:
        route_id = entry.get("route_id")
        if route_id is None:
            return
        route_id = str(route_id)
        normalized = dict(entry)
        normalized["route_id"] = route_id
        if family and not normalized.get("family"):
            normalized["family"] = family
        yielded.setdefault(route_id, normalized)

    for entry in _as_list(inventory.get("routes")):
        if _is_mapping(entry):
            add(entry)

    # The canonical inventory stores split assignments in root families and
    # route metadata in inventory.families.<family>.
    family_metadata = nested.get("families") if _is_mapping(nested) else {}
    for family_block in _as_list(inventory.get("families")):
        if not _is_mapping(family_block):
            continue
        family = family_block.get("family")
        metadata_by_route: Dict[str, Mapping[str, Any]] = {}
        metadata = family_metadata.get(family, []) if _is_mapping(family_metadata) else []
        for item in _as_list(metadata):
            if _is_mapping(item) and item.get("route_id") is not None:
                metadata_by_route[str(item["route_id"])] = item
        for assignment in _as_list(family_block.get("assignments")):
            if not _is_mapping(assignment):
                continue
            route_id = assignment.get("route_id")
            if route_id is None:
                continue
            merged = dict(metadata_by_route.get(str(route_id), {}))
            merged.update(dict(assignment))
            add(merged, str(family) if family is not None else None)

    # Also accept a direct mapping of family names to route lists.
    for family_key in ("families",):
        value = inventory.get(family_key)
        if not _is_mapping(value):
            continue
        for family, entries in value.items():
            for entry in _as_list(entries):
                if _is_mapping(entry):
                    add(entry, str(family))

    for entry in yielded.values():
        yield entry


def validate_inventory(inventory: Mapping[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Validate the frozen B2D220 inventory and return route lookup plus errors."""

    errors: List[str] = []
    if not _is_mapping(inventory):
        return {}, ["inventory_invalid"]

    entries = list(_iter_inventory_entries(inventory))
    route_ids = [str(entry["route_id"]) for entry in entries]
    # Count IDs from the authoritative assignment list before normalization.
    # This preserves duplicate detection even though the normalized lookup is
    # keyed by route_id.
    raw_route_ids: List[str] = []
    for route in _as_list(inventory.get("routes")):
        if _is_mapping(route) and route.get("route_id") is not None:
            raw_route_ids.append(str(route["route_id"]))
    for family_block in _as_list(inventory.get("families")):
        if not _is_mapping(family_block):
            continue
        for assignment in _as_list(family_block.get("assignments")):
            if _is_mapping(assignment) and assignment.get("route_id") is not None:
                raw_route_ids.append(str(assignment["route_id"]))
    if not raw_route_ids:
        raw_route_ids = list(route_ids)

    if len(raw_route_ids) != EXPECTED_INVENTORY_ROUTE_COUNT or len(route_ids) != EXPECTED_INVENTORY_ROUTE_COUNT:
        errors.append("inventory_route_count_not_220")
    if len(set(raw_route_ids)) != len(raw_route_ids) or len(set(route_ids)) != len(route_ids):
        errors.append("inventory_duplicate_route_id")

    split_counts: Dict[str, int] = {}
    for entry in entries:
        split = entry.get("split")
        split_counts[str(split)] = split_counts.get(str(split), 0) + 1
    if split_counts != EXPECTED_SPLIT_COUNTS:
        errors.append("inventory_split_counts_invalid")

    lookup = {str(entry["route_id"]): entry for entry in entries}
    return lookup, errors


def _records_from_result(route_result: Mapping[str, Any]) -> List[Any]:
    records = route_result.get("records")
    if records is None and _is_mapping(route_result.get("result")):
        records = route_result["result"].get("records")
    return _as_list(records)


def _route_record(route_result: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    records = _records_from_result(route_result)
    if len(records) != 1 or not _is_mapping(records[0]):
        return None
    return records[0]


def _route_id_from_result(route_result: Mapping[str, Any], record: Optional[Mapping[str, Any]]) -> Optional[str]:
    route_id = route_result.get("route_id")
    if route_id is None and record is not None:
        route_id = record.get("route_id")
    return None if route_id is None else str(route_id)


def _score_from_result(route_result: Mapping[str, Any], record: Mapping[str, Any]) -> Optional[float]:
    scores = record.get("scores")
    if not _is_mapping(scores):
        scores = route_result.get("scores")
    if not _is_mapping(scores):
        return None
    value = scores.get("score_composed")
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _has_infrastructure_failure(route_result: Mapping[str, Any], record: Optional[Mapping[str, Any]]) -> bool:
    sources: List[Mapping[str, Any]] = [route_result]
    if record is not None:
        sources.append(record)
    keys = (
        "infrastructure_failure",
        "carla_failure",
        "evaluator_failure",
        "execution_error",
        "run_error",
        "external_watchdog",
    )
    for source in sources:
        for key in keys:
            if key in source and _nonempty_violation(source.get(key)):
                return True
    return False


def _manifest_identity(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    identity = manifest.get("identity")
    if not _is_mapping(identity):
        identity = manifest.get("source_identity")
    merged = dict(identity) if _is_mapping(identity) else {}
    for key in (
        "model",
        "checkpoint_sha256",
        "route_version",
        "map_version",
        "seed",
        "label_source",
        "training_label_source",
    ):
        if key in manifest and key not in merged:
            merged[key] = manifest[key]
    return merged


def _manifest_reasons(
    manifest: Optional[Mapping[str, Any]],
    *,
    route_id: Optional[str],
    expected_model: Optional[str],
    expected_checkpoint_sha256: Optional[str],
    expected_route_version: Optional[str],
    expected_map_version: Optional[str],
    expected_seed: Optional[Any],
) -> List[str]:
    reasons: List[str] = []
    if not _is_mapping(manifest):
        return ["raw_manifest_missing"]
    if manifest.get("status") != "complete":
        reasons.append("raw_manifest_incomplete")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        reasons.append("raw_manifest_files_missing")
    else:
        for index, item in enumerate(files):
            if not _is_mapping(item):
                reasons.append("raw_manifest_file_invalid:%d" % index)
                continue
            size = item.get("size_bytes", item.get("size"))
            digest = item.get("sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                reasons.append("raw_manifest_sha256_missing:%d" % index)
            try:
                if int(size) < 0:
                    raise ValueError
            except (TypeError, ValueError):
                reasons.append("raw_manifest_size_missing:%d" % index)
            # A manifest may carry verification receipts, or an existing local
            # path can be checked directly without changing the source file.
            verified = item.get("sha256_verified") is True and item.get("size_verified") is True
            path_value = item.get("path")
            if not verified and isinstance(path_value, str) and Path(path_value).is_file():
                path = Path(path_value)
                actual_size = path.stat().st_size
                actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
                verified = actual_size == int(size) and actual_sha == digest
            if not verified:
                reasons.append("raw_manifest_file_unverified:%d" % index)

    decoder = manifest.get("native_decoder_replay_passed", manifest.get("decoder_replay_passed"))
    if decoder is not True:
        reasons.append("native_decoder_replay_failed")
    try:
        selected_count = int(manifest.get("selected_sample_count", 0))
    except (TypeError, ValueError):
        selected_count = 0
    if selected_count <= 0:
        reasons.append("selected_sample_count_not_positive")
    same_frame = manifest.get("teacher_student_same_frame", manifest.get("same_frame"))
    if same_frame is not True:
        reasons.append("teacher_student_frame_mismatch")

    identity = _manifest_identity(manifest)
    required = ("model", "checkpoint_sha256", "route_version", "map_version", "seed")
    for key in required:
        if key not in identity or identity[key] in (None, ""):
            reasons.append("source_identity_missing:%s" % key)
    if not identity.get("label_source", identity.get("training_label_source")):
        reasons.append("training_label_source_missing")
    checks = (
        ("model", expected_model),
        ("checkpoint_sha256", expected_checkpoint_sha256),
        ("route_version", expected_route_version),
        ("map_version", expected_map_version),
        ("seed", expected_seed),
    )
    for key, expected in checks:
        if expected is not None and str(identity.get(key)) != str(expected):
            reasons.append("source_identity_mismatch:%s" % key)
    if route_id is not None and identity.get("route_id") not in (None, route_id):
        reasons.append("source_identity_mismatch:route_id")
    return reasons


def _label_reasons(label_audit: Optional[Mapping[str, Any]]) -> List[str]:
    if not _is_mapping(label_audit):
        return ["label_audit_missing"]
    try:
        candidate_count = int(label_audit.get("candidate_count"))
        feasible_count = int(label_audit.get("feasible_count"))
    except (TypeError, ValueError):
        return ["label_audit_counts_invalid"]
    if candidate_count != 9 or feasible_count < 0 or feasible_count > candidate_count:
        return ["label_audit_counts_invalid"]
    if feasible_count <= 3:
        return ["low_quality_reject"]
    complex_scene = bool(label_audit.get("complex_scene"))
    strong_teacher = bool(label_audit.get("strong_teacher")) or str(
        label_audit.get("teacher_strength", "")
    ).lower() in {"strong", "high"}
    minimum = 4 if complex_scene else (7 if strong_teacher else 6)
    if feasible_count < minimum:
        return ["feasible_count_below_threshold:%d" % minimum]
    return []


def admit_b2d220_route(
    route_result: Mapping[str, Any],
    *,
    inventory: Mapping[str, Any],
    raw_manifest: Optional[Mapping[str, Any]],
    label_audit: Optional[Mapping[str, Any]],
    min_route_score: float = DEFAULT_MIN_ROUTE_SCORE,
    expected_model: Optional[str] = None,
    expected_checkpoint_sha256: Optional[str] = None,
    expected_route_version: Optional[str] = None,
    expected_map_version: Optional[str] = None,
    expected_seed: Optional[Any] = None,
) -> Dict[str, Any]:
    """Return an auditable admission decision for one B2D220 route."""

    route_result = route_result if _is_mapping(route_result) else {}
    lookup, inventory_errors = validate_inventory(inventory)
    record = _route_record(route_result)
    route_id = _route_id_from_result(route_result, record)
    entry = lookup.get(route_id) if route_id is not None else None
    reasons: List[str] = list(inventory_errors)
    if route_id is None:
        reasons.append("route_id_missing")
    elif entry is None:
        reasons.append("route_not_in_inventory")
    elif entry.get("split") != "train_seed":
        reasons.append("split_not_train_seed")

    if route_result.get("entry_status") != "Finished":
        reasons.append("entry_status_not_finished")
    if route_result.get("eligible") is not True:
        reasons.append("route_not_eligible")
    if record is None:
        reasons.append("records_count_not_one_or_record_invalid")
    else:
        if record.get("status") != "Completed":
            reasons.append("route_status_not_completed")
        score = _score_from_result(route_result, record)
        if score is None:
            reasons.append("score_composed_not_finite")
        elif score < float(min_route_score):
            reasons.append("route_score_below_minimum")
        for field in HARD_INFRACTION_FIELDS:
            infractions_block = record.get("infractions")
            if not _is_mapping(infractions_block):
                infractions_block = route_result.get("infractions")
            value = record.get(field, infractions_block.get(field) if _is_mapping(infractions_block) else route_result.get(field))
            if _nonempty_violation(value):
                reasons.append("hard_infraction:%s" % field)
        if _has_infrastructure_failure(route_result, record):
            reasons.append("infrastructure_failure_or_watchdog")

    if route_result.get("evaluator_namespace") not in (None, EVALUATOR_NAMESPACE):
        reasons.append("evaluator_namespace_mismatch")
    reasons.extend(
        _manifest_reasons(
            raw_manifest,
            route_id=route_id,
            expected_model=expected_model,
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_route_version=expected_route_version,
            expected_map_version=expected_map_version,
            expected_seed=expected_seed,
        )
    )
    reasons.extend(_label_reasons(label_audit))

    score_value = None
    if record is not None:
        score_value = _score_from_result(route_result, record)
    infractions: Dict[str, Any] = {}
    for field in HARD_INFRACTION_FIELDS + ("min_speed_infractions",):
        if record is not None and field in record:
            infractions[field] = record[field]
        elif record is not None and _is_mapping(record.get("infractions")) and field in record["infractions"]:
            infractions[field] = record["infractions"][field]
        elif field in route_result:
            infractions[field] = route_result[field]
        elif _is_mapping(route_result.get("infractions")) and field in route_result["infractions"]:
            infractions[field] = route_result["infractions"][field]

    return {
        "schema_version": SCHEMA_VERSION,
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "route_id": route_id,
        "family": entry.get("family", entry.get("scenario_family")) if entry else None,
        "split": entry.get("split") if entry else None,
        "evaluator_namespace": EVALUATOR_NAMESPACE,
        "b2d_route_score": score_value,
        "b2d_infractions": infractions,
        "min_route_score": float(min_route_score),
        "inventory_route_count": len(lookup),
    }


def _load_json(path: str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--raw-manifest", required=True)
    parser.add_argument("--label-audit", required=True)
    parser.add_argument("--min-route-score", type=float, default=DEFAULT_MIN_ROUTE_SCORE)
    parser.add_argument("--expected-model")
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--expected-route-version")
    parser.add_argument("--expected-map-version")
    parser.add_argument("--expected-seed")
    args = parser.parse_args(argv)
    decision = admit_b2d220_route(
        _load_json(args.result_json),
        inventory=_load_json(args.inventory),
        raw_manifest=_load_json(args.raw_manifest),
        label_audit=_load_json(args.label_audit),
        min_route_score=args.min_route_score,
        expected_model=args.expected_model,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        expected_route_version=args.expected_route_version,
        expected_map_version=args.expected_map_version,
        expected_seed=args.expected_seed,
    )
    print(json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if decision["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
