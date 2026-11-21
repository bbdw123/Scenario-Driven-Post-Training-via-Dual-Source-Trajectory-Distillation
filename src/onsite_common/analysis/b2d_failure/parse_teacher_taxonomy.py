"""Pair only community LEAD/PDM runs from the same released calibration."""

from __future__ import annotations
import json
from pathlib import Path
from .parse_b2dzoo import base_row, identity, parse_record


def load_teacher(base: Path, registry: dict, mapping: dict, abilities: dict) -> list:
    repo = base / "expert_calibration/repository"
    own_mapping = json.loads((repo / "results/expert/route_scenario.json").read_text())
    if set(own_mapping) != set(mapping) or any(
        own_mapping[k] != mapping[k]["scenario_family"] for k in mapping
    ):
        raise ValueError("community and legacy XML route mappings differ")
    by_model = {}
    for model, sub, filename in [
        ("LEAD", "per_route", "checkpoint_endpoint.json"),
        ("PDM-Lite", "expert/per_route", "endpoint.json"),
    ]:
        indexed = {}
        for rid in mapping:
            path = repo / "results" / sub / rid / filename
            data = json.loads(path.read_text())
            records = data["_checkpoint"]["records"]
            if len(records) > 1 or (records and identity(records[0]) != rid):
                raise ValueError("ambiguous community endpoint: " + str(path))
            row = base_row(
                "expert_calibration",
                registry["sources"]["expert_calibration"],
                model,
                rid,
                mapping,
                abilities,
                str(path.relative_to(base)),
            )
            indexed[rid] = parse_record(
                records[0] if records else None, row, empty_endpoint=not records
            )
        by_model[model] = indexed
    for rid, model_row in by_model["LEAD"].items():
        expert = by_model["PDM-Lite"][rid]
        valid = expert["observed"] and not expert["infra_unusable"]
        model_valid = model_row["observed"] and not model_row["infra_unusable"]
        model_row.update(
            expert_model="PDM-Lite",
            expert_score=expert["driving_score"] if valid else None,
            expert_success=expert["ds100_success"] if valid else None,
            teacher_solvable=(
                expert["ds100_success"]
                if valid and model_valid and not model_row["ds100_success"]
                else None
            ),
        )
    return [row for indexed in by_model.values() for row in indexed.values()]
