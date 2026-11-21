"""Route evidence with explicit missingness and independently labelled qualitative notes."""

from __future__ import annotations

import html
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

COUNTS = {
    "collision_vehicle": "collisions_vehicle",
    "collision_pedestrian": "collisions_pedestrian",
    "collision_static": "collisions_layout",
    "red_light": "red_light",
    "stop_sign": "stop_infraction",
    "offroad": "outside_route_lanes",
    "route_deviation": "route_dev",
    "blocked": "vehicle_blocked",
    "route_timeout": "route_timeout",
    "scenario_timeout": "scenario_timeouts",
    "yield_violation": "yield_emergency_vehicle_infractions",
}


def route_map(path: Path) -> dict:
    routes = {}
    for node in ET.parse(path).getroot().findall("route"):
        scenarios = node.findall("./scenarios/scenario")
        families = {s.attrib["type"] for s in scenarios}
        if len(families) != 1 or node.attrib["id"] in routes:
            raise ValueError("ambiguous route identity in " + str(path))
        routes[node.attrib["id"]] = dict(
            scenario_family=families.pop(), town=node.attrib["town"]
        )
    if len(routes) != 220:
        raise ValueError("expected 220 legacy routes")
    return routes


def identity(record: dict) -> str:
    match = re.fullmatch(r"RouteScenario_(\d+)_rep0", record["route_id"])
    if not match:
        raise ValueError("unsupported repetition/route id: " + record["route_id"])
    return match.group(1)


def base_row(
    source: str,
    meta: dict,
    model: str,
    route_id: str | None,
    mapping: dict,
    abilities: dict,
    source_file: str,
) -> dict:
    family = mapping[route_id]["scenario_family"] if route_id is not None else None
    return dict(
        source=source,
        source_version=meta["commit"],
        protocol=meta["protocol"],
        evidence_level=meta["evidence_level"],
        model=model,
        route_id=route_id,
        scenario_family=family,
        town=mapping[route_id]["town"] if route_id is not None else None,
        ability=(
            ";".join(a for a, fs in abilities.items() if family in fs)
            if family
            else None
        ),
        schema_version="public_b2d_failure_prior_v1",
        evaluator_namespace=meta["protocol"],
        generator_version="public_evidence_parser_v1",
        evidence_kind="route_result",
        source_file=source_file,
        current_v004_verified=False,
        expert_model=None,
        expert_score=None,
        expert_success=None,
        teacher_solvable=None,
        confidence="source_observation_not_current_runtime_validation",
        failure_layer=None,
        failure_description=None,
    )


def parse_record(
    record: dict | None, row: dict, *, empty_endpoint: bool = False
) -> dict:
    row.update({key: None for key in COUNTS})
    row.update(
        driving_score=None,
        route_completion=None,
        success=None,
        ds100_success=None,
        status="missing_record",
        runtime_crash=None,
        infra_unusable=False,
        timeout=None,
        failure_type="unobserved",
        failure_types="",
        severity=None,
        observed=False,
    )
    if record is None:
        if empty_endpoint:
            row.update(
                status="empty_endpoint",
                infra_unusable=True,
                failure_type="infra_incomplete",
                failure_description="Empty endpoint; crash/hang not distinguishable from this artifact alone.",
            )
        return row
    status = record["status"]
    crash = "crash" in status.lower()
    row.update(status=status, observed=True, runtime_crash=crash, infra_unusable=crash)
    inf = record["infractions"]
    if set(COUNTS.values()) - set(inf):
        raise ValueError(
            "missing infraction keys: " + str(set(COUNTS.values()) - set(inf))
        )
    for key, native in COUNTS.items():
        if not isinstance(inf[native], list):
            raise TypeError("expected per-route event lists, not global rates")
        row[key] = len(inf[native])
    score, completion = float(record["scores"]["score_composed"]), float(
        record["scores"]["score_route"]
    )
    if not math.isfinite(score) or not math.isfinite(completion):
        raise ValueError("non-finite score")
    row.update(
        driving_score=score,
        route_completion=completion,
        timeout=(
            "tickruntime" in status.lower()
            or row["route_timeout"] > 0
            or row["scenario_timeout"] > 0
        ),
    )
    # A completed route may have collisions. Exclude only min-speed warnings.
    row["success"] = (
        status == "Completed"
        and completion >= 99.99
        and not any(row[k] for k in COUNTS)
    )
    row["ds100_success"] = not crash and completion >= 99.99 and score >= 99.999
    categories = []
    if crash:
        categories.append("runtime_crash")
    for key in ("collision_pedestrian", "collision_vehicle", "collision_static"):
        if row[key]:
            categories.append(key)
    if row["offroad"] or row["route_deviation"]:
        categories.append("offroad_or_deviation")
    if row["red_light"] or row["stop_sign"] or row["yield_violation"]:
        categories.append("rule_violation")
    if row["blocked"] or "blocked" in status.lower():
        categories.append("blocked")
    if row["timeout"]:
        categories.append("timeout")
    if not row["success"] and not categories:
        categories.append("other")
    row["failure_types"] = ";".join(categories)
    row["failure_type"] = categories[0] if categories else "clean"
    row["severity"] = max(
        [0.0]
        + [
            (
                1.0
                if c.startswith("collision") or c == "offroad_or_deviation"
                else (
                    0.7
                    if c == "rule_violation"
                    else 0.6 if c in ("blocked", "timeout") else 0.3
                )
            )
            for c in categories
            if c != "runtime_crash"
        ]
    )
    return row


def load_legacy(
    base: Path, registry: dict, mapping: dict, abilities: dict
) -> tuple[list, dict]:
    rows, diagnostics = [], {}
    for model, filename in [("UniAD", "UniAD-Base.json"), ("VAD", "VAD.json")]:
        data = json.loads((base / "b2dzoo_legacy" / filename).read_text())
        records = data["_checkpoint"]["records"]
        indexed = {identity(r): r for r in records}
        if len(indexed) != len(records) or set(indexed) - set(mapping):
            raise ValueError("duplicate or unmatched legacy route")
        diagnostics[model] = dict(
            actual_records=len(records),
            declared_eval_num=data["eval num"],
            declared_ds=data["driving score"],
            declared_success_rate=data["success rate"],
            missing_route_ids=sorted(set(mapping) - set(indexed)),
        )
        for rid in sorted(mapping, key=int):
            row = base_row(
                "b2dzoo_legacy",
                registry["sources"]["b2dzoo_legacy"],
                model,
                rid,
                mapping,
                abilities,
                "b2dzoo_legacy/" + filename,
            )
            rows.append(parse_record(indexed.get(rid), row))
    return rows, diagnostics


def qualitative(base: Path, registry: dict, mapping: dict, abilities: dict) -> list:
    """Parse author-written HTML table without downloading videos or executing HTML."""
    content = (base / "b2dzoo_legacy/analysis.md").read_text()
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", content, flags=re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
        if len(cells) != 7:
            continue
        text = [html.unescape(re.sub("<[^>]+>", " ", cell)).strip() for cell in cells]
        if text[1] not in ("UniAD-Base", "VAD-Base"):
            continue
        match = re.search(r"gifs/(\d+)_", tr)
        if not match:
            raise ValueError("qualitative row lacks route identity")
        rid = match.group(1)
        row = base_row(
            "b2dzoo_legacy",
            registry["sources"]["b2dzoo_legacy"],
            "UniAD" if text[1] == "UniAD-Base" else "VAD",
            rid,
            mapping,
            abilities,
            "b2dzoo_legacy/analysis.md",
        )
        row.update(
            evidence_kind="author_qualitative",
            failure_description=text[-1],
            failure_type=(
                "author_reports_success"
                if text[-2] == "√"
                else "author_reports_failure"
            ),
            confidence="official_author_qualitative_example_not_population_frequency",
        )
        description = text[-1].lower()
        if text[-2] == "√":
            layer = None
        elif "detect" in description and (
            "fails to detect" in description or "not detect" in description
        ):
            layer = "perception"
        elif "predicts wrong" in description:
            layer = "motion_prediction"
        elif "blocked" in description:
            layer = "planning_control_stall"
        elif "stop" in description or "red light" in description:
            layer = "planning_or_rule_compliance"
        else:
            layer = "planning_control"
        row["failure_layer"] = layer
        rows.append(row)
    if len(rows) != 20:
        raise ValueError("expected ten examples per model")
    return rows
