"""Regression tests for protocol mixing, missing outcomes and ranking decisions."""

import sys
from pathlib import Path

import pandas as pd
import pytest

from src.onsite_common.analysis.b2d_failure.parse_b2dzoo import COUNTS, parse_record
from src.onsite_common.analysis.b2d_failure.compute_priority import prioritize, summarize, summarize_teacher
from src.onsite_common.analysis.b2d_failure.download_sources import write_snapshot


def sample(status="Completed", collision=False):
    infractions = {k: [] for k in COUNTS.values()}
    infractions["min_speed_infractions"] = ["speed warning"]
    if collision:
        infractions["collisions_vehicle"] = ["collision"]
    return dict(
        status=status,
        infractions=infractions,
        scores=dict(score_composed=60 if collision else 100, score_route=100),
    )


def test_completed_with_collision_is_failure():
    row = parse_record(sample(collision=True), {})
    assert row["success"] is False and row["failure_type"] == "collision_vehicle"
    assert parse_record(sample(), {})["success"] is True


def test_missing_score_is_null_not_zero_or_success():
    row = parse_record(None, {}, empty_endpoint=True)
    assert row["driving_score"] is None and row["success"] is None
    assert row["runtime_crash"] is None and row["infra_unusable"] is True


def test_tickruntime_is_policy_timeout_not_assumed_crash():
    row = parse_record(sample(status="Failed - TickRuntime"), {})
    assert row["timeout"] is True and row["runtime_crash"] is False
    assert row["failure_type"] == "timeout"


def test_missing_and_crashed_routes_stay_in_coverage():
    common = dict(
        source="test",
        source_version="test",
        protocol="legacy_b2d220",
        evidence_level="B",
        model="UniAD",
        scenario_family="test",
        evidence_kind="route_result",
    )
    rows = [
        parse_record(sample(collision=True), dict(common)),
        parse_record(None, dict(common)),
        parse_record(sample(status="Failed - Simulation crashed"), dict(common)),
    ]
    row = summarize(pd.DataFrame(rows)).iloc[0]
    assert row.expected_routes == 3 and row.observed_routes == 1
    assert row.failure_rate == 1 and row.failure_rate_lower == pytest.approx(1 / 3)
    assert row.failure_rate_upper == 1


def test_global_rate_infraction_is_rejected():
    record = sample()
    record["infractions"]["collisions_vehicle"] = 1.2
    with pytest.raises(TypeError):
        parse_record(record, {})


def test_pinned_source_is_immutable(tmp_path):
    path = tmp_path / "source.json"
    write_snapshot(path, b"{}")
    write_snapshot(path, b"{}")
    with pytest.raises(ValueError):
        write_snapshot(path, b"changed")


def test_protocol_groups_are_not_pooled():
    rows = []
    for protocol in ["b2d_0.0.4", "legacy_b2d220"]:
        row = dict(
            source="test",
            source_version="test",
            protocol=protocol,
            evidence_level="B",
            model="UniAD",
            scenario_family="test",
            evidence_kind="route_result",
        )
        rows.append(parse_record(sample(collision=protocol == "legacy_b2d220"), row))
    result = summarize(pd.DataFrame(rows))
    assert len(result) == 2 and set(result.failure_rate) == {0.0, 1.0}


def test_absent_teacher_cannot_receive_priority_a():
    import yaml

    rows = []
    for model in ("UniAD", "VAD", "LEAD", "PDM-Lite"):
        for rid in range(5):
            row = dict(
                source=(
                    "b2dzoo_legacy"
                    if model in ("UniAD", "VAD")
                    else "expert_calibration"
                ),
                source_version="test",
                protocol="legacy_b2d220",
                evidence_level="B",
                model=model,
                route_id=str(rid),
                scenario_family="test",
                evidence_kind="route_result",
            )
            rows.append(
                parse_record(
                    None if model == "PDM-Lite" else sample(collision=True), row
                )
            )
    route = pd.DataFrame(rows)
    current = pd.DataFrame(
        [dict(model=m, ability="test", ability_score=10) for m in ("UniAD", "VAD")]
    )
    config = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1]
            / "reports/b2d_public_failure_analysis_v1/reproduction.yaml"
        ).read_text()
    )
    priority = prioritize(
        summarize(route), summarize_teacher(route), current, {"test": ["test"]}, config
    )
    assert set(priority.tier) == {"Do not train yet"}
    assert priority.priority_score.isna().all()
