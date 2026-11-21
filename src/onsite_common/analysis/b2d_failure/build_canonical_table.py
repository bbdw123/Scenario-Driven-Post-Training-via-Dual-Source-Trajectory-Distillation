"""Build all evidence tables, checks, priority tiers and the report in one CPU command."""

from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd
import yaml

from .download_sources import EXTERNAL
from .parse_argus import load_argus
from .parse_b2dzoo import COUNTS, load_legacy, qualitative, route_map
from .parse_teacher_taxonomy import load_teacher
from .parse_v004 import load_current
from .compute_priority import prioritize, summarize, summarize_teacher


def run(root: Path) -> dict:
    base = root / EXTERNAL
    registry = json.loads((base / "metadata/source_registry.json").read_text())
    for item in registry["files"]:
        if (
            hashlib.sha256((root / item["path"]).read_bytes()).hexdigest()
            != item["sha256"]
        ):
            raise ValueError("source checksum mismatch: " + item["path"])
    current_rows, abilities = load_current(base, registry)
    mapping = route_map(base / "metadata/legacy_bench2drive220.xml")
    rows, legacy_audit = load_legacy(base, registry, mapping, abilities)
    rows += qualitative(base, registry, mapping, abilities)
    rows += load_teacher(base, registry, mapping, abilities)
    rows += load_argus(base, registry)
    route = pd.DataFrame(rows)
    for column in list(COUNTS) + [
        "driving_score",
        "route_completion",
        "expert_score",
        "severity",
    ]:
        route[column] = pd.to_numeric(route[column], errors="raise")
    for column in [
        "success",
        "ds100_success",
        "runtime_crash",
        "infra_unusable",
        "timeout",
        "observed",
        "teacher_solvable",
        "expert_success",
        "current_v004_verified",
    ]:
        route[column] = route[column].astype("boolean")
    current = pd.DataFrame(current_rows)
    families = summarize(route)
    teacher = summarize_teacher(route)
    cfg_path = root / "reports/b2d_public_failure_analysis_v1/reproduction.yaml"
    config = yaml.safe_load(cfg_path.read_text())
    priority = prioritize(families, teacher, current, abilities, config)
    derived = root / "data/derived/public_b2d_failure_prior_v1"
    report = root / "reports/b2d_public_failure_analysis_v1"
    derived.mkdir(parents=True, exist_ok=True)
    (report / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("route_evidence", route),
        ("family_summary", families),
        ("ability_summary", current),
        ("teacher_solvability", teacher),
    ]:
        table.to_parquet(
            derived / (name + ".parquet"),
            engine="pyarrow",
            compression="zstd",
            index=False,
        )
        # Readback must preserve rows and column names; canonical data never goes through CSV.
        reload = pd.read_parquet(derived / (name + ".parquet"))
        pd.testing.assert_frame_equal(table, reload, check_dtype=False)
    registry["analysis_config_sha256"] = hashlib.sha256(
        cfg_path.read_bytes()
    ).hexdigest()
    (derived / "source_registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    legacy = families[families.source == "b2dzoo_legacy"]
    failure_counts = []
    for model in ("UniAD", "VAD"):
        group = route[
            (route.model == model)
            & (route.evidence_kind == "route_result")
            & (route.source == "b2dzoo_legacy")
        ]
        for failure_type, count in group.failure_type.value_counts().items():
            failure_counts.append(
                dict(
                    model=model,
                    failure_type=failure_type,
                    routes=int(count),
                    protocol="legacy_b2d220",
                    definition="mutually_exclusive_primary_type",
                    denominator=220,
                )
            )
    types = pd.DataFrame(failure_counts)
    mechanisms = route[route.evidence_kind != "route_result"]
    for name, table in [
        ("current_v004_ability", current),
        ("legacy_family_failure", legacy),
        ("failure_type_summary", types),
        ("teacher_solvability", teacher),
        ("stage1_priority", priority),
        ("failure_mechanisms", mechanisms),
    ]:
        table.to_csv(report / "tables" / (name + ".csv"), index=False)
    # Keep a compact registry with every consumed source hash available to reviewers in Git.
    (report / "source_registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    metric_rows = route[route.evidence_kind == "route_result"]
    if (
        len(metric_rows) != 880
        or metric_rows.duplicated(["source", "model", "route_id"]).any()
    ):
        raise ValueError("expected four 220-route source/model grids")
    if len(teacher) != 44 or len(priority) != 88 or len(current) != 10:
        raise ValueError("unexpected family/model coverage")
    expert = metric_rows[metric_rows.model == "PDM-Lite"]
    valid_expert = expert[expert.observed & ~expert.infra_unusable]
    valid_lead = metric_rows[
        (metric_rows.model == "LEAD")
        & metric_rows.observed
        & ~metric_rows.infra_unusable
    ]
    metrics = dict(
        status="PUBLIC_PRIOR_READY_NOT_TRAINING_READY",
        owner="Chenbw0",
        python_version=platform.python_version(),
        registered_source_files=len(registry["files"]),
        registered_source_bytes=registry["registered_bytes"],
        gpu_used=False,
        legacy=legacy_audit,
        route_evidence_rows=len(route),
        numeric_route_grid_rows=len(metric_rows),
        qualitative_rows=len(mechanisms),
        current_ability_rows=len(current),
        teacher=dict(
            expected=220,
            valid=len(valid_expert),
            ds100_success=int(valid_expert.ds100_success.sum()),
            mean_ds=float(valid_expert.driving_score.mean()),
            missing_or_infra=220 - len(valid_expert),
        ),
        community_lead=dict(
            expected=220,
            valid=len(valid_lead),
            mean_ds=float(valid_lead.driving_score.mean()),
        ),
        tier_counts={
            model: priority[priority.model == model].tier.value_counts().to_dict()
            for model in ("UniAD", "VAD")
        },
        checks={
            "source_checksums": True,
            "parquet_roundtrip": True,
            "protocol_separation": True,
            "missingness_preserved": True,
            "route_mapping_coverage": True,
            "community_mapping_matches_legacy": True,
        },
        analysis_config=config,
    )
    (report / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    from plot_report import render

    render(
        report, current, legacy, types, teacher, priority, mechanisms, metrics, registry
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root.resolve()), indent=2, allow_nan=False))
