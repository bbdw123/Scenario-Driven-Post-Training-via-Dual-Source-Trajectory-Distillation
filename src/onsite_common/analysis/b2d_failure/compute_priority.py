"""Transparent multi-source family priors; no pooled experiment interpretation."""

from __future__ import annotations
import pandas as pd


def summarize(routes: pd.DataFrame) -> pd.DataFrame:
    metric = routes[routes.evidence_kind == "route_result"]
    rows = []
    for (source, protocol, level, model, family), group in metric.groupby(
        ["source", "protocol", "evidence_level", "model", "scenario_family"], sort=True
    ):
        valid = group[
            group.observed.fillna(False) & ~group.infra_unusable.fillna(False)
        ]
        n, denominator = len(group), len(valid)
        failures = int((valid.success == False).sum())
        missing = n - denominator
        failures_only = valid[valid.success == False]
        dominant = (
            failures_only.failure_type.value_counts().index[0]
            if len(failures_only)
            else "none_observed"
        )
        rows.append(
            dict(
                source=source,
                protocol=protocol,
                evidence_level=level,
                model=model,
                source_version=group.source_version.iloc[0],
                schema_version="public_b2d_failure_prior_v1",
                evaluator_namespace=protocol,
                generator_version="public_evidence_parser_v1",
                scenario_family=family,
                expected_routes=n,
                observed_routes=denominator,
                missing_or_infra=missing,
                dominant_failure=dominant,
                coverage=denominator / n,
                failed_routes=failures,
                failure_rate=failures / denominator if denominator else None,
                failure_rate_lower=failures / n,
                failure_rate_upper=(failures + missing) / n,
                mean_driving_score=valid.driving_score.mean() if denominator else None,
                severity=valid.severity.mean() if denominator else None,
                infra_fraction=float(group.infra_unusable.fillna(False).sum()) / n,
                all_outcome_non_success_rate=float(
                    (~group.success.fillna(False).astype(bool)).sum()
                )
                / n,
            )
        )
    return pd.DataFrame(rows)


def summarize_teacher(routes: pd.DataFrame) -> pd.DataFrame:
    evidence = routes[
        (routes.source == "expert_calibration")
        & (routes.evidence_kind == "route_result")
    ]
    rows = []
    for family, group in evidence[evidence.model == "PDM-Lite"].groupby(
        "scenario_family"
    ):
        valid = group[
            group.observed.fillna(False) & ~group.infra_unusable.fillna(False)
        ]
        lead = evidence[
            (evidence.model == "LEAD") & (evidence.scenario_family == family)
        ]
        valid_lead = lead[
            lead.observed.fillna(False) & ~lead.infra_unusable.fillna(False)
        ]
        paired = valid_lead.merge(
            valid[["route_id", "ds100_success"]],
            on="route_id",
            suffixes=("_lead", "_expert"),
        )
        failures = paired[paired.ds100_success_lead == False]
        count = int(valid.ds100_success.sum())
        conditional = count / len(valid) if len(valid) else None
        rows.append(
            dict(
                source="expert_calibration",
                protocol="community_legacy_b2d220",
                evidence_level="D",
                source_version=group.source_version.iloc[0],
                schema_version="public_b2d_failure_prior_v1",
                evaluator_namespace="community_legacy_b2d220",
                generator_version="public_evidence_parser_v1",
                scenario_family=family,
                expert_model="PDM-Lite",
                expected_routes=len(group),
                expert_valid=len(valid),
                expert_unusable=len(group) - len(valid),
                expert_ds100_success=count,
                expert_success_rate=conditional,
                expert_success_lower=count / len(group),
                expert_success_upper=(count + len(group) - len(valid)) / len(group),
                coverage=len(valid) / len(group),
                expert_mean_ds=valid.driving_score.mean(),
                paired_valid=len(paired),
                lead_failures_paired=len(failures),
                lead_fail_expert_succeed=int(failures.ds100_success_expert.sum()),
                lead_fixable_given_failed=(
                    float(failures.ds100_success_expert.mean())
                    if len(failures)
                    else None
                ),
                teacher_solvability=(
                    "FIXABLE_PRIOR"
                    if conditional is not None and conditional >= 0.8
                    else (
                        "TEACHER_HARD_CANDIDATE"
                        if conditional is not None
                        else "UNCERTAIN"
                    )
                ),
                current_v004_verified=False,
                note="LEAD/PDM pairs only; not UniAD/VAD corrective-state labels",
            )
        )
    return pd.DataFrame(rows)


def prioritize(
    families: pd.DataFrame,
    teacher: pd.DataFrame,
    current: pd.DataFrame,
    abilities: dict,
    config: dict,
) -> pd.DataFrame:
    rows = []
    limits, weights = config["thresholds"], config["weights"]
    legacy = families[families.source == "b2dzoo_legacy"]
    for _, f in legacy.iterrows():
        family, model = f.scenario_family, f.model
        member = [a for a, fs in abilities.items() if family in fs]
        scores = current[
            (current.model == model) & current.ability.isin(member)
        ].ability_score
        if len(scores) != len(member) or not member:
            raise ValueError("unmapped family ability")
        t = teacher[teacher.scenario_family == family].iloc[0]
        weakness = float((100 - scores).mean() / 100)
        complete = pd.notna(f.failure_rate) and pd.notna(t.expert_success_rate)
        priority = (
            (
                weights["current_weakness"] * weakness
                + weights["legacy_failure"] * f.failure_rate
                + weights["severity"] * f.severity
                + weights["teacher_solvability"] * t.expert_success_rate
                - weights["infrastructure_penalty"] * (1 - t.coverage)
            )
            if complete
            else None
        )
        if (
            not complete
            or f.coverage < limits["min_legacy_coverage"]
            or t.coverage < limits["min_teacher_coverage"]
        ):
            tier, reason = (
                "Do not train yet",
                "Evidence coverage insufficient; verify locally first",
            )
        elif (
            f.failure_rate >= limits["high_legacy_failure"]
            and t.expert_success_rate >= limits["high_teacher_success"]
            and 1 - t.coverage <= limits["max_infrastructure_fraction"] + 1e-9
        ):
            tier, reason = (
                "A",
                "High legacy weakness + solvable expert prior; verify our shadow teacher first",
            )
        elif f.failure_rate >= limits["tier_b_failure"]:
            tier, reason = (
                "B",
                "Weakness present; teacher difficulty or lower failure rate requires targeted validation",
            )
        else:
            tier, reason = "C", "Lower legacy failure prior; retain coverage/replay"
        model_diff = (
            legacy[legacy.scenario_family == family].set_index("model").failure_rate
        )
        shared = (
            model_diff.UniAD >= limits["high_legacy_failure"]
            and model_diff.VAD >= limits["high_legacy_failure"]
        )
        rows.append(
            dict(
                model=model,
                scenario_family=family,
                abilities=";".join(member),
                dominant_failure=f.dominant_failure,
                current_ability_weakness=weakness,
                current_weakness_is_ability_prior=True,
                legacy_failure_rate=f.failure_rate,
                legacy_coverage=f.coverage,
                legacy_failure_lower=f.failure_rate_lower,
                legacy_failure_upper=f.failure_rate_upper,
                severity=f.severity,
                teacher_success_prior=t.expert_success_rate,
                teacher_coverage=t.coverage,
                infrastructure_uncertainty=1 - t.coverage,
                priority_score=priority,
                tier=tier,
                reason=reason,
                ownership=(
                    "Shared weak family"
                    if shared
                    else (
                        "UniAD-specific"
                        if model_diff.UniAD - model_diff.VAD >= 0.2 - 1e-9
                        else (
                            "VAD-specific"
                            if model_diff.VAD - model_diff.UniAD >= 0.2 - 1e-9
                            else "Shared comparison"
                        )
                    )
                ),
                teacher_solvability=t.teacher_solvability,
                evidence_levels="A+B+D",
                current_runtime_verified=False,
                allowed_next_action="local teacher validation on training routes; never train exact validation routes",
            )
        )
    return pd.DataFrame(rows).sort_values(
        ["model", "tier", "priority_score", "scenario_family"],
        ascending=[True, True, False, True],
    )
