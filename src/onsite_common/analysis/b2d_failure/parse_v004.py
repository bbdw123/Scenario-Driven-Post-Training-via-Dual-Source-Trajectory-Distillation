"""Read official ability aggregates; no synthetic per-route v0.0.4 scores."""

from __future__ import annotations
import ast
from pathlib import Path


def load_current(base: Path, registry: dict) -> tuple[list, dict]:
    lines = (base / "official_v004/v004_update.md").read_text().splitlines()
    header = None
    values = {}
    for line in lines:
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if cells[0] == "Method":
            header = cells
        elif cells[0] in ("UniAD", "VAD"):
            if header is None:
                raise ValueError("missing current result header")
            values[cells[0]] = {k: float(v) for k, v in zip(header[1:], cells[1:])}
    if set(values) != {"UniAD", "VAD"}:
        raise ValueError("missing official model row")
    tree = ast.parse((base / "official_v004/ability_benchmark.py").read_text())
    assignments = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "Ability" for t in n.targets)
    ]
    if len(assignments) != 1:
        raise ValueError("ambiguous official Ability mapping")
    abilities = {
        k: list(dict.fromkeys(v))
        for k, v in ast.literal_eval(assignments[0].value).items()
    }
    rows = []
    for model, stats in values.items():
        for ability in abilities:
            rows.append(
                dict(
                    source="official_v004",
                    source_version=registry["sources"]["official_v004"]["commit"],
                    protocol="b2d_0.0.4",
                    evaluator_namespace="b2d_0.0.4",
                    schema_version="public_b2d_failure_prior_v1",
                    generator_version="public_evidence_parser_v1",
                    evidence_level="A",
                    evidence_kind="official_aggregate",
                    model=model,
                    ability=ability,
                    ability_score=stats[ability],
                    driving_score=stats["Driving Score"],
                    success_rate=stats["Success Rate"],
                    current_v004_verified=True,
                )
            )
    return rows, abilities
