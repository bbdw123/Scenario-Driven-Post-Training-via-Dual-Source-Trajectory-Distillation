"""ARGUS is mechanism evidence, not current route-score evidence."""

from pathlib import Path
from .parse_b2dzoo import base_row


def load_argus(base: Path, registry: dict) -> list:
    text = (base / "argus/README.md").read_text()
    for fragment in ("UniAD", "VAD", "ASE 2025", "no matter how many times we restart"):
        if fragment not in text:
            raise ValueError("ARGUS README contract changed: " + fragment)
    rows = []
    for model in ("UniAD", "VAD"):
        row = base_row(
            "argus",
            registry["sources"]["argus"],
            model,
            None,
            {},
            {},
            "argus/README.md",
        )
        row.update(
            evidence_kind="literature_mechanism",
            failure_type="blocked_or_stall",
            failure_layer="policy_or_control",
            confidence="paper_and_repository_mechanism_only",
            failure_description="Bad-policy routes may repeatedly fail; repeated restart is not a solution. ARGUS uses runtime takeover, unlike our shadow teacher.",
        )
        rows.append(row)
    paper = (base / "argus/paper_2511.09032v1.html").read_text()
    for word in ("collision", "Stall", "Stop"):
        if word not in paper:
            raise ValueError("ARGUS paper taxonomy changed")
    for model in ("UniAD", "VAD"):
        for kind, description in {
            "collision": "Paper measures collision violations per kilometre; a mechanism prior, not route counts.",
            "stop_violation": "Paper measures failure to obey stop signals per kilometre; not exclusively stop signs.",
            "stall": "Paper measures vehicle stalling per kilometre; valid traffic stops must remain distinguished.",
        }.items():
            row = base_row(
                "argus",
                registry["sources"]["argus"],
                model,
                None,
                {},
                {},
                "argus/paper_2511.09032v1.html",
            )
            row.update(
                source_version="arxiv:2511.09032v1",
                evidence_kind="literature_mechanism",
                failure_type=kind,
                failure_description=description,
                confidence="paper_taxonomy_not_per_route_observation",
            )
            rows.append(row)
    return rows
