"""Load the pinned competition_v1 score semantics without reimplementing them.

The official evaluator remains the only producer of a route score.  This module
only loads the vendored, manifest-verified score model and traffic-rule policy
so short-horizon Teacher candidates use the same aggregate and event deductions.
"""
from __future__ import annotations

import hashlib
import json
import runpy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_ROOT = _PROJECT_ROOT / "third_party" / "official_evaluation" / "competition_v1"
_SCORE_MODEL_RELATIVE = "evaluateUtils/score_model.py"
_COMPLIANCE_POLICY_RELATIVE = (
    "evaluateUtils/TrafficRule_compliance/compliance_policy.py"
)


@dataclass(frozen=True)
class CompetitionV1ScoreContract:
    """Manifest-bound functions and constants from one official snapshot."""

    source_commit: str
    score_model_sha256: str
    compliance_policy_sha256: str
    dimension_weights: Mapping[str, float]
    efficiency_exponent: float
    violation_points: Mapping[str, float]
    calculate_total_score: Callable[..., float]
    calculate_compliance_score: Callable[..., Tuple[float, float, list]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_files(root: Path) -> Tuple[str, Mapping[str, str]]:
    manifest_path = root / "SOURCE_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("official evaluator manifest is missing: {}".format(manifest_path))
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_commit = payload.get("source_commit")
    files = payload.get("files")
    if not isinstance(source_commit, str) or not source_commit:
        raise ValueError("official evaluator manifest has no source_commit")
    if not isinstance(files, list) or not files:
        raise ValueError("official evaluator manifest has no file inventory")
    inventory = {}
    for item in files:
        if not isinstance(item, Mapping) or not isinstance(item.get("path"), str):
            raise ValueError("official evaluator manifest contains an invalid file entry")
        sha = item.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            raise ValueError("official evaluator manifest contains an invalid file hash")
        inventory[item["path"]] = sha
    return source_commit, inventory


def _verified_namespace(
    root: Path, relative: str, inventory: Mapping[str, str]
) -> Tuple[Mapping[str, Any], str]:
    path = root / "EvaluationSystem" / relative
    if not path.is_file():
        raise FileNotFoundError("official evaluator source is missing: {}".format(path))
    actual = _sha256(path)
    expected = inventory.get(relative)
    if expected is None:
        raise ValueError("official evaluator source is absent from the manifest: {}".format(relative))
    if actual != expected:
        raise ValueError("official evaluator source hash mismatch: {}".format(path))
    namespace = runpy.run_path(str(path))
    return namespace, actual


@lru_cache(maxsize=2)
def _load_cached(root_string: str) -> CompetitionV1ScoreContract:
    root = Path(root_string).resolve()
    source_commit, inventory = _manifest_files(root)
    score_model, score_hash = _verified_namespace(root, _SCORE_MODEL_RELATIVE, inventory)
    compliance, compliance_hash = _verified_namespace(root, _COMPLIANCE_POLICY_RELATIVE, inventory)
    weights = score_model.get("DIMENSION_WEIGHTS")
    exponent = score_model.get("EFFICIENCY_EXPONENT")
    total = score_model.get("calculate_total_score")
    compliance_score = compliance.get("calculate_compliance_score")
    violation_points = compliance.get("ALLOWED_VIOLATION_POINTS")
    if (not isinstance(weights, Mapping) or
            set(weights) != {"safety", "comfort", "compliance"} or
            not isinstance(exponent, (int, float)) or
            not isinstance(violation_points, Mapping) or
            not callable(total) or not callable(compliance_score)):
        raise ValueError("official competition_v1 score sources expose an unexpected contract")
    normalized_weights = {name: float(weights[name]) for name in ("safety", "comfort", "compliance")}
    normalized_points = {str(name): float(value) for name, value in violation_points.items()}
    return CompetitionV1ScoreContract(
        source_commit=source_commit,
        score_model_sha256=score_hash,
        compliance_policy_sha256=compliance_hash,
        dimension_weights=normalized_weights,
        efficiency_exponent=float(exponent),
        violation_points=normalized_points,
        calculate_total_score=total,
        calculate_compliance_score=compliance_score,
    )


def load_competition_v1_score_contract(
    root: Optional[Path] = None,
) -> CompetitionV1ScoreContract:
    """Return the manifest-verified score functions for the current snapshot."""

    return _load_cached(str((root or _DEFAULT_ROOT).resolve()))
