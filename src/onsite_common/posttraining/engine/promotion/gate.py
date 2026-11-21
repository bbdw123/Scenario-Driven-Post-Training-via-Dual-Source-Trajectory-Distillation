"""Evidence-backed checkpoint promotion under the frozen continual protocol."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping

from ..checkpoints import sha256_file, verify_candidate

# Any intentional protocol revision requires an explicit new version and code review.
_FROZEN_PROTOCOL_SHA256 = "d23a54793cd5cafd27f64de5c5f522e9c7e3b1cfd840c0ccc6976690a15689f3"

_REQUIRED_FLAGS = (
    "target_validation_improved",
    "fixed_sentinel_ok",
    "rotating_regression_ok",
    "normal_retention_ok",
    "frozen_holdout_ok",
)


def _file_ref(reference: object, label: str) -> Path:
    if (not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
            or not isinstance(reference["path"], str)
            or not isinstance(reference["sha256"], str)):
        raise ValueError("{} needs exact path and SHA-256".format(label))
    path = Path(reference["path"])
    if sha256_file(path) != reference["sha256"]:
        raise ValueError("{} SHA-256 mismatch".format(label))
    return path.resolve()


def _inside(path: Path, parent: Path, label: str) -> None:
    try:
        path.relative_to(parent)
    except ValueError as exc:
        raise ValueError("{} must be inside {}".format(label, parent)) from exc


def decide_promotion(
    project_root: Path,
    record_path: Path,
    *,
    evidence_path: Path,
    decision_id: str,
) -> Dict[str, Any]:
    """Write one immutable decision; reject incomplete or proxy-only evidence.

    The evidence JSON must contain SHA-verified references to the frozen protocol,
    one complete official result, and a holdout audit.  Its flags are derived
    externally from recorded comparisons; no score formula is recreated here.
    """
    if not isinstance(decision_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", decision_id):
        raise ValueError("invalid decision_id")
    root = Path(project_root).resolve(strict=True)
    candidate = verify_candidate(root, record_path)
    evidence_file = Path(evidence_path)
    if evidence_file.is_symlink() or not evidence_file.is_file():
        raise ValueError("promotion evidence must be an ordinary JSON file")
    _inside(evidence_file.resolve(), root / "reports", "promotion evidence")
    evidence = json.loads(evidence_file.read_text(encoding="utf-8"))
    if evidence.get("schema_version") != "checkpoint_promotion_evidence_v1":
        raise ValueError("unsupported promotion evidence schema")
    if evidence.get("candidate_sha256") != candidate["checkpoint_sha256"]:
        raise ValueError("promotion evidence is for a different checkpoint")
    for identity_key in ("model", "stage", "run_id"):
        if evidence.get(identity_key) != candidate[identity_key]:
            raise ValueError("promotion evidence has mismatched {}".format(identity_key))
    if candidate["lineage"]["training_data_kind"] != "real_closed_loop":
        raise ValueError("synthetic/proxy checkpoint cannot be promoted")
    if evidence.get("evaluator_namespace") != "competition_v1":
        raise ValueError("promotion requires competition_v1 results")
    protocol_file = _file_ref(evidence.get("frozen_protocol"), "frozen protocol")
    _inside(protocol_file, root / "protocol" / "manifests" / "policies", "frozen protocol")
    if protocol_file.name != "continual_posttraining_protocol_v1.yaml":
        raise ValueError("wrong frozen continual protocol")
    if sha256_file(protocol_file) != _FROZEN_PROTOCOL_SHA256:
        raise ValueError("frozen continual protocol bytes changed")
    result_file = _file_ref(evidence.get("official_result"), "official result")
    _inside(result_file, root / "experiments", "official result")
    result_relative = result_file.relative_to(root / "experiments")
    if (len(result_relative.parts) != 7
            or result_relative.parts[0] != candidate["stage"]
            or result_relative.parts[4] != candidate["run_id"]
            or result_relative.parts[5] != "results"):
        raise ValueError("official result must be inside one experiment results directory")
    result = json.loads(result_file.read_text(encoding="utf-8"))
    if result.get("result_status") != "evaluated" or result.get("schema_version") != "4.0-competition-eval-sidecar":
        raise ValueError("official result is not a complete competition evaluation")
    score = result.get("total_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("official total_score is missing or nonfinite")
    if not isinstance(result.get("scores"), dict) or set(result["scores"]) != {"safety", "efficiency", "comfort", "compliance"}:
        raise ValueError("official four-dimension score is incomplete")
    if not isinstance(result.get("input"), dict) or not result["input"].get("eval_file"):
        raise ValueError("official result lacks eval sidecar provenance")
    holdout_file = _file_ref(evidence.get("holdout_audit"), "holdout audit")
    _inside(holdout_file, root / "reports", "holdout audit")
    holdout = json.loads(holdout_file.read_text(encoding="utf-8"))
    if holdout.get("schema_version") != "holdout_audit_v1" or holdout.get("contaminated") is not False:
        raise ValueError("frozen holdout audit is missing or contaminated")
    if evidence.get("protocol_frozen") is not True:
        raise ValueError("frozen protocol was not attested")
    flags = evidence.get("gates")
    if not isinstance(flags, dict) or any(flags.get(key) is not True for key in _REQUIRED_FLAGS):
        raise ValueError("one or more frozen promotion gates failed")
    if flags.get("catastrophic_regression") is not False:
        raise ValueError("catastrophic regression must be explicitly false")
    gate_reports = evidence.get("gate_reports")
    if not isinstance(gate_reports, dict) or set(gate_reports) != set(_REQUIRED_FLAGS):
        raise ValueError("each frozen promotion gate requires a report reference")
    verified_gate_reports = {}
    for gate_name in _REQUIRED_FLAGS:
        gate_file = _file_ref(gate_reports[gate_name], gate_name + " report")
        _inside(gate_file, root / "reports", gate_name + " report")
        gate_report = json.loads(gate_file.read_text(encoding="utf-8"))
        if (gate_report.get("schema_version") != "promotion_gate_report_v1"
                or gate_report.get("gate") != gate_name
                or gate_report.get("passed") is not True
                or gate_report.get("candidate_sha256") != candidate["checkpoint_sha256"]
                or gate_report.get("evaluator_namespace") != "competition_v1"
                or gate_report.get("official_result_sha256") != sha256_file(result_file)):
            raise ValueError("invalid evidence for promotion gate: " + gate_name)
        verified_gate_reports[gate_name] = sha256_file(gate_file)
    if evidence.get("frozen_holdout_used_for_selection") is not False:
        raise ValueError("frozen holdout cannot select the checkpoint")
    # These hashes bind a human-reviewed gate document to the concrete outputs.
    decision_dir = Path(record_path).resolve().parent / "promotion"
    if decision_dir.is_symlink():
        raise ValueError("promotion directory cannot be a symlink")
    decision_dir.mkdir(exist_ok=True)
    decision_path = decision_dir / (decision_id + ".json")
    decision: Dict[str, Any] = {
        "schema_version": "checkpoint_promotion_decision_v1",
        "decision": "promoted",
        "decision_id": decision_id,
        "candidate_record": str(Path(record_path).resolve()),
        "candidate_sha256": candidate["checkpoint_sha256"],
        "evidence_path": str(evidence_file.resolve()),
        "evidence_sha256": sha256_file(evidence_file),
        "frozen_protocol_sha256": sha256_file(protocol_file),
        "official_result_sha256": sha256_file(result_file),
        "holdout_audit_sha256": sha256_file(holdout_file),
        "gate_report_sha256": verified_gate_reports,
        "official_total_score": score,
        "evaluator_namespace": "competition_v1",
    }
    with decision_path.open("x", encoding="utf-8") as stream:
        json.dump(decision, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {**decision, "decision_path": str(decision_path)}


def require_promoted_candidate(project_root: Path, record_path: Path, decision_path: Path) -> Dict[str, Any]:
    """Verify the separate decision before using a candidate as an anchor.

    A candidate record alone is never sufficient.  All referenced evidence
    must still match the hashes recorded when the promotion was made.
    """
    candidate = verify_candidate(project_root, record_path)
    decision_file = Path(decision_path)
    expected_dir = Path(record_path).resolve().parent / "promotion"
    if decision_file.is_symlink() or not decision_file.is_file():
        raise ValueError("promotion decision must be an ordinary file")
    _inside(decision_file.resolve(), expected_dir, "promotion decision")
    decision = json.loads(decision_file.read_text(encoding="utf-8"))
    if (decision.get("schema_version") != "checkpoint_promotion_decision_v1"
            or decision.get("decision") != "promoted"
            or decision.get("candidate_record") != str(Path(record_path).resolve())
            or decision.get("candidate_sha256") != candidate["checkpoint_sha256"]
            or decision.get("evaluator_namespace") != "competition_v1"):
        raise ValueError("promotion decision does not match candidate")
    evidence_file = Path(decision["evidence_path"])
    if sha256_file(evidence_file) != decision.get("evidence_sha256"):
        raise ValueError("promotion evidence changed after decision")
    evidence = json.loads(evidence_file.read_text(encoding="utf-8"))
    for label, reference_key, decision_key in (
        ("frozen protocol", "frozen_protocol", "frozen_protocol_sha256"),
        ("official result", "official_result", "official_result_sha256"),
        ("holdout audit", "holdout_audit", "holdout_audit_sha256"),
    ):
        referenced = _file_ref(evidence.get(reference_key), label)
        if sha256_file(referenced) != decision.get(decision_key):
            raise ValueError(label + " changed after promotion")
    for gate_name in _REQUIRED_FLAGS:
        report = _file_ref(evidence["gate_reports"][gate_name], gate_name + " report")
        if sha256_file(report) != decision["gate_report_sha256"].get(gate_name):
            raise ValueError(gate_name + " report changed after promotion")
    return decision
