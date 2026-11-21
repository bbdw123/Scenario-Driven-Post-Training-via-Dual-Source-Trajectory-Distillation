"""Checkpoint identity, lineage, and formal promotion evidence contracts."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from onsite_common.posttraining.engine.checkpoints import (
    CheckpointLineage, CheckpointRegistry, register_candidate, sha256_file, verify_candidate,
)
from onsite_common.posttraining.engine.promotion import decide_promotion, require_promoted_candidate


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _ref(path):
    return {"path": str(path), "sha256": sha256_file(path)}


def _lineage(root, kind="real_closed_loop"):
    source = _write(root / "weights" / "models" / "official.pth", b"original")
    data = _write(root / "protocol" / "manifests" / "real.json", b'{"episodes":["e1"]}')
    config = _write(root / "protocol" / "configs" / "stage1.yaml", b"stage: stage1\n")
    seed = _write(root / "experiments" / "stage1" / "b2d" / "batch_test" / "RouteScenario_6502" / "r1" / "runtime" / "seed_manifest.json", b'{"seed":1}')
    return CheckpointLineage(
        source_checkpoint=str(source), source_checkpoint_sha256=sha256_file(source),
        data_manifest=str(data), data_manifest_sha256=sha256_file(data),
        config=str(config), config_sha256=sha256_file(config),
        seed_manifest=str(seed), seed_manifest_sha256=sha256_file(seed),
        code_commit="a" * 40, loss_source="teacher_correction_and_gt",
        trainable_scope="planning_head", training_data_kind=kind,
    )


def _candidate(root, kind="real_closed_loop"):
    source = _write(root / "scratch" / "trained.pth", b"trained-weight")
    record = register_candidate(
        root, source, model="uniad", stage="stage1", run_id="r1",
        lineage=_lineage(root, kind),
    )
    return Path(record["record_path"])


def _evidence(root, record_path, namespace="competition_v1"):
    record = verify_candidate(root, record_path)
    frozen_protocol = Path(__file__).resolve().parents[1] / "protocol" / "manifests" / "policies" / "continual_posttraining_protocol_v1.yaml"
    protocol = _write(root / "protocol" / "manifests" / "policies" / "continual_posttraining_protocol_v1.yaml",
                      frozen_protocol.read_bytes())
    official_result = {
        "schema_version": "4.0-competition-eval-sidecar",
        "result_status": "evaluated", "total_score": 83.0,
        "scores": {"safety": 80, "efficiency": 85, "comfort": 86, "compliance": 82},
        "input": {"eval_file": "eval_route.json"},
    }
    result = _write(root / "experiments" / "stage1" / "b2d" / "batch_test" / "RouteScenario_6502" / "r1" / "results" / "competition_v1.json",
                    json.dumps(official_result).encode())
    holdout = _write(root / "reports" / "stage1" / "holdout.json",
                     b'{"schema_version":"holdout_audit_v1","contaminated":false}')
    evidence = {
        "schema_version": "checkpoint_promotion_evidence_v1",
        "candidate_sha256": record["checkpoint_sha256"],
        "model": record["model"], "stage": record["stage"], "run_id": record["run_id"],
        "evaluator_namespace": namespace,
        "frozen_protocol": _ref(protocol), "official_result": _ref(result),
        "holdout_audit": _ref(holdout), "protocol_frozen": True,
        "frozen_holdout_used_for_selection": False,
        "gates": {
            "target_validation_improved": True, "fixed_sentinel_ok": True,
            "rotating_regression_ok": True, "normal_retention_ok": True,
            "frozen_holdout_ok": True, "catastrophic_regression": False,
        },
    }
    gate_reports = {}
    for gate in ("target_validation_improved", "fixed_sentinel_ok",
                 "rotating_regression_ok", "normal_retention_ok", "frozen_holdout_ok"):
        report = {
            "schema_version": "promotion_gate_report_v1", "gate": gate,
            "passed": True, "candidate_sha256": record["checkpoint_sha256"],
            "evaluator_namespace": "competition_v1",
            "official_result_sha256": sha256_file(result),
        }
        report_path = _write(root / "reports" / "stage1" / (gate + ".json"),
                             json.dumps(report).encode())
        gate_reports[gate] = _ref(report_path)
    evidence["gate_reports"] = gate_reports
    path = _write(root / "reports" / "stage1" / "promotion_evidence.json",
                  json.dumps(evidence).encode())
    return path, evidence, result, holdout


def test_candidate_copy_is_immutable_and_sha_verified(tmp_path):
    record_path = _candidate(tmp_path)
    record = verify_candidate(tmp_path, record_path)
    assert record["state"] == "candidate"
    assert record["lineage"]["training_data_kind"] == "real_closed_loop"
    assert record["checkpoint_sha256"] == sha256_file(Path(record["checkpoint_path"]))
    with pytest.raises(FileExistsError):
        _candidate(tmp_path)
    Path(record["checkpoint_path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_candidate(tmp_path, record_path)


def test_lineage_detects_changed_seed_and_rejects_unsafe_run_id(tmp_path):
    lineage = _lineage(tmp_path)
    source = _write(tmp_path / "scratch" / "trained.pth", b"weight")
    with pytest.raises(ValueError, match="invalid run_id"):
        register_candidate(tmp_path, source, model="uniad", stage="stage1",
                           run_id="../escape", lineage=lineage)
    Path(lineage.seed_manifest).write_bytes(b"changed")
    with pytest.raises(ValueError, match="seed_manifest SHA-256 mismatch"):
        register_candidate(tmp_path, source, model="uniad", stage="stage1",
                           run_id="safe", lineage=lineage)


@pytest.mark.parametrize("kind", ["synthetic", "proxy"])
def test_synthetic_and_proxy_are_never_promotable(tmp_path, kind):
    record_path = _candidate(tmp_path, kind)
    assert verify_candidate(tmp_path, record_path)["state"] == "experimental"
    evidence_path, _, _, _ = _evidence(tmp_path, record_path)
    with pytest.raises(ValueError, match="synthetic/proxy"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="d1")


def test_promotion_requires_competition_namespace_and_verified_inputs(tmp_path):
    record_path = _candidate(tmp_path)
    evidence_path, evidence, result, holdout = _evidence(
        tmp_path, record_path, namespace="b2d_proxy")
    with pytest.raises(ValueError, match="competition_v1"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="d1")
    evidence["evaluator_namespace"] = "competition_v1"
    evidence_path.write_text(json.dumps(evidence))
    result.write_text('{"result_status":"diagnostic","total_score":83}')
    evidence["official_result"] = _ref(result)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="complete competition evaluation"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="d1")
    holdout.write_text('{"schema_version":"holdout_audit_v1","contaminated":true}')
    evidence["holdout_audit"] = _ref(holdout)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="complete competition evaluation"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="d1")


def test_formal_promotion_is_separate_immutable_decision(tmp_path):
    record_path = _candidate(tmp_path)
    evidence_path, evidence, result, holdout = _evidence(tmp_path, record_path)
    decision = decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                                decision_id="review_001")
    assert decision["decision"] == "promoted"
    assert decision["evaluator_namespace"] == "competition_v1"
    assert Path(decision["candidate_record"]).exists()
    assert require_promoted_candidate(tmp_path, record_path, Path(decision["decision_path"]))["decision"] == "promoted"
    assert verify_candidate(tmp_path, record_path)["state"] == "candidate"
    with pytest.raises(FileExistsError):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="review_001")
    evidence["gates"]["normal_retention_ok"] = False
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="gates failed"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="review_002")
    evidence["gates"]["normal_retention_ok"] = True
    evidence["frozen_holdout_used_for_selection"] = True
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="cannot select"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="review_003")


def test_gate_reports_and_holdout_audit_cannot_be_omitted(tmp_path):
    record_path = _candidate(tmp_path)
    evidence_path, evidence, _, holdout = _evidence(tmp_path, record_path)
    evidence.pop("gate_reports")
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="report reference"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="no_reports")
    _, evidence, _, holdout = _evidence(tmp_path, record_path)
    holdout.write_text('{"schema_version":"holdout_audit_v1","contaminated":true}')
    evidence["holdout_audit"] = _ref(holdout)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="contaminated"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="dirty_holdout")
    evidence["holdout_audit"]["sha256"] = "0" * 64
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="stale_hash")


def test_anchor_requires_untampered_separate_decision(tmp_path):
    record_path = _candidate(tmp_path)
    evidence_path, _, result, _ = _evidence(tmp_path, record_path)
    decision = decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                                decision_id="review_001")
    result.write_text(result.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        require_promoted_candidate(tmp_path, record_path, Path(decision["decision_path"]))


def test_frozen_protocol_change_and_external_checkpoint_directory_rejected(tmp_path):
    record_path = _candidate(tmp_path)
    evidence_path, evidence, _, _ = _evidence(tmp_path, record_path)
    protocol = Path(evidence["frozen_protocol"]["path"])
    protocol.write_text(protocol.read_text() + "# changed\n")
    evidence["frozen_protocol"] = _ref(protocol)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="protocol bytes changed"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="drifted_protocol")
    external = tmp_path.parent / (tmp_path.name + "-external")
    external.mkdir()
    new_root = tmp_path / "new_project"
    new_root.mkdir()
    (new_root / "weights").mkdir()
    (new_root / "weights" / "checkpoints").symlink_to(external, target_is_directory=True)
    source = _write(new_root / "scratch" / "trained.pth", b"trained")
    lineage = _lineage(new_root)
    with pytest.raises(ValueError, match="cannot traverse a symlink"):
        register_candidate(new_root, source, model="uniad", stage="stage1",
                           run_id="r1", lineage=lineage)


def test_promotion_result_must_belong_to_candidate_run(tmp_path):
    record_path = _candidate(tmp_path)
    evidence_path, evidence, result, _ = _evidence(tmp_path, record_path)
    other_run_result = _write(
        tmp_path / "experiments" / "stage1" / "b2d" / "batch_test"
        / "RouteScenario_6502" / "other_run" / "results" / "competition_v1.json",
        result.read_bytes(),
    )
    evidence["official_result"] = _ref(other_run_result)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="inside one experiment results directory"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="wrong_run")


def test_registry_facade_exposes_one_model_neutral_lifecycle(tmp_path):
    registry = CheckpointRegistry(tmp_path)
    source = _write(tmp_path / "scratch" / "trained.pth", b"trained")
    registered = registry.register(source, model="vad", stage="stage1", run_id="r1",
                                   lineage=_lineage(tmp_path, "synthetic"))
    assert registry.verify(Path(registered["record_path"]))["model"] == "vad"
    assert registry.verify(Path(registered["record_path"]))["state"] == "experimental"


def test_promotion_rejects_official_result_outside_experiment(tmp_path):
    record_path = _candidate(tmp_path)
    evidence_path, evidence, result, _ = _evidence(tmp_path, record_path)
    misplaced = _write(tmp_path / "results" / "legacy.json", result.read_bytes())
    evidence["official_result"] = _ref(misplaced)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="experiments"):
        decide_promotion(tmp_path, record_path, evidence_path=evidence_path,
                         decision_id="misplaced")
