"""Immutable model-neutral checkpoint candidates and verifiable training lineage.

Registration copies the training output into one new run-owned directory.  It
never changes a source weight, existing candidate or promotion state.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REAL_KIND = "real_closed_loop"
_ALLOWED_KINDS = frozenset((_REAL_KIND, "synthetic", "proxy"))


def sha256_file(path: Path) -> str:
    """Hash a regular file without loading a potentially large checkpoint."""
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("expected an ordinary file: {}".format(source))
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_file(path: str, expected_sha256: str, label: str) -> str:
    if not isinstance(path, str) or not path or not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise ValueError("{} requires a path and SHA-256".format(label))
    actual = sha256_file(Path(path))
    if actual != expected_sha256:
        raise ValueError("{} SHA-256 mismatch: {}".format(label, path))
    return str(Path(path).resolve())


@dataclass(frozen=True)
class CheckpointLineage:
    """All inputs that must identify a training output before it can be reviewed."""

    source_checkpoint: str
    source_checkpoint_sha256: str
    data_manifest: str
    data_manifest_sha256: str
    config: str
    config_sha256: str
    seed_manifest: str
    seed_manifest_sha256: str
    code_commit: str
    loss_source: str
    trainable_scope: str
    training_data_kind: str
    dataset_batch_id: str = ""
    derived_dataset_id: str = ""
    student_model: str = ""
    strategy_version: str = ""
    training_history_window: int = 0

    def validate(self) -> Dict[str, str]:
        if self.training_data_kind not in _ALLOWED_KINDS:
            raise ValueError("unknown training_data_kind: {}".format(self.training_data_kind))
        if not re.fullmatch(r"[0-9a-f]{40}", self.code_commit):
            raise ValueError("code_commit must be a full Git SHA-1")
        if not self.loss_source.strip() or not self.trainable_scope.strip():
            raise ValueError("loss_source and trainable_scope are required")
        for label in ("dataset_batch_id", "derived_dataset_id", "student_model",
                      "strategy_version"):
            value = getattr(self, label)
            if value and not _TOKEN.fullmatch(value):
                raise ValueError("invalid {}: {}".format(label, value))
        if int(self.training_history_window) < 0:
            raise ValueError("training_history_window cannot be negative")
        values = asdict(self)
        for label, sha_label in (
            ("source_checkpoint", "source_checkpoint_sha256"),
            ("data_manifest", "data_manifest_sha256"),
            ("config", "config_sha256"),
            ("seed_manifest", "seed_manifest_sha256"),
        ):
            values[label] = _validated_file(values[label], values[sha_label], label)
        return values


def _token(value: str, label: str) -> str:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value) or value in (".", ".."):
        raise ValueError("invalid {}: {}".format(label, value))
    return value


def register_candidate(
    project_root: Path,
    source_file: Path,
    *,
    model: str,
    stage: str,
    run_id: str,
    lineage: CheckpointLineage,
) -> Dict[str, Any]:
    """Register one candidate under ``weights/checkpoints/model/stage/run_id``.

    An existing run ID always fails, even when its bytes happen to match.
    ``synthetic`` and ``proxy`` weights are retained as experimental evidence.
    """
    model, stage, run_id = (
        _token(model, "model"), _token(stage, "stage"), _token(run_id, "run_id")
    )
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("project_root is not a directory")
    source = Path(source_file)
    for label, path in (
        ("training output", source),
        ("source checkpoint", Path(lineage.source_checkpoint)),
        ("data manifest", Path(lineage.data_manifest)),
        ("config", Path(lineage.config)),
        ("seed manifest", Path(lineage.seed_manifest)),
    ):
        try:
            path.resolve(strict=True).relative_to(root)
        except ValueError as exc:
            raise ValueError("{} must stay inside the project".format(label)) from exc
    source_sha256 = sha256_file(source)
    validated_lineage = lineage.validate()
    parent = root / "weights" / "checkpoints" / model / stage
    for ancestor in (root / "weights" / "checkpoints", root / "weights" / "checkpoints" / model, parent):
        if ancestor.is_symlink():
            raise ValueError("checkpoint registry cannot traverse a symlink: {}".format(ancestor))
    parent.mkdir(parents=True, exist_ok=True)
    if parent.resolve() != parent:
        raise ValueError("checkpoint registry parent escaped the project")
    candidate_dir = parent / run_id
    candidate_dir.mkdir()  # atomic reservation; never overwrite or resume implicitly
    checkpoint_path = candidate_dir / (source_sha256 + ".pth")
    with source.open("rb") as reader, checkpoint_path.open("xb") as writer:
        shutil.copyfileobj(reader, writer, length=1024 * 1024)
        writer.flush()
        os.fsync(writer.fileno())
    if sha256_file(checkpoint_path) != source_sha256:
        raise RuntimeError("checkpoint changed while registering: {}".format(source))
    record: Dict[str, Any] = {
        "schema_version": "checkpoint_candidate_v1",
        "state": "candidate" if lineage.training_data_kind == _REAL_KIND else "experimental",
        "model": model,
        "stage": stage,
        "run_id": run_id,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": source_sha256,
        "training_output_source": str(source.resolve()),
        "lineage": validated_lineage,
    }
    record_path = candidate_dir / "candidate.json"
    with record_path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {**record, "record_path": str(record_path)}


def verify_candidate(project_root: Path, record_path: Path) -> Dict[str, Any]:
    """Recheck a record's location, checkpoint bytes and referenced lineage."""
    root = Path(project_root).resolve(strict=True)
    record_file = Path(record_path)
    if record_file.is_symlink() or not record_file.is_file():
        raise ValueError("candidate record must be an ordinary file")
    record = json.loads(record_file.read_text(encoding="utf-8"))
    if record.get("schema_version") != "checkpoint_candidate_v1":
        raise ValueError("unsupported checkpoint candidate schema")
    model = _token(record.get("model"), "model")
    stage = _token(record.get("stage"), "stage")
    run_id = _token(record.get("run_id"), "run_id")
    expected_dir = root / "weights" / "checkpoints" / model / stage / run_id
    if record_file.resolve() != expected_dir / "candidate.json":
        raise ValueError("candidate record escaped or mismatched its run identity")
    if not isinstance(record.get("checkpoint_sha256"), str) or not _SHA256.fullmatch(record["checkpoint_sha256"]):
        raise ValueError("invalid registered checkpoint SHA-256")
    checkpoint_path = expected_dir / (record["checkpoint_sha256"] + ".pth")
    if record.get("checkpoint_path") != str(checkpoint_path):
        raise ValueError("checkpoint path does not match candidate identity")
    if sha256_file(checkpoint_path) != record.get("checkpoint_sha256"):
        raise ValueError("registered checkpoint SHA-256 mismatch")
    lineage = CheckpointLineage(**record["lineage"])
    for label, path in (
        ("source checkpoint", lineage.source_checkpoint),
        ("data manifest", lineage.data_manifest),
        ("config", lineage.config),
        ("seed manifest", lineage.seed_manifest),
    ):
        try:
            Path(path).resolve(strict=True).relative_to(root)
        except ValueError as exc:
            raise ValueError("{} escaped the project".format(label)) from exc
    lineage.validate()
    expected_state = "candidate" if lineage.training_data_kind == _REAL_KIND else "experimental"
    if record.get("state") != expected_state:
        raise ValueError("candidate state contradicts training data kind")
    return record


class CheckpointRegistry:
    """Model-neutral facade for one project's checkpoint lifecycle.

    The model adapter saves a training output first, then calls ``register``
    exactly once with a unique run ID and a :class:`CheckpointLineage`.  This
    copies the bytes to ``weights/checkpoints/<model>/<stage>/<run_id>/<sha256>.pth``
    and writes ``candidate.json``; it never rewrites a previous run.  The
    lineage references the actual source checkpoint, data/config/seed files,
    full code commit, loss source, trainable scope, and whether data came from
    real closed-loop capture, synthetic interface tests, or a proxy.

    A real-data candidate is still not an anchor.  Call ``promote`` only with
    reviewed ``competition_v1`` evidence and the frozen protocol, then call
    ``require_promoted`` before selecting it as a later anchor or submission
    artifact.  Synthetic and proxy outputs can be archived but never promoted.
    UniAD and VAD adapters share this class; neither needs a separate registry.
    """

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve(strict=True)
        if not self.project_root.is_dir():
            raise ValueError("project_root is not a directory")

    def register(self, source_file: Path, *, model: str, stage: str, run_id: str,
                 lineage: CheckpointLineage) -> Dict[str, Any]:
        return register_candidate(self.project_root, source_file, model=model,
                                  stage=stage, run_id=run_id, lineage=lineage)

    def verify(self, record_path: Path) -> Dict[str, Any]:
        return verify_candidate(self.project_root, record_path)

    def promote(self, record_path: Path, *, evidence_path: Path,
                decision_id: str) -> Dict[str, Any]:
        from .promotion.gate import decide_promotion
        return decide_promotion(self.project_root, record_path,
                                evidence_path=evidence_path, decision_id=decision_id)

    def require_promoted(self, record_path: Path,
                         decision_path: Path) -> Dict[str, Any]:
        from .promotion.gate import require_promoted_candidate
        return require_promoted_candidate(self.project_root, record_path, decision_path)
