"""The only training CLI binds explicit datasets and dry-run never writes."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_dry_run_uses_round_pool_without_writes(tmp_path):
    checkpoint = tmp_path / "official.pth"
    checkpoint.write_bytes(b"dry-run asset, never loaded")
    dataset_id = "test-dry-run-" + tmp_path.name
    output = ROOT / "data/posttraining/b/round-01/datasets" / dataset_id
    process = subprocess.run([
        str(ROOT / "scripts/onsite.sh"), "posttraining",
        "--mode", "prepare", "--round-index", "1", "--dataset-id", dataset_id,
        "--checkpoint", str(checkpoint), "--dry-run",
    ], cwd=ROOT, text=True, capture_output=True, check=True)
    payload = json.loads(process.stdout)
    assert payload["status"] == "DRY_RUN"
    assert payload["episode"] is None
    assert payload["round_pool"] == str(ROOT / "data/posttraining/b/round-01/pool.json")
    assert payload["training_round_index"] == 1
    assert payload["output"] == str(output)
    assert payload["checkpoint"] == str(checkpoint)
    assert len(payload["config_sources"]) == 5
    assert not output.exists()


def test_stage_workflow_has_no_duplicate_training_or_quality_routes():
    stage1 = ROOT / "src/onsite_uniad/workflows/stage1"
    assert not (stage1 / "training").exists()
    assert not (stage1 / "quality").exists()
    assert (stage1 / "collection" / "derive.sh").is_file()
    assert (ROOT / "src/onsite_uniad/workflows/prepare/05_loader_parity.sh").is_file()


def test_removed_training_arguments_are_rejected(tmp_path):
    process = subprocess.run([
        str(ROOT / "scripts/onsite.sh"), "posttraining", "--dataset-id", "dry-run",
        "--run-id", "dry-run", "--batch-root", str(tmp_path),
        "--analysis-manifest", str(tmp_path / "old.parquet"), "--dry-run",
    ], cwd=ROOT, text=True, capture_output=True)
    assert process.returncode == 2
    assert "unrecognized arguments" in process.stderr


def test_path_traversal_dataset_id_is_rejected_without_writes():
    process = subprocess.run([
        str(ROOT / "scripts/onsite.sh"), "posttraining", "--mode", "train",
        "--dataset-id", "../escape", "--run-id", "dry-run", "--dry-run",
    ], cwd=ROOT, text=True, capture_output=True)
    assert process.returncode != 0
    assert "invalid artifact path component" in process.stderr


def test_public_entry_resolves_pinned_native_stack_without_external_pythonpath(tmp_path):
    import os
    import sys
    probe = tmp_path / "native-probe"
    probe.write_text(
        "#!/usr/bin/env bash\nexec " + sys.executable
        + " -c 'import mmcv; from mmcv.datasets.B2D_e2e_dataset import B2D_E2E_Dataset; print(mmcv.__file__)'\n")
    probe.chmod(0o755)
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["ONSITE_PYTHON"] = str(probe)
    process = subprocess.run(
        ["bash", str(ROOT / "scripts/onsite.sh"), "posttraining", "--help"],
        cwd=ROOT, env=environment, text=True, capture_output=True, check=True)
    assert str(ROOT / "third_party/upstream/Bench2DriveZoo/mmcv/__init__.py") in process.stdout
