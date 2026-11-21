"""A series route pins the pool and batch in each run before CARLA."""
import json
from pathlib import Path

import pytest

from src.onsite_common.runtime.closed_loop import main
from src.onsite_common.routes.route_pools import load
from src.onsite_common.posttraining.engine.checkpoints import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def test_single_route_dry_run_records_exact_named_pool_split_and_batch(capsys):
    pool, path = load(ROOT, "uniad_27_train")
    row = pool["roles"]["train_seed"][0]
    digest = sha256_file(path)
    assert main(["--root", str(ROOT), "--stage", "stage1", "--source", "b2d",
                 "--route-id", row["route_id"], "--drive-mode", "shadow",
                 "--batch-id", "test_named_pool", "--route-pool", "uniad_27_train",
                 "--route-pool-sha256", digest, "--timestamp", "20260915T133000Z",
                 "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["route_pool"]["manifest_sha256"] == digest
    assert plan["route_pool"]["split_role"] == "train_seed"
    assert plan["route_pool"]["capture_allowed"] is True
    assert "test_named_pool" in plan["paths"]["raw_episode_dir"]
    assert not (ROOT / "experiments/stage1/b2d/test_named_pool").exists()


def test_pinned_pool_sha_mismatch_and_vad_capture_fail_before_carla():
    pool, _ = load(ROOT, "uniad_27_train")
    row = pool["roles"]["train_seed"][0]
    base = ["--root", str(ROOT), "--stage", "stage1", "--source", "b2d",
            "--route-id", row["route_id"], "--drive-mode", "shadow", "--dry-run"]
    with pytest.raises(ValueError, match="SHA-256 differs"):
        main([*base, "--route-pool", "uniad_27_train", "--route-pool-sha256", "0" * 64])
    vad, _ = load(ROOT, "vad_failure_prior")
    vad_row = vad["roles"]["train_seed"][0]
    with pytest.raises(ValueError, match="does not authorize"):
        main(["--root", str(ROOT), "--stage", "stage1", "--source", "b2d",
              "--route-id", vad_row["route_id"], "--drive-mode", "shadow",
              "--route-pool", "vad_failure_prior", "--dry-run"])
