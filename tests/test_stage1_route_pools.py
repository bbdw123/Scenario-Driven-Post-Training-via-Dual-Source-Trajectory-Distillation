"""Fixed route pools come from physical, source-verified manifests."""
from pathlib import Path

import pytest

from src.onsite_common.routes.route_pools import load

ROOT = Path(__file__).resolve().parents[1]


def test_uniad_and_vad_pools_are_separate_and_keep_shared_b2d220_holdout():
    uniad, uniad_path = load(ROOT, "uniad_27_train")
    vad, vad_path = load(ROOT, "vad_failure_prior")
    assert uniad_path.name == "uniad_stage1_route_set_v1.json"
    assert vad_path.name == "vad_stage1_route_set_v1.json"
    assert (uniad["model"], vad["model"]) == ("uniad", "vad")
    assert [len(uniad["roles"][role]) for role in ("train_seed", "iterative_validation", "frozen_holdout")] == [81, 27, 27]
    assert [len(vad["roles"][role]) for role in ("train_seed", "iterative_validation", "frozen_holdout")] == [15, 5, 5]
    assert uniad["capture_allowed"] is True and uniad["training_allowed"] is False
    assert vad["capture_allowed"] is False and vad["training_allowed"] is False
    for pool in (uniad, vad):
        roles = pool["roles"]
        assert not ({row["route_id"] for row in roles["train_seed"]} &
                    {row["route_id"] for row in roles["frozen_holdout"]})


def test_unknown_route_pool_fails_explicitly():
    with pytest.raises(ValueError, match="unknown Stage-1 route pool"):
        load(ROOT, "guess")
