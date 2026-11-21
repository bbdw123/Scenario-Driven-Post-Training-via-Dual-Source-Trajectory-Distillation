"""Derived data uses the raw episode's recorded batch identity."""
from dataclasses import asdict
from pathlib import Path

import pytest

from src.onsite_common.data_contract.derived.derived_paths import derived_episode_path
from src.onsite_common.experiments.identity import RunIdentity, RunPaths


def test_batched_raw_derives_under_same_stage_source_batch_without_writing(tmp_path):
    identity = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                                  "20260915T130000Z", "uniad", "collect", 0,
                                  batch_id="pilot_batch")
    episode = RunPaths.for_identity(tmp_path, identity).raw_episode_dir
    derived = derived_episode_path(tmp_path / "data/derived", episode,
                                   {"identity": {"episode_id": identity.experiment_id},
                                    "run_identity": asdict(identity)})
    assert derived == RunPaths.for_identity(tmp_path, identity).derived_dir
    assert not derived.exists()
    wrong = episode.parent.parent.parent / "other_batch" / "episodes" / identity.experiment_id
    with pytest.raises(ValueError, match="batched raw path"):
        derived_episode_path(tmp_path / "data/derived", wrong,
                             {"identity": {"episode_id": identity.experiment_id},
                              "run_identity": asdict(identity)})
    with pytest.raises(ValueError, match="immutable raw root"):
        derived_episode_path(tmp_path / "data/raw/posttraining_v1/debug", episode,
                             {"identity": {"episode_id": identity.experiment_id},
                              "run_identity": asdict(identity)})


def test_old_flat_episode_stays_at_its_explicit_old_derived_path(tmp_path):
    episode = tmp_path / "data/raw/posttraining_v1/episodes/old_exp"
    result = derived_episode_path(tmp_path / "data/derived", episode,
                                  {"identity": {"episode_id": "old_exp"}})
    assert result == tmp_path / "data/derived/old_exp"


def test_old_batched_raw_keeps_derived_identity_without_moving_source(tmp_path):
    identity = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                                  "20260915T130000Z", "uniad", "collect", 0,
                                  batch_id="old_batch")
    episode = (tmp_path / "data/raw/posttraining_v1/batches/stage1/b2d/"
               "old_batch/episodes" / identity.experiment_id)
    derived = derived_episode_path(tmp_path / "data/derived", episode,
                                   {"identity": {"episode_id": identity.experiment_id},
                                    "run_identity": asdict(identity)})
    assert derived == RunPaths.for_identity(tmp_path, identity).derived_dir
    assert not derived.exists()
