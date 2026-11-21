"""Round pools accept only hash-bound, usable completed B-route episodes."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.onsite_common.posttraining.v1.artifacts import sha256_file
from src.onsite_common.posttraining.v1.contracts import EpisodeSamples
from src.onsite_common.posttraining.v1.pool import (
    append_episode, pool_path, read_pool, round_episodes)


def _fixture(root: Path, *, checkpoint_sha="m0", route="6601"):
    name = "episode-" + route
    batch = "b-two-route"
    scene = "b_uniad_" + route
    episode = root / "data/raw/posttraining_v1/batches/stage1/b" / batch / scene / "episodes" / name
    experiment = root / "experiments/stage1/b" / batch / scene / name
    episode.mkdir(parents=True)
    (experiment / "results").mkdir(parents=True)
    (episode / "manifest.json").write_text('{"status":"complete"}')
    (episode / "episode.json").write_text(json.dumps({"code": {"collector_git_commit": "abc123"}}))
    result = {"entry_status": "Finished", "eligible": True,
              "_checkpoint": {"records": [{"status": "Completed"}]}}
    (experiment / "results/result.json").write_text(json.dumps(result))
    score = experiment / "report/closed_loop_scores/competition_v1.json"
    score.parent.mkdir(parents=True)
    score.write_text(json.dumps({"evaluator_namespace": "competition_v1",
                                 "route_outcome": "Completed", "score_status": "evaluated"}))
    identity = {"stage": "stage1", "source": "b", "model": "uniad", "batch_id": batch,
                "scene": scene, "experiment_id": name}
    sample = EpisodeSamples(
        np.ones((2, 256), dtype=np.float32),
        np.ones((2, 6, 2), dtype=np.float32),
        np.ones((2, 6), dtype=bool),
        np.array([1, 2]), np.array([0.0, .05]), ["clip", "clip"],
        {"episode": str(episode), "episode_id": name, "run_identity": identity,
         "route_id": route, "teacher_version": "teacher_v4_multimodal",
         "feature_checkpoint": {"checkpoint_sha256": checkpoint_sha},
         "input_sha256": {"manifest.json": sha256_file(episode / "manifest.json")}},
        np.ones(2, dtype=np.float32),
    )
    checkpoint = root / ("checkpoint-" + checkpoint_sha + ".pth")
    checkpoint.write_bytes(checkpoint_sha.encode())
    source_sha = sha256_file(checkpoint)
    sample.provenance["feature_checkpoint"]["checkpoint_sha256"] = source_sha
    adapter = SimpleNamespace(checkpoint=checkpoint, checkpoint_sha256=source_sha,
                              read_episode=lambda path, config: sample)
    return episode, experiment, adapter


def test_pool_admits_one_episode_and_freezes_cumulative_round_order(tmp_path):
    (tmp_path / "data/raw/posttraining_v1").mkdir(parents=True)
    config = SimpleNamespace(data={"source": "b"})
    first, _, adapter = _fixture(tmp_path)
    added = append_episode(tmp_path, adapter, config, 1, first)
    assert pool_path(tmp_path, 1).parent.name == "round-01"
    assert added["episode_count"] == 1
    with pytest.raises(ValueError, match="already"):
        append_episode(tmp_path, adapter, config, 1, first)
    second, _, new_adapter = _fixture(tmp_path, checkpoint_sha="m1", route="6605")
    append_episode(tmp_path, new_adapter, config, 2, second)
    all_episodes, current, snapshots = round_episodes(tmp_path, 2, new_adapter.checkpoint_sha256)
    assert [p.name for p in all_episodes] == [first.name, second.name]
    assert all(p.is_file() for p in (episode / "manifest.json" for episode in all_episodes))
    assert current == [all_episodes[1]]
    assert len(snapshots) == 2
    assert read_pool(tmp_path, 1)["source_checkpoint_sha256"] == adapter.checkpoint_sha256
    with pytest.raises(ValueError, match="anchor"):
        round_episodes(tmp_path, 2, adapter.checkpoint_sha256)


def test_pool_rejects_incomplete_route_and_raw_manifest_tampering(tmp_path):
    (tmp_path / "data/raw/posttraining_v1").mkdir(parents=True)
    episode, experiment, adapter = _fixture(tmp_path)
    config = SimpleNamespace(data={"source": "b"})
    result_path = experiment / "results/result.json"
    result = json.loads(result_path.read_text())
    result["_checkpoint"]["records"][0]["status"] = "Failed"
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="completed"):
        append_episode(tmp_path, adapter, config, 1, episode)
    result["_checkpoint"]["records"][0]["status"] = "Completed"
    result_path.write_text(json.dumps(result))
    append_episode(tmp_path, adapter, config, 1, episode)
    (episode / "manifest.json").write_text('{"status":"tampered"}')
    with pytest.raises(ValueError, match="manifest changed"):
        read_pool(tmp_path, 1)
