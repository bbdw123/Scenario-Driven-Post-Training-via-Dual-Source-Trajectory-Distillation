"""Raw episode lookup must never infer provenance from route numbers."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from src.onsite_common.data_contract.index import build_episode_index
from src.onsite_common.experiments.identity import RunIdentity


def _episode(raw: Path, name: str, *, new: bool) -> Path:
    folder = raw / "episodes" / name
    folder.mkdir(parents=True)
    metadata = {"identity": {"episode_id": name, "route_id": "6502",
                             "scenario_family": "Junction"}}
    if new:
        metadata["run_identity"] = RunIdentity(
            stage="stage1", source="b2d", scene="RouteScenario_6502",
            timestamp="20260914T120000Z", model="uniad",
            purpose="collect", repeat=0, experiment_id="new_6502").__dict__
    (folder / "episode.json").write_text(json.dumps(metadata))
    (folder / "manifest.json").write_text(json.dumps(
        {"episode_id": name, "status": "complete",
         "files": [{"file": "episode.json", "size": 8, "sha256": "x"}]}))
    return folder


def test_index_separates_explicit_new_identity_from_legacy_without_raw_edits(tmp_path: Path) -> None:
    raw = tmp_path / "data/raw/posttraining_v1"
    legacy = _episode(raw, "legacy_6502", new=False)
    modern = _episode(raw, "new_6502", new=True)
    before = {path: path.read_bytes() for folder in (legacy, modern)
              for path in folder.iterdir()}
    output = tmp_path / "data/indexes/posttraining_v1.parquet"
    build_episode_index(raw, output)
    rows = {row["episode_id"]: row for row in pq.read_table(output).to_pylist()}
    assert rows["legacy_6502"]["source"] == "legacy_unknown"
    assert rows["legacy_6502"]["stage"] == "legacy_unknown"
    assert rows["new_6502"]["source"] == "b2d"
    assert rows["new_6502"]["scene"] == "RouteScenario_6502"
    assert rows["new_6502"]["timestamp"] == "20260914T120000Z"
    assert rows["new_6502"]["validity"] == "complete"
    assert {path: path.read_bytes() for path in before} == before


def test_empty_index_has_schema_but_no_fake_episode(tmp_path: Path) -> None:
    output = tmp_path / "data/indexes/empty.parquet"
    build_episode_index(tmp_path / "raw", output)
    table = pq.read_table(output)
    assert table.num_rows == 0
    assert "source" in table.schema.names


def test_index_reads_batched_episode_and_rejects_a_wrong_batch_identity(tmp_path: Path) -> None:
    raw = tmp_path / "data/raw/posttraining_v1"
    batch = raw / "batches/stage1/b2d/pilot_a/episodes/e1"
    batch.mkdir(parents=True)
    identity = RunIdentity(stage="stage1", source="b2d", scene="RouteScenario_6502",
                           timestamp="20260914T120000Z", model="uniad", purpose="collect",
                           repeat=0, experiment_id="e1", batch_id="pilot_a")
    metadata = {"identity": {"episode_id": "e1", "route_id": "6502",
                             "scenario_family": "Junction"},
                "run_identity": identity.__dict__}
    (batch / "episode.json").write_text(json.dumps(metadata))
    (batch / "manifest.json").write_text(json.dumps({
        "episode_id": "e1", "status": "complete", "files": []}))
    output = tmp_path / "data/indexes/stage1/b2d/pilot_a/episodes.parquet"
    build_episode_index(raw, output)
    row = pq.read_table(output).to_pylist()[0]
    assert row["batch_id"] == "pilot_a"
    assert row["relative_path"] == "batches/stage1/b2d/pilot_a/episodes/e1"
    metadata["run_identity"]["batch_id"] = "pilot_b"
    (batch / "episode.json").write_text(json.dumps(metadata))
    import pytest
    with pytest.raises(ValueError, match="outside its recorded batch"):
        build_episode_index(raw, output)


def test_index_reads_new_scene_layer_with_explicit_identity_and_rejects_wrong_scene(tmp_path: Path):
    import pytest
    raw = tmp_path / "data/raw/posttraining_v1"
    identity = RunIdentity(stage="stage1", source="b2d", scene="b2d_uniad_6502_Junction",
                           timestamp="20260916T090000Z", model="uniad", purpose="collect",
                           repeat=0, experiment_id="e2", batch_id="pilot_new")
    episode = raw / "batches/stage1/b2d/pilot_new/b2d_uniad_6502_Junction/episodes/e2"
    episode.mkdir(parents=True)
    metadata = {"identity": {"episode_id": "e2", "route_id": "6502",
                             "scenario_family": "Junction"}, "run_identity": identity.__dict__}
    (episode / "episode.json").write_text(json.dumps(metadata))
    (episode / "manifest.json").write_text(json.dumps({
        "episode_id": "e2", "status": "complete", "files": []}))
    output = tmp_path / "data/indexes/new.parquet"
    build_episode_index(raw, output)
    row = pq.read_table(output).to_pylist()[0]
    assert row["raw_layout"] == "scene_v1"
    assert row["relative_path"] == (
        "batches/stage1/b2d/pilot_new/b2d_uniad_6502_Junction/episodes/e2")
    metadata["run_identity"]["scene"] = "another_scene"
    (episode / "episode.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="batch/scene"):
        build_episode_index(raw, output)
