"""Derived manifests must not invent Teacher, RGB or actor ground truth."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.onsite_common.data_contract.derived.privileged import _parquet_actor_rows
from src.onsite_uniad.collection.representation.builder import build


def test_actor_parquet_rejects_missing_numeric_gt(tmp_path: Path) -> None:
    stream = tmp_path / "actors.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "agent_step": 0, "carla_elapsed_seconds": 0.0, "actor_id": 7,
        "x": 1.0, "y": 2.0, "z": 3.0,
        "vel_x": 0.0, "vel_y": 0.0, "vel_z": 0.0,
        "bbox_extent_x": 1.0, "bbox_extent_y": 1.0,
    }]), stream)
    with pytest.raises(ValueError, match="bbox_extent_z"):
        _parquet_actor_rows(stream)


def test_derived_manifest_marks_absent_assets_unavailable(tmp_path: Path) -> None:
    episode = tmp_path / "episode"
    output = tmp_path / "derived"
    episode.mkdir()
    (episode / "episode.json").write_text(json.dumps({
        "schema": {
            "schema_version": "posttraining_v1",
            "evaluator_namespace": "b2d_proxy",
            "generator_version": "test_generator_v1",
        },
        "identity": {"episode_id": "test_episode"},
    }))
    pq.write_table(pa.Table.from_pylist([{
        "agent_step": 0, "carla_elapsed_seconds": 0.0,
    }]), episode / "timeline.parquet")
    assert build(episode, output) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    samples = json.loads((output / "samples.json").read_text())
    assert manifest["evaluator_namespace"] == "b2d_proxy"
    assert manifest["source_generator_version"] == "test_generator_v1"
    assert manifest["facts"]["teacher_selected"] is False
    assert manifest["facts"]["rgb"] is False
    assert manifest["facts"]["ego_state"] is False
    assert samples == []
    assert "native_training_ready" not in manifest["facts"]
