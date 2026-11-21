from __future__ import annotations

import json

import numpy as np
import pytest

from src.onsite_uniad.collection.metric_adapter import build
from src.onsite_uniad.collection.metric_adapter import synthetic_smoke_plan_offsets


def _metric_stream(path):
    rows = [
        {
            "agent_step": step,
            "carla_elapsed_seconds": step * 0.1,
            "state": {"location": [float(step), 0.0]},
            "plan": [[float(step + i), 0.0] for i in range(6)],
            "evaluator_namespace": "b2d_proxy",
            "generator_version": "teacher_truth_test",
        }
        for step in range(2)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_pure_uniad_raw_requires_real_six_camera_payload(tmp_path):
    metric = tmp_path / "metric.jsonl"
    _metric_stream(metric)
    raw_root = tmp_path / "raw"
    with pytest.raises(ValueError, match="production episode missing real six-camera"):
        build(metric, raw_root, episode_id="real_requires_sensors", project_seed=23)
    assert not list(raw_root.rglob("manifest.json"))


def test_unverified_sidecar_cannot_be_promoted_to_real_teacher(tmp_path):
    metric = tmp_path / "metric.jsonl"
    _metric_stream(metric)
    sidecar = tmp_path / "claimed_pdm_shadow.jsonl"
    sidecar.write_text("{}\n", encoding="utf-8")
    raw_root = tmp_path / "raw"
    with pytest.raises(ValueError, match="lacks a versioned schema"):
        build(metric, raw_root, episode_id="unverified_teacher", teacher_shadow_stream=sidecar)
    assert not raw_root.exists()


def test_offline_reconstruction_requires_explicit_seed(tmp_path):
    metric = tmp_path / "metric.jsonl"
    _metric_stream(metric)
    raw_root = tmp_path / "raw"
    with pytest.raises(ValueError, match="requires a recorded project seed"):
        build(metric, raw_root, episode_id="missing_seed", synthetic_smoke=True)
    assert not raw_root.exists()


def test_synthetic_plan_offsets_are_explicit_and_never_pdm(tmp_path):
    metric = tmp_path / "metric.jsonl"
    _metric_stream(metric)
    raw_root = tmp_path / "raw"
    episode = build(metric, raw_root, episode_id="synthetic_teacher_smoke", synthetic_smoke=True, project_seed=23)
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    assert metadata["teacher"]["teacher_version"] == "synthetic_plan_offset_smoke"
    assert "pdm" not in json.dumps(metadata["teacher"]).lower()
    with np.load(episode / "teacher/00000000.npz", allow_pickle=False) as teacher:
        assert teacher["candidate_trajectories"].shape == (3, 6, 2)
        assert int(teacher["selected_index"]) == 0
        np.testing.assert_array_equal(teacher["trajectory"], teacher["candidate_trajectories"][0])


def test_synthetic_helper_rejects_nonfinite_plan():
    plan = np.zeros((6, 2), dtype=np.float32)
    plan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite 6x2"):
        synthetic_smoke_plan_offsets(plan)
