"""Check protocol declarations against serialized collector and derived artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from src.onsite_common.collection import EpisodeCollector
from src.onsite_common.analysis.observation_replay import build_input_audit
from src.onsite_uniad.collection.representation.builder import build as build_uniad_derived

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "protocol/schemas/posttraining_v1"


def _schema(name: str) -> dict:
    return yaml.safe_load((SCHEMAS / name).read_text(encoding="utf-8"))


def _metadata() -> dict:
    return {
        "identity": {"episode_id": "schema_fixture", "route_id": "6504",
                     "scenario_family": "fixture", "town": "Town05", "map": "Town05", "seed": 7},
        "runtime": {"carla_version": "0.9.15", "map_version": "Town05",
                    "runtime_frequency": 20, "capture_frequency": 10,
                    "start_time": "fixture", "end_time": "fixture",
                    },
        "student": {"model_name": "uniad", "checkpoint_logical_name": "fixture",
                    "checkpoint_sha256": "a" * 64, "runner_variant": "original_fp32",
                    "runner_manifest_sha256": "b" * 64},
        "teacher": {"teacher_name": "fixture", "teacher_version": "1", "teacher_commit": "fixture",
                    "proposal_generator_version": "fixture", "scorer_namespace": "fixture_proxy",
                    "scorer_version": "1", "selector_version": "fixture"},
        "evaluator": {"namespace": "b2d_proxy", "version": "fixture"},
        "code": {"root_git_commit": "fixture", "competition_commit": "fixture",
                 "bench2drive_commit": "fixture", "bench2drivezoo_commit": "fixture"},
        "schema": {"posttraining_schema": "posttraining_v1", "schema_version": "posttraining_v1",
                   "evaluator_namespace": "b2d_proxy", "generator_version": "schema_fixture"},
    }


def test_schema_matches_collector_physical_artifacts_and_native_refs(tmp_path: Path):
    collector = EpisodeCollector(tmp_path / "raw", _metadata())
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    cameras = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
               "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
    for step in range(3):
        collector.observe(
            {"agent_step": step, "carla_elapsed_seconds": step * 0.05,
             "carla_world_frame": 100 + step,
             "sensor_frame_ids": {camera: 100 + step for camera in cameras},
             "model_forward": True, "heavy_capture_index": step // 2,
             "student_prediction_source_step": step,
             "state": {"speed": 1.0}, "control": {"steer": 0.0},
             "plan": [[1.0, 0.0]]},
            images={camera: image for camera in cameras},
            privileged_gt={"ego_xy": [float(step), 0.0],
                           "observer": {"speed": float(step)}},
            teacher={"trajectory": [[1.0, 0.0], [2.0, 0.0]], "scores": [0.8],
                     "candidate_trajectories": [[[1.0, 0.0], [2.0, 0.0]]],
                     "candidate_scores": [0.8], "selected_index": 0,
                     "score_margin": 0.3},
            event={"event_type": "disagreement"} if step == 1 else None,
            actor_state={"actors": [{"actor_id": 5, "type_id": "vehicle.fixture",
                                      "semantic_class": "vehicle",
                                      "location": {"x": float(step), "y": 0.0, "z": 0.0},
                                      "velocity": {"x": 1.0, "y": 0.0, "z": 0.0},
                                      "bounding_box": {"extent": {"x": 1.0, "y": 0.5, "z": 0.5}}}]},
            traffic_control={"lights": [{"traffic_light_id": 9, "state": "Green",
                                          "affects_ego_available": False}]},
            route_geometry={"waypoint_xyz": np.zeros((2, 3), np.float32),
                            "waypoint_yaw": np.zeros(2, np.float32),
                            "road_id": np.zeros(2, np.int64),
                            "lane_id": np.zeros(2, np.int64),
                            "command": np.zeros(2, np.int64)} if step == 0 else None,
            reference_outputs={"planning_trajectory": np.ones((6, 2), np.float32)},
        )
    episode = collector.finalize()
    metadata = json.loads((episode / "episode.json").read_text())
    episode_schema = _schema("episode.schema.yaml")
    assert set(episode_schema["required"]) <= metadata.keys()
    for section, contract in episode_schema["sections"].items():
        assert set(contract["required"]) <= metadata[section].keys(), section
    assert "capabilities" not in metadata and "readiness" not in metadata
    for name, schema_name in (("timeline.parquet", "timeline.schema.yaml"),
                              ("events.parquet", "event.schema.yaml"),
                              ("actor_state_stream_v1.parquet", "actor_state.schema.yaml"),
                              ("traffic_control_stream_v1.parquet", "traffic_control.schema.yaml"),
                              ("world_observer_index_v1.parquet", "world_observer_index.schema.yaml")):
        table = pq.read_table(episode / name)
        contract = _schema(schema_name)
        required = contract["common_required"] if "common_required" in contract else contract["required"]
        assert set(required) <= set(table.schema.names), name
        assert table.num_rows > 0
    assert pq.read_table(episode / "events.parquet")["event_type"].to_pylist() == ["disagreement"]
    for name, schema_name, required_key in (("teacher/00000000.npz", "teacher.schema.yaml", "legacy_selected_first"),
                                            ("gt/00000000.npz", "privileged_gt.schema.yaml", "raw_frame"),
                                            ("student/00000000.npz", "student_outputs.schema.yaml", "required_keys"),
                                            ("route_geometry_v1.npz", "route_geometry.schema.yaml", "required_keys")):
        with np.load(episode / name, allow_pickle=False) as arrays:
            contract = _schema(schema_name)
            required = contract["raw_frame"]["required"] if required_key == "raw_frame" else (contract["legacy_selected_first"]["required"] if required_key == "legacy_selected_first" else contract[required_key])
            assert set(required) <= set(arrays.files), name
            assert all(arrays[key].dtype != object for key in arrays.files), name
    assert len(list((episode / "rgb").rglob("*.jpg"))) == 12
    manifest = json.loads((episode / "manifest.json").read_text())
    assert set(_schema("manifest.schema.yaml")["required"]) <= manifest.keys()
    assert all(set(_schema("manifest.schema.yaml")["file_entry_required"]) <= file.keys()
               for file in manifest["files"])
    assert all(hashlib.sha256((episode / file["file"]).read_bytes()).hexdigest() == file["sha256"]
               for file in manifest["files"])
    assert not (episode / "heavy_frame.json").exists()

    derived = tmp_path / "derived"
    assert build_uniad_derived(episode, derived) == 2
    sample = json.loads((derived / "samples.json").read_text())[0]
    assert sample["rgb_ref"] == "rgb/00000000"
    assert sample["teacher_ref"] == "teacher/00000000.npz"
    assert sample["student_ref"] == "student/00000000.npz"
    assert sample["privileged_gt_ref"] == "gt/00000000.npz"
    assert sample["diagnostic_candidate_ref"] is None
    with np.load(derived / "privileged_gt_v1.npz", allow_pickle=False) as arrays:
        assert set(_schema("privileged_gt.schema.yaml")["derived_actor"]["required"]) <= set(arrays.files)
        assert arrays["future_valid_mask"].dtype == np.bool_
    assert json.loads((derived / "manifest.json").read_text())["evaluator_namespace"] == "b2d_proxy"
    raw_digest = hashlib.sha256((episode / "manifest.json").read_bytes()).hexdigest()
    audit = build_input_audit(episode, tmp_path / "derived_input")
    audit_manifest = json.loads((audit / "manifest.json").read_text())
    assert audit_manifest["source_manifest_sha256"] == raw_digest
    assert audit_manifest["inputs_complete"] is False  # fixture has no forward refs
    assert audit_manifest["parity_tested"] is False
    assert audit_manifest["parity_pass"] is None
    assert hashlib.sha256((episode / "manifest.json").read_bytes()).hexdigest() == raw_digest
    audit_manifest.update(parity_tested=True, parity_pass=True, parity_evidence_ref="synthetic_test_only")
    (audit / "manifest.json").write_text(json.dumps(audit_manifest))
    import pytest
    with pytest.raises(ValueError, match="cannot overwrite measured numerical parity"):
        build_input_audit(episode, tmp_path / "derived_input")
    assert hashlib.sha256((episode / "manifest.json").read_bytes()).hexdigest() == raw_digest


def test_schema_directory_has_no_phantom_per_frame_or_method_files():
    assert not (SCHEMAS / "heavy_frame.schema.yaml").exists()
    assert not (SCHEMAS / "scenario_generation.schema.yaml").exists()
    assert not (SCHEMAS / "training_sample.schema.yaml").exists()
    assert not (SCHEMAS / "dataset_manifest.schema.yaml").exists()
    assert not (SCHEMAS / "reference_outputs.schema.yaml").exists()
