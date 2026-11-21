"""Cross-layer replay and world-truth integration from worker streams to raw."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from src.onsite_common.data_contract.raw.episode import validate_episode_manifest
from src.onsite_uniad.collection.metric_adapter import build
from src.onsite_uniad.collection.representation.builder import build as build_uniad_derived

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def _metric_sensor(tmp_path: Path):
    sensor = tmp_path / "sensor_stream_v1"
    metrics, frames = [], []
    for step in range(4):
        world = 100 + step
        elapsed = 5.0 + 0.05 * step
        metrics.append({
            "agent_step": step, "carla_world_frame": world,
            "carla_elapsed_seconds": elapsed,
            "sensor_frame_ids": {camera: world for camera in CAMERAS},
            "model_forward": True, "student_prediction_source_step": step,
            "heavy_capture_index": step // 2 if step % 2 == 0 else None,
            "state": {"location": [float(step), 0.0]},
            "plan": [[float(index), 0.0] for index in range(6)],
            "evaluator_namespace": "b2d_proxy",
            "generator_version": "exact_replay_test",
        })
        cameras = {}
        for camera in CAMERAS:
            path = sensor / "rgb" / camera / "{:08d}.jpg".format(world)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((64, 64, 3), world, np.uint8)).save(
                path, format="JPEG")
            cameras[camera] = {"frame_id": world,
                               "path": str(path.relative_to(sensor))}
        frames.append({
            "agent_step": step, "carla_frame_id": world,
            "carla_elapsed_seconds": elapsed, "cameras": cameras,
        })
    metric_path = tmp_path / "metric.jsonl"
    metric_path.write_text("".join(json.dumps(row) + "\n" for row in metrics))
    (sensor / "frames_v1.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in frames))
    return metric_path, sensor, metrics


def test_native_descriptor_uses_all_consumed_forward_frames_not_heavy_parity(
        tmp_path: Path):
    metric, sensor, _ = _metric_sensor(tmp_path)
    episode = build(metric, tmp_path / "raw", episode_id="exact_inputs",
                    sensor_stream=sensor, project_seed=19)
    assert validate_episode_manifest(episode)["status"] == "complete"
    metadata = json.loads((episode / "episode.json").read_text())
    assert "capabilities" not in metadata and metadata["capture"]["model_input_refs_stream"] == "model_input_refs_v1.parquet"
    assert len(list((episode / "rgb").rglob("*.jpg"))) == 12
    assert len(list((episode / "rgb_sensor_frames").rglob("*.jpg"))) == 24
    refs = pq.read_table(episode / "model_input_refs_v1.parquet").to_pylist()
    assert [row["model_forward_id"] for row in refs] == [0, 1, 2, 3]
    out = tmp_path / "derived"
    assert build_uniad_derived(episode, out) == 2
    samples = json.loads((out / "samples.json").read_text())
    assert [sample["agent_step"] for sample in samples] == [0, 2]
    assert samples[1]["temporal_history_steps"] == [0, 1, 2]
    assert samples[1]["online_sensor_asset_refs"]["CAM_FRONT"] == (
        "rgb_sensor_frames/CAM_FRONT/00000102.jpg")
    assert samples[1]["temporal_history_complete"] is True
    assert samples[1]["temporal_history"] == 3
    assert samples[1]["online_causal_history_length"] == 3


def test_world_observer_sidecar_joins_actor_empty_light_and_route_once(tmp_path: Path):
    metric, sensor, metrics = _metric_sensor(tmp_path)
    world_path = tmp_path / "world.jsonl"
    rows = []
    for step, item in enumerate(metrics):
        frame = item["carla_world_frame"]
        rows.append({
            "schema_version": "carla_world_observation_v1",
            "agent_step": step, "world_frame": frame,
            "carla_elapsed_seconds": item["carla_elapsed_seconds"],
            "actor_state": {"actors": [{
                "world_frame": frame, "actor_id": 1, "type_id": "vehicle.ego",
                "semantic_class": "vehicle", "is_ego": True,
                "location": {"x": float(step), "y": 0.0, "z": 0.0},
                "velocity": {"x": 1.0, "y": 0.0, "z": 0.0},
                "bounding_box": {"extent": {"x": 2.0, "y": 0.8, "z": 0.7}},
            }]},
            "traffic_control": {"lights": []},
            "route_geometry": ({
                "waypoint_xyz": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                "waypoint_yaw": [0.0, 0.0],
                "road_id": [10, 10], "lane_id": [-1, -1], "command": [4, 4],
            } if step == 0 else None),
            "map_reference": ({"map_name": "Town12", "opendrive_sha256": "a" * 64,
                               "carla_version": "0.9.15"} if step == 0 else None),
            "unavailable": {},
        })
    world_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    episode = build(metric, tmp_path / "raw", episode_id="world_join",
                    sensor_stream=sensor, world_observer_stream=world_path,
                    project_seed=19)
    metadata = json.loads((episode / "episode.json").read_text())
    assert "capabilities" not in metadata and metadata["capture"]["actor_stream"] == "actor_state_stream_v1.parquet"
    assert metadata["capture"]["traffic_stream"] == "traffic_control_stream_v1.parquet"
    assert metadata["capture"]["world_observer_index"] == "world_observer_index_v1.parquet"
    assert metadata["runtime"]["map_reference"]["map_name"] == "Town12"
    assert len(pq.read_table(episode / "actor_state_stream_v1.parquet")) == 4
    assert all(row["lights_present"] is False for row in
               pq.read_table(episode / "traffic_control_stream_v1.parquet").to_pylist())
    with np.load(episode / "route_geometry_v1.npz", allow_pickle=False) as arrays:
        assert arrays["lane_id"].tolist() == [-1, -1]
    rows[1]["carla_elapsed_seconds"] += 0.01
    world_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="world observer frame/step/time"):
        build(metric, tmp_path / "raw", episode_id="bad_world_join",
              sensor_stream=sensor, world_observer_stream=world_path,
              project_seed=19)


def test_compact_v2_world_sidecar_restores_static_traffic_without_loss(tmp_path: Path):
    metric, sensor, metrics = _metric_sensor(tmp_path)
    world_path = tmp_path / "world_v2.jsonl"
    static = [{
        "traffic_light_id": 77,
        "location": {"x": 20.0, "y": 3.0, "z": 0.0},
        "rotation": {"roll": 0.0, "pitch": 0.0, "yaw": 90.0},
        "trigger_volume": {
            "location": {"x": 1.0, "y": 0.0, "z": 0.0},
            "rotation": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "extent": {"x": 2.0, "y": 1.0, "z": 1.0},
        },
    }]
    rows = []
    for step, item in enumerate(metrics):
        frame = item["carla_world_frame"]
        rows.append({
            "schema_version": "carla_world_observation_v2",
            "agent_step": step, "world_frame": frame,
            "carla_elapsed_seconds": item["carla_elapsed_seconds"],
            "actor_state": {"actors": [{
                "world_frame": frame, "actor_id": 1, "type_id": "vehicle.ego",
                "semantic_class": "vehicle", "is_ego": True,
                "location": {"x": float(step), "y": 0.0, "z": 0.0},
                "velocity": {"x": 1.0, "y": 0.0, "z": 0.0},
                "bounding_box": {"extent": {"x": 2.0, "y": 0.8, "z": 0.7}},
            }]},
            "traffic_control": {
                "world_frame": frame,
                "encoding": "snapshot" if step == 0 else "delta",
                "lights": ([{
                    "traffic_light_id": 77,
                    "state": "green" if step < 2 else "red",
                    "affects_ego_available": step >= 2,
                    "affects_ego": True if step >= 2 else None,
                    "affects_ego_unavailable_reason": (
                        None if step >= 2 else
                        "CARLA did not identify this light as affecting ego"),
                }] if step in (0, 2) else []),
            },
            "traffic_static": static if step == 0 else None,
            "route_geometry": ({
                "waypoint_xyz": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                "waypoint_yaw": [0.0, 0.0],
                "road_id": [10, 10], "lane_id": [-1, -1], "command": [4, 4],
            } if step == 0 else None),
            "map_reference": ({"map_name": "Town12", "opendrive_sha256": "a" * 64,
                               "carla_version": "0.9.15"} if step == 0 else None),
            "unavailable": {},
        })
    world_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    episode = build(metric, tmp_path / "raw", episode_id="world_v2_join",
                    sensor_stream=sensor, world_observer_stream=world_path,
                    project_seed=19)
    metadata = json.loads((episode / "episode.json").read_text())
    assert metadata["runtime"]["world_observer_schema"] == "carla_world_observation_v2"
    traffic = pq.read_table(episode / "traffic_control_stream_v1.parquet").to_pylist()
    assert len(traffic) == len(metrics)
    assert [row["state"] for row in traffic] == ["green", "green", "red", "red"]
    assert all(row["x"] == 20.0 and row["rot_yaw"] == 90.0 for row in traffic)
    rows[1]["traffic_control"]["lights"] = [{
        "traffic_light_id": 88, "state": "red",
        "affects_ego_available": False, "affects_ego": None,
        "affects_ego_unavailable_reason": "unknown",
    }]
    world_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="absent from static"):
        build(metric, tmp_path / "raw", episode_id="world_v2_bad_delta",
              sensor_stream=sensor, world_observer_stream=world_path,
              project_seed=19)
