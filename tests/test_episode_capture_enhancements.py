from pathlib import Path
import numpy as np
import pytest
from src.onsite_common.collection import EpisodeCollector
from tests.test_episode_collector import _metadata

def test_capture_writes_actor_parquet_geometry_and_student_npz(tmp_path: Path):
    pytest.importorskip("pyarrow")
    collector = EpisodeCollector(tmp_path, _metadata(), heavy_hz=10, runtime_hz=20)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    actor = {
        "actors": [{
            "actor_id": 7, "type_id": "vehicle.test", "semantic_class": "vehicle",
            "location": {"x": 1, "y": 2, "z": 0},
            "velocity": {"x": 0, "y": 0, "z": 0},
            "bounding_box": {"extent": {"x": 1, "y": 1, "z": 1}},
        }]
    }
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 0.0,
         "carla_world_frame": 11, "sensor_frame_ids": {"CAM_FRONT": 11},
         "model_forward": True, "heavy_capture_index": 0,
         "student_prediction_source_step": 0},
        images={"CAM_FRONT": image},
        privileged_gt={"ego_xy": [0, 0], "boxes": np.zeros((1, 9), dtype=np.float32),
                        "labels": np.array([3], dtype=np.int64)},
        teacher={"trajectory": [[0, 0], [1, 0]], "scores": [1]},
        actor_state=actor,
        route_geometry={"waypoint_xyz": np.zeros((2, 3), dtype=np.float32),
                        "waypoint_yaw": np.zeros(2, dtype=np.float32),
                        "road_id": np.zeros(2, dtype=np.int64),
                        "lane_id": np.zeros(2, dtype=np.int64),
                        "command": np.zeros(2, dtype=np.int64)},
        reference_outputs={"planning_trajectory": np.zeros((6, 2), dtype=np.float32)},
    )
    target = collector.finalize()
    assert (target / "actor_state_stream_v1.parquet").is_file()
    assert (target / "route_geometry_v1.npz").is_file()
    assert (target / "student/00000000.npz").is_file()
    assert (target / "gt/00000000.npz").is_file()
    with np.load(target / "gt/00000000.npz", allow_pickle=False) as gt:
        assert gt["boxes"].shape == (1, 9)
        assert gt["labels"].dtype == np.int64
    timeline = __import__("pyarrow.parquet", fromlist=["read_table"]).read_table(
        target / "timeline.parquet").to_pylist()[0]
    assert timeline["carla_world_frame"] == 11
    assert timeline["model_forward"] is True

def test_capture_rejects_object_privileged_gt(tmp_path: Path):
    collector = EpisodeCollector(tmp_path, _metadata())
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="object dtype"):
        collector.observe(
            {"agent_step": 0, "carla_elapsed_seconds": 0.0},
            images={"CAM_FRONT": image},
            privileged_gt={"ego_xy": [0, 0], "bad": [{"not": "numeric"}]},
            teacher={"trajectory": [[0, 0]], "scores": [1]},
        )
    collector.abort()
