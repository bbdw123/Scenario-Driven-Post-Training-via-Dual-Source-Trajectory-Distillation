"""Forward-to-JPEG mapping must fail closed and deduplicate consumed frames."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from src.onsite_common.collection.observations.model_inputs import CAMERAS, capture_model_inputs


def _source(tmp_path: Path):
    sensor = tmp_path / "sensor"
    records = []
    for frame in (100, 101):
        cameras = {}
        for camera in CAMERAS:
            path = sensor / "rgb" / camera / "{:08d}.jpg".format(frame)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((64, 64, 3), frame % 255, dtype=np.uint8)).save(
                path, format="JPEG")
            cameras[camera] = {
                "frame_id": frame,
                "path": str(path.relative_to(sensor)),
            }
        records.append({"agent_step": frame - 100, "cameras": cameras})
    metrics = []
    for step, sensor_frame in enumerate((100, 100, 101, 101)):
        metrics.append({
            "agent_step": step,
            "student_prediction_source_step": step,
            "model_forward": True,
            "carla_world_frame": 200 + step,
            "carla_elapsed_seconds": 10.0 + 0.05 * step,
            "sensor_frame_ids": {camera: sensor_frame for camera in CAMERAS},
        })
    return sensor, records, metrics


def test_exact_refs_record_all_forwards_and_copy_unique_frames_once(tmp_path: Path):
    sensor, records, metrics = _source(tmp_path)
    stage = tmp_path / "raw"
    result = capture_model_inputs(stage, metrics, records, sensor,
                                  require_complete=True)
    assert result["forward_sensor_mapping_complete"] is True
    assert result["forward_count"] == 4
    assert result["unique_sensor_frames"] == 12
    assert len(list((stage / "rgb_sensor_frames").rglob("*.jpg"))) == 12
    refs = pq.read_table(stage / "model_input_refs_v1.parquet").to_pylist()
    assert refs[1]["cam_front_frame_id"] == 100
    assert refs[0]["history_forward_ids"] == [0]
    assert refs[0]["history_length"] == 1
    assert refs[0]["history_complete"] is True
    assert refs[3]["history_forward_ids"] == [0, 1, 2, 3]
    assert refs[3]["history_length"] == 4
    assert refs[3]["history_complete"] is True


def test_missing_consumed_frame_fails_before_writing_any_raw_asset(tmp_path: Path):
    sensor, records, metrics = _source(tmp_path)
    metrics[-1]["sensor_frame_ids"]["CAM_FRONT"] = 999
    stage = tmp_path / "raw"
    with pytest.raises(ValueError, match="missing .* consumed sensor frames"):
        capture_model_inputs(stage, metrics, records, sensor, require_complete=True)
    assert not stage.exists()
    optional = capture_model_inputs(stage, metrics, records, sensor,
                                    require_complete=False)
    assert optional["forward_sensor_mapping_complete"] is False
    assert not stage.exists()


def test_sensor_path_escape_is_rejected(tmp_path: Path):
    sensor, records, metrics = _source(tmp_path)
    records[0]["cameras"]["CAM_FRONT"]["path"] = "../../outside.jpg"
    with pytest.raises(ValueError, match="escapes sensor root"):
        capture_model_inputs(tmp_path / "raw", metrics, records, sensor,
                             require_complete=True)


def test_history_refs_are_not_truncated_to_a_guessed_queue(tmp_path: Path):
    sensor, records, metrics = _source(tmp_path)
    metrics.extend({**metrics[-1],
                    "agent_step": step,
                    "student_prediction_source_step": step,
                    "carla_world_frame": 200 + step,
                    "carla_elapsed_seconds": 10.0 + 0.05 * step}
                   for step in range(4, 7))
    stage = tmp_path / "raw"
    capture_model_inputs(stage, metrics, records, sensor, require_complete=True)
    refs = pq.read_table(stage / "model_input_refs_v1.parquet").to_pylist()
    assert refs[-1]["history_forward_ids"] == list(range(7))
    assert refs[-1]["history_length"] == 7
    assert refs[-1]["history_complete"] is True


def test_heavy_jpeg_and_exact_forward_input_share_episode_inode_when_bytes_match(tmp_path: Path):
    sensor, records, metrics = _source(tmp_path)
    stage = tmp_path / "raw"
    for camera in CAMERAS:
        heavy = stage / "rgb/00000000" / (camera + ".jpg")
        heavy.parent.mkdir(parents=True, exist_ok=True)
        heavy.write_bytes(sensor.joinpath(records[0]["cameras"][camera]["path"]).read_bytes())
    evidence = capture_model_inputs(stage, metrics, records, sensor, require_complete=True)
    assert evidence["same_episode_hardlinks"] == 6
    for camera in CAMERAS:
        heavy = stage / "rgb/00000000" / (camera + ".jpg")
        exact = stage / "rgb_sensor_frames" / camera / "00000100.jpg"
        assert heavy.stat().st_ino == exact.stat().st_ino
