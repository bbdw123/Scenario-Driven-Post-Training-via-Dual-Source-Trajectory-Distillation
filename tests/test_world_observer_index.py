"""Observed empty world frames must not be confused with a missed observer."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import numpy as np

from src.onsite_common.collection import EpisodeCollector
from tests.test_schema_docs import _metadata


def test_empty_and_missing_actor_traffic_frames_are_distinct(tmp_path: Path) -> None:
    collector = EpisodeCollector(tmp_path / "raw", _metadata())
    for step, actor, traffic in (
        (0, {"actors": [{"actor_id": 1, "is_ego": True,
                         "type_id": "vehicle.ego", "semantic_class": "ego",
                         "location": {"x": 0.0, "y": 0.0, "z": 0.0},
                         "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                         "bounding_box": {"extent": {"x": 1.0, "y": 0.5, "z": 0.5}}}]},
         {"lights": []}),
        (1, None, None),
    ):
        collector.observe({"agent_step": step, "carla_world_frame": 100 + step,
                           "carla_elapsed_seconds": 0.05 * step,
                           "state": {"speed": 0.0}, "control": {"brake": 0.0}},
                          images={camera: np.zeros((4, 5, 3), np.uint8) for camera in
                                  ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                                   "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")}
                          if step == 0 else None,
                          privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None,
                          actor_state=actor, traffic_control=traffic)
    episode = collector.finalize()
    rows = pq.read_table(episode / "world_observer_index_v1.parquet").to_pylist()
    assert len(rows) == 2
    assert rows[0]["actor_observation_valid"] is True
    assert rows[0]["actor_count"] == 0  # ego row is not a surrounding actor
    assert rows[0]["actor_row_count"] == 1
    assert rows[0]["traffic_observation_valid"] is True
    assert rows[0]["traffic_light_count"] == 0
    assert rows[1]["actor_observation_valid"] is False
    assert rows[1]["actor_count"] is None
    assert rows[1]["traffic_observation_valid"] is False
    assert rows[1]["traffic_light_count"] is None
    metadata = json.loads((episode / "episode.json").read_text())
    assert "capabilities" not in metadata and "readiness" not in metadata
