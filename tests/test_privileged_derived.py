from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.onsite_common.data_contract.derived.privileged import derive_privileged


def test_future_join_and_mask(tmp_path: Path) -> None:
    episode = tmp_path / "episode"
    output = tmp_path / "derived"
    episode.mkdir()
    output.mkdir()
    rows = []
    for step in (0, 10, 20):
        rows.append({
            "agent_step": step, "carla_elapsed_seconds": step / 20.0, "actor_id": 7,
            "x": float(step), "y": 0.0, "z": 0.0,
            "vel_x": 1.0, "vel_y": 0.0, "vel_z": 0.0,
            "bbox_extent_x": 1.0, "bbox_extent_y": 1.0, "bbox_extent_z": 1.0,
        })
    pq.write_table(pa.Table.from_pylist(rows), episode / "actor_state_stream_v1.parquet")
    result = derive_privileged(episode, output)
    assert result["available"] and result["actor_state_count"] == 3
    assert result["source_format"] == "parquet"
    with np.load(output / "privileged_gt_v1.npz", allow_pickle=False) as archive:
        assert archive["future_positions"].shape == (3, 6, 3)
        assert archive["future_valid_mask"][0, 0]
        assert archive["future_valid_mask"][0, 1]
        assert not archive["future_valid_mask"][0, 2]
