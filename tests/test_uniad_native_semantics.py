import math

import numpy as np

from src.onsite_uniad.native.tracking_targets import (
    OFFICIAL_PAST_DELTAS_SECONDS,
    actor_annotation,
    build_observed_infos,
    _regular_interval,
)


def _actor(actor_id, *, ego=False, x=10.0, y=2.0, yaw=90.0):
    return {
        "actor_id": actor_id,
        "type_id": "vehicle.audi.etron",
        "semantic_class": "vehicle",
        "is_ego": ego,
        "world_xyz": [0.0, 0.0, 0.0] if ego else [x, y, 2.0],
        "bbox_local_location_xyz": [0.0, 0.0, 0.0],
        "bbox_provenance_complete": True,
        "rotation_rpy": [0.0, 0.0, 0.0] if ego else [0.0, 0.0, yaw],
        "velocity_xyz": [0.0, 4.0, 0.0],
        "extent_xyz": [1.0, 2.0, 3.0],
    }


def test_official_tracking_history_is_nearest_first():
    assert OFFICIAL_PAST_DELTAS_SECONDS == (0.5, 1.0, 1.5, 2.0)


def test_raw_interval_maps_to_official_half_second_stride():
    times = np.arange(0.0, 1.0, 0.05, dtype=np.float64)
    assert math.isclose(_regular_interval(times), 0.05, abs_tol=1e-12)


def test_actor_annotation_uses_official_center_size_and_yaw_convention():
    actor = _actor(7)
    box, npc2world, center = actor_annotation(
        actor, np.eye(4), 0.0, {}, frame_rate_hz=20.0
    )
    assert np.allclose(center, [10.0, -2.0, 2.0], atol=1e-6)
    assert np.allclose(box[:3], [10.0, -2.0, 2.0], atol=1e-6)
    assert np.allclose(box[3:6], [4.0, 2.0, 6.0], atol=1e-6)
    assert math.isclose(float(box[6]), 0.0, abs_tol=1e-6)
    assert np.isfinite(npc2world).all()


def test_observed_infos_preserve_raw_rate_and_return_official_stride():
    refs = {
        0: {"model_forward_id": 0, "carla_world_frame": 100,
            "carla_elapsed_seconds": 0.0},
        1: {"model_forward_id": 1, "carla_world_frame": 101,
            "carla_elapsed_seconds": 0.05},
    }
    frames = {
        100: [_actor(1, ego=True), _actor(7)],
        101: [_actor(1, ego=True, x=0.0, y=0.0), _actor(7, x=10.1)],
    }
    timeline = {
        100: {"state": {"speed": 0.0}},
        101: {"state": {"speed": 0.0}},
    }
    infos, index, stride = build_observed_infos(
        frames, refs, timeline, np.eye(4), "episode"
    )
    assert len(infos) == 2
    assert index == {0: 0, 1: 1}
    assert stride == 10
    assert infos[0]["gt_boxes"].shape == (1, 9)
    assert infos[1]["gt_boxes"].shape == (1, 9)
