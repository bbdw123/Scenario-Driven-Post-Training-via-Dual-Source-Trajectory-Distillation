"""Reconstruct B2D tracking targets from immutable raw observations.

The raw collector runs at 20 Hz while the official B2D annotation contract
uses 0.5-second target steps. We retain every raw model-forward row and pass
the corresponding raw stride (normally 10) to the unmodified official
B2D_E2E_Dataset.get_ann_info implementation. Visibility/static-level parity
remains an independent evidence gate.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np


LEFT_TO_RIGHT = np.diag([1.0, -1.0, 1.0, 1.0])
OFFICIAL_TRAJECTORY_INTERVAL_SECONDS = 0.5
OFFICIAL_PAST_DELTAS_SECONDS = (0.5, 1.0, 1.5, 2.0)
OFFICIAL_FUTURE_DELTAS_SECONDS = tuple(0.5 * i for i in range(1, 13))


def carla_actor_pose(actor):
    """Return CARLA Transform.get_matrix() from recorded degrees/location."""
    roll, pitch, yaw = np.deg2rad(actor["rotation_rpy"])
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
        math.cos(yaw), math.sin(yaw),
    )
    pose = np.eye(4)
    pose[:3, :3] = [
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr],
    ]
    pose[:3, 3] = actor["world_xyz"]
    if not np.isfinite(pose).all():
        raise ValueError("nonfinite recorded actor pose")
    return pose


def actor_center(actor):
    if not actor.get("bbox_provenance_complete"):
        raise ValueError("exact bbox local offset is required")
    offset = np.asarray(actor["bbox_local_location_xyz"], dtype=np.float64)
    pose = carla_actor_pose(actor)
    return pose[:3, :3] @ offset + pose[:3, 3]


def geometric_actors(actors, ego):
    """Apply the official distance/elevation pre-filter before visibility."""
    origin = np.asarray(ego["world_xyz"], dtype=np.float64)
    return [
        actor for actor in actors
        if not actor["is_ego"]
        and np.linalg.norm(np.asarray(actor["world_xyz"])[:2] - origin[:2]) <= 75.0
        and abs(float(actor["world_xyz"][2]) - origin[2]) <= 10.0
    ]


def actor_annotation(actor, world2lidar, ego_yaw, previous_centers,
                     frame_rate_hz: float = 10.0):
    """Build the official prepare_B2D numeric fields before visibility."""
    if not np.isfinite(frame_rate_hz) or frame_rate_hz <= 0:
        raise ValueError("frame_rate_hz must be positive")
    pose = carla_actor_pose(actor)
    center = actor_center(actor) * [1.0, -1.0, 1.0]
    local_center = (world2lidar @ np.r_[center, 1.0])[:3]
    size = np.asarray(actor["extent_xyz"])[[1, 0, 2]] * 2.0
    npc2world = LEFT_TO_RIGHT @ pose @ LEFT_TO_RIGHT
    if actor["semantic_class"] == "vehicle":
        vehicle2lidar = world2lidar @ npc2world
        yaw_local = math.atan2(vehicle2lidar[1, 0], vehicle2lidar[0, 0])
        speed = float(np.dot(np.asarray(actor["velocity_xyz"]), pose[:3, 0]))
    else:
        yaw_local = -math.radians(actor["rotation_rpy"][2]) - ego_yaw + math.pi / 2.0
        previous = previous_centers.get(int(actor["actor_id"]))
        speed = (
            float(np.linalg.norm((center - previous)[:2]) * frame_rate_hz)
            if previous is not None else 0.0
        )
    yaw_box = -yaw_local - math.pi / 2.0
    expected_yaw = math.radians(actor["rotation_rpy"][2])
    if abs(expected_yaw - math.atan2(pose[1, 0], pose[0, 0])) > 0.01:
        c, s = math.cos(expected_yaw), math.sin(expected_yaw)
        corrected = pose.copy()
        corrected[:3, :3] = [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]
        npc2world = LEFT_TO_RIGHT @ corrected @ LEFT_TO_RIGHT
    return (
        np.r_[local_center, size, yaw_box,
              speed * math.cos(yaw_local), speed * math.sin(yaw_local)],
        npc2world,
        center,
    )


def _regular_interval(times: np.ndarray) -> float:
    if len(times) < 2:
        raise ValueError("at least two model-forward references are required")
    deltas = np.diff(times)
    interval = float(np.median(deltas))
    if interval <= 0 or not np.allclose(deltas, interval, atol=2e-4, rtol=0.0):
        raise ValueError("model-forward elapsed times are not regular")
    return interval


def build_observed_infos(frames, refs, timeline, lidar2ego, episode_id):
    """Create a raw-rate official-info sequence and return its target stride.

    Official B2D sample_interval=5 means 0.5 seconds at 10 Hz. The raw
    collector records 20 Hz, so the equivalent stride is 10. We derive this
    from immutable timestamps instead of hard-coding a raw frame count.
    """
    infos, index_by_forward, previous_centers = [], {}, {}
    ordered = sorted(refs.items(), key=lambda item: float(item[1]["carla_elapsed_seconds"]))
    if any(int(fid) != int(ref["model_forward_id"]) for fid, ref in ordered):
        raise ValueError("model_forward_id key disagrees with reference row")
    times = np.asarray(
        [float(ref["carla_elapsed_seconds"]) for _, ref in ordered],
        dtype=np.float64,
    )
    raw_interval = _regular_interval(times)
    raw_stride = int(round(OFFICIAL_TRAJECTORY_INTERVAL_SECONDS / raw_interval))
    if raw_stride <= 0 or not math.isclose(
        raw_stride * raw_interval, OFFICIAL_TRAJECTORY_INTERVAL_SECONDS,
        abs_tol=2e-4, rel_tol=0.0,
    ):
        raise ValueError(
            "raw elapsed interval {} cannot represent official 0.5s target step".format(
                raw_interval
            )
        )
    frame_rate_hz = 1.0 / raw_interval
    for fid, ref in ordered:
        world = int(ref["carla_world_frame"])
        actors = frames.get(world)
        if actors is None:
            raise ValueError("actor observation missing at world frame {}".format(world))
        ego = next((a for a in actors if a["is_ego"]), None)
        if ego is None:
            raise ValueError("ego missing at world frame {}".format(world))
        pose = carla_actor_pose(ego)
        e2g = LEFT_TO_RIGHT @ pose @ LEFT_TO_RIGHT
        w2l = np.linalg.inv(e2g @ lidar2ego)
        ego_yaw = -math.radians(ego["rotation_rpy"][2])
        selected = geometric_actors(actors, ego)
        rows, npc_poses, centers = [], [], {}
        for actor in selected:
            box, npc, center = actor_annotation(
                actor, w2l, ego_yaw, previous_centers, frame_rate_hz=frame_rate_hz
            )
            rows.append(box)
            npc_poses.append(npc)
            centers[int(actor["actor_id"])] = center
        if rows:
            previous_centers = centers
        state = timeline[world]["state"]
        speed = float(state["speed"])
        info = {
            "folder": episode_id,
            "frame_idx": int(fid),
            "sensors": {"LIDAR_TOP": {"world2lidar": w2l}},
            "gt_boxes": np.asarray(rows, dtype=np.float32).reshape((-1, 9)),
            "gt_names": np.asarray([a["type_id"] for a in selected], dtype=object),
            "gt_ids": np.asarray([int(a["actor_id"]) for a in selected], dtype=np.int64),
            "num_points": np.full(len(rows), -1, dtype=np.int64),
            "npc2world": np.asarray(npc_poses, dtype=np.float32).reshape((-1, 4, 4)),
            "ego_size": np.asarray(ego["extent_xyz"])[[1, 0, 2]] * 2.0,
            "ego_vel": np.asarray([speed, 0.0, 0.0], dtype=np.float32),
        }
        index_by_forward[int(fid)] = len(infos)
        infos.append(info)
    if not infos:
        raise ValueError("official target sequence is empty")
    return infos, index_by_forward, raw_stride


class ObservedB2DTargets:
    """Use the unmodified official dataset and target transforms on raw infos."""

    def __init__(self, infos, index_by_forward, config_path: Path, sample_interval: int):
        from mmcv import Config
        from mmcv.datasets.B2D_e2e_dataset import B2D_E2E_Dataset
        from mmcv.core.bbox.structures.box_3d_mode import Box3DMode
        from mmcv.datasets.pipelines.loading import LoadAnnotations3D_E2E
        from mmcv.datasets.pipelines.transforms_3d import (
            ObjectRangeFilterTrack,
            ObjectNameFilterTrack,
        )

        cfg = Config.fromfile(str(config_path))
        dataset_cfg = cfg.data.train
        dataset = object.__new__(B2D_E2E_Dataset)
        dataset.data_infos = infos
        dataset.NameMapping = dict(cfg.NameMapping)
        dataset.CLASSES = tuple(cfg.class_names)
        dataset.box_mode_3d = Box3DMode.LIDAR
        dataset.with_velocity = True
        dataset.sample_interval = int(sample_interval)
        dataset.past_frames = int(dataset_cfg.get("past_frames", 4))
        dataset.future_frames = int(dataset_cfg.get("future_frames", 4))
        dataset.predict_frames = int(dataset_cfg.get("predict_frames", 12))
        if dataset.sample_interval <= 0:
            raise ValueError("official raw-rate sample_interval must be positive")
        self.dataset, self.index = dataset, index_by_forward
        self.sample_interval = dataset.sample_interval
        self.loader = LoadAnnotations3D_E2E(
            with_bbox_3d=True,
            with_label_3d=True,
            with_attr_label=False,
            with_vis_token=False,
            with_future_anns=False,
            with_ins_inds_3d=True,
            ins_inds_add_1=True,
        )
        self.range_filter = ObjectRangeFilterTrack(cfg.point_cloud_range)
        self.name_filter = ObjectNameFilterTrack(cfg.class_names)

    def annotation(self, forward_id):
        if int(forward_id) not in self.index:
            raise ValueError(
                "official converter has no annotation at forward {}".format(forward_id)
            )
        ann = self.dataset.get_ann_info(self.index[int(forward_id)])
        result = self.loader(
            {
                "ann_info": copy.deepcopy(ann),
                "bbox3d_fields": [],
                "pts_mask_fields": [],
                "pts_seg_fields": [],
            }
        )
        result = self.name_filter(self.range_filter(result))
        return result
