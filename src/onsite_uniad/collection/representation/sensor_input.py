"""Native UniAD input decoding for captured six-camera episodes.

This module owns only input decoding and metadata/target construction. Training
lifecycle and checkpoint handling belong to ``shared post-training pipeline``.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple, Iterable, Sequence

import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
MEAN = np.array([103.530, 116.280, 123.675], dtype=np.float32)  # official BGR order


class CanBus(list):
    """List-compatible can-bus value expected by the upstream UniAD pipeline."""

    def __getitem__(self, key):
        value = super().__getitem__(key)
        return CanBus(value) if isinstance(key, slice) else value

    def __isub__(self, other):
        if np.isscalar(other):
            for index in range(len(self)):
                self[index] -= float(other)
        else:
            for index, value in enumerate(other):
                self[index] -= float(value)
        return self


def read_frames(stream: Path, episode: Path, limit: int) -> List[Tuple[dict, List[Path], Path]]:
    """Resolve complete six-camera/teacher samples without fabricating inputs.

    frames_v1.jsonl stores the canonical agent_step for each heavy
    capture.  The episode writer uses the same value as the zero-padded RGB
    and Teacher filename.  Keep this join in one adapter and format the
    directory component explicitly; a literal {\:08d} path would silently
    turn every valid sample into a false shortage.
    """
    stream = Path(stream).resolve()
    episode = Path(episode).resolve()
    if int(limit) <= 0:
        raise ValueError("limit must be positive")
    frame_file = stream / "frames_v1.jsonl"
    if not frame_file.is_file():
        raise FileNotFoundError("sensor stream is missing frames_v1.jsonl: {}".format(frame_file))
    rows = [json.loads(line) for line in frame_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = []
    for row in rows:
        frame = int(row.get("agent_step", row.get("frame_id", row.get("carla_frame_id"))))
        frame_dir = episode / "rgb" / "{:08d}".format(frame)
        camera_paths = [frame_dir / "{}.jpg".format(camera) for camera in CAMERAS]
        teacher_path = episode / "teacher" / "{:08d}.npz".format(frame)
        if all(path.is_file() for path in camera_paths) and teacher_path.is_file():
            samples.append((row, camera_paths, teacher_path))
        if len(samples) >= limit:
            break
    if len(samples) < limit:
        raise RuntimeError("real sample shortage: requested={} available={}".format(limit, len(samples)))
    return samples


def load_images(paths: List[Path], device: Any, *, image_cache=None,
                image_cache_capacity: int = 0) -> Any:
    """Decode six JPEGs into native BGR tensors, optionally reusing raw frames.

    The cache stores immutable uint8 CHW arrays on the host.  Normalisation and
    device transfer still happen for every call, so the cache cannot change the
    model input or temporal state; it only avoids decoding the same JPEG again
    when adjacent target frames share their three-frame history.
    """
    from PIL import Image
    import torch

    if image_cache is not None and int(image_cache_capacity) <= 0:
        raise ValueError("image_cache_capacity must be positive when image_cache is supplied")
    arrays = []
    for path in paths:
        key = str(Path(path).resolve())
        cached = image_cache.pop(key, None) if image_cache is not None else None
        if cached is None:
            rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            cached = rgb[..., ::-1].copy().transpose(2, 0, 1)
        if image_cache is not None:
            image_cache[key] = cached
            while len(image_cache) > int(image_cache_capacity):
                image_cache.popitem(last=False)
        arrays.append(cached.astype(np.float32) - MEAN[:, None, None])
    return torch.from_numpy(np.stack(arrays, axis=0)).unsqueeze(0).to(device).contiguous()

def teacher_target(path: Path, planning_steps: int, device: Any) -> Tuple[Any, Any]:
    """Load one dense v4 trajectory and construct the native planning target."""
    import torch

    with np.load(path, allow_pickle=False) as archive:
        trajectory = np.asarray(archive["trajectory"], dtype=np.float32)
    target = native_teacher_planning_target(trajectory, planning_steps)
    mask = np.ones_like(target, dtype=np.bool_)
    return (
        torch.from_numpy(target).view(1, 1, planning_steps, 3).to(device),
        torch.from_numpy(mask).view(1, 1, planning_steps, 3).to(device),
    )


def native_teacher_planning_target(trajectory: np.ndarray, planning_steps: int) -> np.ndarray:
    """Convert immutable v4 ``[x-forward, y-right]`` to UniAD ``[right, forward, yaw]``.

    v4 records 31 points at 0.1 s (t=0.0 ... 3.0). UniAD consumes six
    points at 0.5 ... 3.0 s. The native collision loss uses the third value
    as the ego box yaw; its frame has yaw ``pi`` for a straight-ahead car, so
    that value is derived from the dense path instead of being left at zero.
    """
    values = np.asarray(trajectory, dtype=np.float32)
    if int(planning_steps) != 6 or values.shape != (31, 2):
        raise ValueError("teacher v4/native UniAD horizon mismatch: source={} native_steps={}"
                         .format(values.shape, planning_steps))
    if not np.isfinite(values).all():
        raise ValueError("teacher trajectory contains non-finite coordinates")
    indices = np.asarray([5, 10, 15, 20, 25, 30], dtype=np.int64)
    native_xy = values[indices][:, [1, 0]]
    headings = []
    last_heading = 0.0
    for index in indices.tolist():
        before = values[max(0, index - 1)]
        after = values[min(len(values) - 1, index + 1)]
        delta = after - before
        if float(np.linalg.norm(delta)) > 1e-6:
            last_heading = float(np.arctan2(delta[1], delta[0]))
        yaw = float(np.pi + last_heading)
        yaw = (yaw + np.pi) % (2.0 * np.pi) - np.pi
        headings.append(yaw)
    return np.ascontiguousarray(np.column_stack((native_xy, np.asarray(headings, dtype=np.float32))))


def make_meta(calibration: dict, frame: dict) -> dict:
    """Build metadata required by native ``forward_test``."""
    lidar2img = [np.asarray(calibration["lidar2img"][camera], dtype=np.float32) for camera in CAMERAS]
    return {
        "scene_token": "real_sensor_episode",
        "can_bus": CanBus([0.0] * 18),
        "lidar2img": lidar2img,
        "img_shape": [(900, 1600, 3)] * 6,
        "ori_shape": [(900, 1600, 3)] * 6,
        "pad_shape": [(928, 1600, 3)] * 6,
        "scale_factor": 1.0,
        "flip": False,
        "pcd_horizontal_flip": False,
        "pcd_vertical_flip": False,
        "box_mode_3d": 0,
        "sample_idx": str(frame.get("carla_frame_id", frame.get("agent_step"))),
        "prev_bev": None,
    }


def convert_to_uniad_6point(raw_xy: Iterable[Sequence[float]], source_frame: str, target_frame: str, horizon_seconds: float = 3.0) -> list[list[float]]:
    if source_frame != target_frame:
        raise ValueError("coordinate conversion requires an explicit frame adapter")
    points = [[float(p[0]), float(p[1])] for p in raw_xy]
    if len(points) < 2 or not all(math.isfinite(v) for p in points for v in p):
        raise ValueError("raw teacher trajectory is invalid")
    indices = [round(i * (len(points) - 1) / 5) for i in range(6)]
    return [points[i] for i in indices]
