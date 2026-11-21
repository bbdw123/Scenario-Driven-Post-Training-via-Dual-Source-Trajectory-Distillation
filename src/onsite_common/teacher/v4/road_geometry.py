"""Source-bound native CARLA road membership for derived candidate scoring.

This is the position predicate of B2D OffRoadTest (Driving OR Parking), not a
full-footprint or traffic-rule oracle. Actor collision remains a separate OBB
check. Navigation route chords must never stand in for OpenDRIVE road geometry.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


class CarlaRoadGeometry:
    """An immutable per-frame binding to the exact saved map and ego pose."""

    policy = "b2d_offroad_driving_or_parking_position_v1"

    def __init__(self, carla_map: Any, carla_module: Any, *,
                 xodr_sha256: str, criterion_sha256: str,
                 ego2world: Sequence[Sequence[float]], world_frame: int,
                 timestamp: float) -> None:
        matrix = np.asarray(ego2world, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("road geometry requires finite ego2world 4x4")
        if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9):
            raise ValueError("road geometry ego2world is not homogeneous")
        if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5):
            raise ValueError("road geometry ego2world rotation is not orthonormal")
        if not math.isclose(float(np.linalg.det(matrix[:3, :3])), 1.0, abs_tol=1e-5):
            raise ValueError("road geometry ego2world is not a proper rotation")
        for value in (xodr_sha256, criterion_sha256):
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("road geometry requires source SHA-256")
        if isinstance(world_frame, bool) or int(world_frame) != world_frame or world_frame < 0:
            raise ValueError("road geometry requires exact frame identity")
        if not math.isfinite(float(timestamp)):
            raise ValueError("road geometry requires finite timestamp")
        self._map, self._carla, self._matrix = carla_map, carla_module, matrix.copy()
        self._binding = dict(policy=self.policy, xodr_sha256=xodr_sha256,
                            criterion_sha256=criterion_sha256,
                            carla_version=carla_module.Client("127.0.0.1", 0).get_client_version(),
                            ego2world=matrix.tolist(), world_frame=int(world_frame),
                            timestamp=float(timestamp))

    @property
    def binding(self) -> dict:
        """Return a copy so callers cannot mutate the source identity."""
        return copy.deepcopy(self._binding)

    def validate_context(self, scenario: Mapping[str, Any]) -> None:
        if scenario.get("road_geometry") != self.binding:
            raise ValueError("road geometry context/provenance mismatch")
        if scenario.get("world_frame") != self.binding["world_frame"] or not math.isclose(
                float(scenario.get("timestamp", float("nan"))), self.binding["timestamp"], abs_tol=1e-6):
            raise ValueError("road geometry frame/time mismatch")

    def outside(self, points: Sequence[Sequence[float]]) -> bool:
        for point in points:
            if len(point) != 2 or not all(math.isfinite(float(v)) for v in point):
                raise ValueError("road query requires finite XY")
            xyz = self._matrix @ np.array([point[0], point[1], 0.0, 1.0])
            location = self._carla.Location(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))
            # Same native calls and lane union as the unmodified B2D OffRoadTest.
            driving = self._map.get_waypoint(location, project_to_road=False)
            parking = self._map.get_waypoint(location, project_to_road=False,
                                            lane_type=self._carla.LaneType.Parking)
            if driving is None and parking is None:
                return True
        return False


def load_saved_carla_map(xodr_path: Path, expected_sha256: str):
    """Read a caller-resolved immutable XODR; never search or substitute maps."""
    import carla
    payload = Path(xodr_path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("OpenDRIVE SHA-256 mismatch")
    return carla.Map(Path(xodr_path).stem, payload.decode("utf-8")), carla
