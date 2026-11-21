"""Deterministic geometric perturbations for ChauffeurNet-style post-training.

The augmenter operates on an explicit local geometric scene. It deliberately
does not transform UniAD latent queries: those tensors are scene-conditioned
features, not coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Mapping, Optional

import numpy as np


FRAME = "carla_ego_x_forward_y_right"
_EPS = 1e-9


class PerturbationKind(str, Enum):
    LATERAL = "lateral"
    LONGITUDINAL = "longitudinal"
    HEADING = "heading"
    COMBINED_POSE = "combined_pose"
    STUDENT_RESIDUAL = "student_residual"
    TRAJECTORY_MIDPOINT = "trajectory_midpoint"


@dataclass(frozen=True)
class PerturbationBounds:
    """Maximum absolute pose displacement accepted by the augmenter."""

    longitudinal_m: float = 0.5
    lateral_m: float = 0.5
    yaw_rad: float = math.pi / 3.0

    def __post_init__(self) -> None:
        values = (self.longitudinal_m, self.lateral_m, self.yaw_rad)
        if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in values):
            raise ValueError("perturbation bounds must be finite and positive")


@dataclass(frozen=True)
class EgoPoseDelta:
    """Pose displacement in the source ego frame: forward, right, clockwise yaw."""

    longitudinal_m: float = 0.0
    lateral_m: float = 0.0
    yaw_rad: float = 0.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(float(value))
               for value in (self.longitudinal_m, self.lateral_m, self.yaw_rad)):
            raise ValueError("pose delta must be finite")

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [self.longitudinal_m, self.lateral_m, self.yaw_rad], dtype=np.float64)


@dataclass(frozen=True)
class PerturbationSpec:
    """One deterministic perturbation request."""

    kind: PerturbationKind
    delta: EgoPoseDelta
    sample_id: str
    anchor_index: Optional[int] = None
    clipped: bool = False

    def __post_init__(self) -> None:
        kind = self.kind
        if not isinstance(kind, PerturbationKind):
            try:
                kind = PerturbationKind(str(kind))
            except ValueError as exc:
                raise ValueError("unknown perturbation kind: {}".format(self.kind)) from exc
            object.__setattr__(self, "kind", kind)
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id is required for reproducibility")
        if kind in (PerturbationKind.TRAJECTORY_MIDPOINT,
                    PerturbationKind.STUDENT_RESIDUAL) and self.anchor_index is None:
            raise ValueError("{} requires anchor_index".format(kind.value))
        if self.anchor_index is not None:
            if isinstance(self.anchor_index, bool) or int(self.anchor_index) != self.anchor_index:
                raise ValueError("anchor_index must be an integer")
            if int(self.anchor_index) < 0:
                raise ValueError("anchor_index must be non-negative")
        if kind == PerturbationKind.LATERAL and (
            abs(self.delta.longitudinal_m) > _EPS or abs(self.delta.yaw_rad) > _EPS
        ):
            raise ValueError("lateral perturbation cannot contain longitudinal/yaw displacement")
        if kind == PerturbationKind.LONGITUDINAL and (
            abs(self.delta.lateral_m) > _EPS or abs(self.delta.yaw_rad) > _EPS
        ):
            raise ValueError("longitudinal perturbation cannot contain lateral/yaw displacement")
        if kind == PerturbationKind.HEADING and (
            abs(self.delta.longitudinal_m) > _EPS or abs(self.delta.lateral_m) > _EPS
        ):
            raise ValueError("heading perturbation cannot contain translation")


@dataclass(frozen=True)
class PerturbedScene:
    """Geometry and target expressed in the perturbed ego frame."""

    spec: PerturbationSpec
    target_trajectory_xy: np.ndarray
    route_xy: Optional[np.ndarray]
    actor_xy: Optional[np.ndarray]
    actor_yaw_rad: Optional[np.ndarray]
    actor_velocity_xy: Optional[np.ndarray]
    occupancy_xy: Optional[np.ndarray]
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        target = np.asarray(self.target_trajectory_xy)
        if target.ndim != 2 or target.shape[1] != 2 or target.shape[0] == 0:
            raise ValueError("target_trajectory_xy must have shape (T, 2)")
        if not np.isfinite(target).all():
            raise ValueError("target_trajectory_xy contains non-finite values")
        if self.metadata.get("coordinate_frame") != FRAME:
            raise ValueError("perturbed scene coordinate frame is not explicit")


def _points(value: Optional[np.ndarray], name: str) -> Optional[np.ndarray]:
    if value is None:
        return None
    result = np.asarray(value, dtype=np.float64)
    if result.ndim < 2 or result.shape[-1] != 2:
        raise ValueError("{} must have shape (..., 2)".format(name))
    if not np.isfinite(result).all():
        raise ValueError("{} contains non-finite values".format(name))
    return result.copy()


def _rotate_to_perturbed_frame(points: np.ndarray, delta: EgoPoseDelta) -> np.ndarray:
    """Move source ego coordinates into a displaced forward/right frame."""

    values = np.asarray(points, dtype=np.float64)
    shifted = values - np.asarray(
        [delta.longitudinal_m, delta.lateral_m], dtype=np.float64)
    c = math.cos(delta.yaw_rad)
    s = math.sin(delta.yaw_rad)
    result = np.empty_like(shifted, dtype=np.float64)
    result[..., 0] = c * shifted[..., 0] + s * shifted[..., 1]
    result[..., 1] = -s * shifted[..., 0] + c * shifted[..., 1]
    return result


def _rotate_vector_to_perturbed_frame(vectors: np.ndarray, yaw_rad: float) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    result = np.empty_like(values, dtype=np.float64)
    result[..., 0] = c * values[..., 0] + s * values[..., 1]
    result[..., 1] = -s * values[..., 0] + c * values[..., 1]
    return result


def _smooth_midpoint_trajectory(points: np.ndarray, anchor_index: int,
                                yaw_rad: float) -> np.ndarray:
    # Fit a C1 piecewise cubic through the perturbed midpoint and endpoints.
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("points must have shape (T, 2)")
    index = int(anchor_index)
    if len(values) < 3 or index <= 0 or index >= len(values) - 1:
        return values.copy()

    def hermite(p0, p1, m0, m1, u):
        h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0
        h10 = u ** 3 - 2.0 * u ** 2 + u
        h01 = -2.0 * u ** 3 + 3.0 * u ** 2
        h11 = u ** 3 - u ** 2
        return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

    result = values.copy()
    left_tangent = values[1] - values[0]
    right_tangent = values[-1] - values[-2]
    midpoint_tangent = _rotate_vector_to_perturbed_frame(
        (values[index + 1] - values[index - 1])[None, :], yaw_rad)[0]
    for point_index in range(1, index):
        u = float(point_index) / float(index)
        result[point_index] = hermite(
            values[0], values[index], left_tangent * index,
            midpoint_tangent * index, u)
    segment_length = len(values) - 1 - index
    for point_index in range(index + 1, len(values) - 1):
        u = float(point_index - index) / float(segment_length)
        result[point_index] = hermite(
            values[index], values[-1], midpoint_tangent * segment_length,
            right_tangent * segment_length, u)
    # The original start, perturbed midpoint, and original endpoint are exact
    # interpolation anchors; only interior points are smoothed.
    result[0] = values[0]
    result[index] = values[index]
    result[-1] = values[-1]
    return result


class ChauffeurNetPerturbation:
    """Create bounded geometric recovery states for closed-loop proxy losses.

    The class has no model-forward or optimizer side effects. The returned
    state can be consumed by an evaluator for collision, road, smoothness,
    progress, and endpoint losses.
    """

    def __init__(
        self,
        bounds: PerturbationBounds = PerturbationBounds(),
        coordinate_frame: str = FRAME,
    ) -> None:
        if coordinate_frame != FRAME:
            raise ValueError("only {} is supported".format(FRAME))
        self.bounds = bounds
        self.coordinate_frame = coordinate_frame

    def make_spec(
        self,
        kind: PerturbationKind,
        *,
        longitudinal_m: float = 0.0,
        lateral_m: float = 0.0,
        yaw_rad: float = 0.0,
        sample_id: str,
        anchor_index: Optional[int] = None,
        clip: bool = False,
    ) -> PerturbationSpec:
        try:
            resolved = kind if isinstance(kind, PerturbationKind) else PerturbationKind(str(kind))
        except ValueError as exc:
            raise ValueError("unknown perturbation kind: {}".format(kind)) from exc
        requested = np.asarray([longitudinal_m, lateral_m, yaw_rad], dtype=np.float64)
        if not np.isfinite(requested).all():
            raise ValueError("perturbation values must be finite")
        limits = np.asarray(
            [self.bounds.longitudinal_m, self.bounds.lateral_m, self.bounds.yaw_rad],
            dtype=np.float64)
        outside = np.abs(requested) > limits + _EPS
        if outside.any() and not clip:
            raise ValueError("perturbation exceeds bounds {}: {}".format(
                limits.tolist(), requested.tolist()))
        values = np.clip(requested, -limits, limits) if clip else requested
        return PerturbationSpec(
            kind=resolved,
            delta=EgoPoseDelta(*values.tolist()),
            sample_id=sample_id,
            anchor_index=anchor_index,
            clipped=bool(outside.any()),
        )

    def sample(
        self,
        kind: PerturbationKind,
        rng: np.random.Generator,
        *,
        sample_id: str,
        anchor_index: Optional[int] = None,
    ) -> PerturbationSpec:
        """Sample from a caller-owned deterministic generator; no global RNG."""

        if not isinstance(rng, np.random.Generator):
            raise TypeError("sample requires an explicit numpy.random.Generator")
        resolved = kind if isinstance(kind, PerturbationKind) else PerturbationKind(str(kind))
        if resolved == PerturbationKind.STUDENT_RESIDUAL:
            raise ValueError("student_residual must come from a recorded Student trajectory")
        values = np.zeros(3, dtype=np.float64)
        if resolved in (PerturbationKind.LONGITUDINAL, PerturbationKind.COMBINED_POSE,
                        PerturbationKind.TRAJECTORY_MIDPOINT):
            values[0] = rng.uniform(-self.bounds.longitudinal_m, self.bounds.longitudinal_m)
        if resolved in (PerturbationKind.LATERAL, PerturbationKind.COMBINED_POSE,
                        PerturbationKind.TRAJECTORY_MIDPOINT):
            values[1] = rng.uniform(-self.bounds.lateral_m, self.bounds.lateral_m)
        if resolved in (PerturbationKind.HEADING, PerturbationKind.COMBINED_POSE,
                        PerturbationKind.TRAJECTORY_MIDPOINT):
            values[2] = rng.uniform(-self.bounds.yaw_rad, self.bounds.yaw_rad)
        return self.make_spec(
            resolved,
            longitudinal_m=float(values[0]),
            lateral_m=float(values[1]),
            yaw_rad=float(values[2]),
            sample_id=sample_id,
            anchor_index=anchor_index,
        )

    def inverse_spec(self, spec: PerturbationSpec, *, sample_id: str) -> PerturbationSpec:
        """Return the exact inverse frame transform for round-trip checks."""
        if not isinstance(spec, PerturbationSpec):
            raise TypeError("inverse_spec expects a PerturbationSpec")
        theta = spec.delta.yaw_rad
        c = math.cos(theta)
        s = math.sin(theta)
        dx = spec.delta.longitudinal_m
        dy = spec.delta.lateral_m
        inverse_longitudinal = -(c * dx + s * dy)
        inverse_lateral = -(-s * dx + c * dy)
        return self.make_spec(
            PerturbationKind.COMBINED_POSE,
            longitudinal_m=inverse_longitudinal,
            lateral_m=inverse_lateral,
            yaw_rad=-theta,
            sample_id=sample_id,
            clip=False,
        )

    def student_residual_spec(
        self,
        teacher_trajectory_xy: np.ndarray,
        student_trajectory_xy: np.ndarray,
        *,
        sample_id: str,
        anchor_index: int = 0,
        clip: bool = False,
    ) -> PerturbationSpec:
        """Derive a pose delta from a recorded Student/Teacher trajectory pair."""

        teacher = _points(teacher_trajectory_xy, "teacher_trajectory_xy")
        student = _points(student_trajectory_xy, "student_trajectory_xy")
        if teacher.shape != student.shape:
            raise ValueError("Teacher and Student trajectories must have equal shape")
        if isinstance(anchor_index, bool) or anchor_index < 0 or anchor_index >= len(teacher):
            raise ValueError("anchor_index is outside the trajectory")
        if len(teacher) < 2:
            raise ValueError("student residual requires at least two trajectory points")
        index = int(anchor_index)
        tangent_index = min(index, len(teacher) - 2)
        teacher_vec = teacher[tangent_index + 1] - teacher[tangent_index]
        student_vec = student[tangent_index + 1] - student[tangent_index]
        if np.linalg.norm(teacher_vec) <= _EPS or np.linalg.norm(student_vec) <= _EPS:
            raise ValueError("student residual has an undefined tangent")
        teacher_yaw = math.atan2(float(teacher_vec[1]), float(teacher_vec[0]))
        student_yaw = math.atan2(float(student_vec[1]), float(student_vec[0]))
        yaw = math.atan2(math.sin(student_yaw - teacher_yaw),
                         math.cos(student_yaw - teacher_yaw))
        residual = student[index] - teacher[index]
        return self.make_spec(
            PerturbationKind.STUDENT_RESIDUAL,
            longitudinal_m=float(residual[0]),
            lateral_m=float(residual[1]),
            yaw_rad=float(yaw),
            sample_id=sample_id,
            anchor_index=index,
            clip=clip,
        )

    def apply(
        self,
        spec: PerturbationSpec,
        *,
        teacher_trajectory_xy: np.ndarray,
        route_xy: Optional[np.ndarray] = None,
        actor_xy: Optional[np.ndarray] = None,
        actor_yaw_rad: Optional[np.ndarray] = None,
        actor_velocity_xy: Optional[np.ndarray] = None,
        occupancy_xy: Optional[np.ndarray] = None,
    ) -> PerturbedScene:
        """Transform a geometric scene into the perturbed ego frame.

        Actor trajectories and occupancy point clouds may have arbitrary leading
        dimensions. Velocities rotate but do not translate. Actor headings are
        wrapped to [-pi, pi).
        """

        if not isinstance(spec, PerturbationSpec):
            raise TypeError("apply expects a PerturbationSpec")
        teacher = _points(teacher_trajectory_xy, "teacher_trajectory_xy")
        if spec.anchor_index is not None and spec.anchor_index >= len(teacher):
            raise ValueError("anchor_index is outside teacher trajectory")
        route = _points(route_xy, "route_xy")
        actors = _points(actor_xy, "actor_xy")
        velocities = _points(actor_velocity_xy, "actor_velocity_xy")
        occupancy = _points(occupancy_xy, "occupancy_xy")
        if velocities is not None and actors is not None and velocities.shape != actors.shape:
            raise ValueError("actor_velocity_xy must match actor_xy shape")
        if actor_yaw_rad is not None:
            actor_yaw = np.asarray(actor_yaw_rad, dtype=np.float64)
            if actors is None or actor_yaw.shape != actors.shape[:-1]:
                raise ValueError("actor_yaw_rad must match actor_xy leading shape")
            if not np.isfinite(actor_yaw).all():
                raise ValueError("actor_yaw_rad contains non-finite values")
        else:
            actor_yaw = None
        transformed_actor_yaw = None
        if actor_yaw is not None:
            transformed_actor_yaw = (
                actor_yaw - spec.delta.yaw_rad + math.pi
            ) % (2.0 * math.pi) - math.pi
        transformed_target = _rotate_to_perturbed_frame(teacher, spec.delta)
        smooth_recovery = spec.kind == PerturbationKind.TRAJECTORY_MIDPOINT
        if smooth_recovery:
            transformed_target = _smooth_midpoint_trajectory(
                transformed_target, int(spec.anchor_index), spec.delta.yaw_rad)
        metadata = {
            "coordinate_frame": self.coordinate_frame,
            "perturbation_kind": spec.kind.value,
            "sample_id": spec.sample_id,
            "anchor_index": spec.anchor_index,
            "clipped": spec.clipped,
            "ego_delta": {
                "longitudinal_m": spec.delta.longitudinal_m,
                "lateral_m": spec.delta.lateral_m,
                "yaw_rad": spec.delta.yaw_rad,
            },
            "world_endpoint_preserved": True,
            "smooth_recovery": smooth_recovery,
            "paper_midpoint_anchor": spec.anchor_index if smooth_recovery else None,
            "exact_camera_replay": False,
            "requires_raw_camera_and_tracking_replay_for_exactness": True,
        }
        return PerturbedScene(
            spec=spec,
            target_trajectory_xy=transformed_target.astype(np.float32),
            route_xy=None if route is None else _rotate_to_perturbed_frame(route, spec.delta).astype(np.float32),
            actor_xy=None if actors is None else _rotate_to_perturbed_frame(actors, spec.delta).astype(np.float32),
            actor_yaw_rad=None if transformed_actor_yaw is None else transformed_actor_yaw.astype(np.float32),
            actor_velocity_xy=None if velocities is None else _rotate_vector_to_perturbed_frame(velocities, spec.delta.yaw_rad).astype(np.float32),
            occupancy_xy=None if occupancy is None else _rotate_to_perturbed_frame(occupancy, spec.delta).astype(np.float32),
            metadata=metadata,
        )

    def reject_latent_only_input(self, values: Mapping[str, Any]) -> None:
        """Fail loudly when cached latent query fields are passed as geometry."""

        forbidden = {
            "planner_sdc_track_query",
            "planner_sdc_traj_query",
            "motion_lane_query_pos",
            "planning_attn_256",
            "planner_bev_embed",
        }
        present = sorted(forbidden.intersection(values))
        if present:
            raise ValueError(
                "exact geometric perturbation cannot use latent-only fields: {}".format(
                    ", ".join(present)))


__all__ = [
    "FRAME",
    "PerturbationKind",
    "PerturbationBounds",
    "EgoPoseDelta",
    "PerturbationSpec",
    "PerturbedScene",
    "ChauffeurNetPerturbation",
]
