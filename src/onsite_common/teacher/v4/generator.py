"""Deterministic, genuinely distinct 3-second Teacher candidate geometry.

These are project-generated longitudinal branches around route/speed intent,
not a native control trajectory; it is a versioned training target. The simulator remains
under student or standalone Teacher control; this generator has no world access.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..contracts import TeacherPolicyAdapter, TeacherProposal, TeacherProposalBatch

COORDINATE_FRAME = "carla_ego_x_forward_y_right"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[4] / "protocol/configs/teacher.yaml"
_CONFIG_KEYS = frozenset({
    "schema_version", "candidate_count", "horizon_s", "dt_s",
    "max_acceleration_mps2", "max_deceleration_mps2",
    "minimum_trajectory_separation_m", "policies",
})
_POLICY_KEYS = frozenset({
    "name", "target_speed_scale", "target_speed_increment_mps",
    "acceleration_mps2", "deceleration_mps2",
})


def load_v4_profile(path: Path) -> Mapping[str, Any]:
    """Read the v4 section from the single canonical Teacher config."""
    import yaml

    source = Path(path)
    with source.open(encoding="utf-8") as stream:
        teacher = yaml.safe_load(stream)
    if (not isinstance(teacher, Mapping)
            or set(teacher) != {"schema_version", "selection", "profiles"}
            or teacher["schema_version"] != "onsite_teacher_v2"):
        raise ValueError("teacher.yaml requires schema_version, selection and profiles")
    profiles = teacher["profiles"]
    if not isinstance(profiles, Mapping) or "teacher_v4_multimodal" not in profiles:
        raise ValueError("teacher.yaml lacks teacher_v4_multimodal profile")
    profile = profiles["teacher_v4_multimodal"]
    if (not isinstance(profile, Mapping)
            or set(profile) != {"schema_version", "planning", "generator", "scorer"}
            or profile["schema_version"] != "teacher_v4_profile_v1"):
        raise ValueError("teacher v4 profile requires planning, generator and scorer sections")
    return profile


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError("{} must be finite numeric".format(label))
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be finite numeric".format(label)) from exc
    if not math.isfinite(numeric):
        raise ValueError("{} must be finite numeric".format(label))
    return numeric


@dataclass(frozen=True)
class V4PolicyConfig:
    name: str
    target_speed_scale: float
    target_speed_increment_mps: float
    acceleration_mps2: float
    deceleration_mps2: float


@dataclass(frozen=True)
class V4GeneratorConfig:
    candidate_count: int
    horizon_s: float
    dt_s: float
    max_acceleration_mps2: float
    max_deceleration_mps2: float
    minimum_trajectory_separation_m: float
    policies: Tuple[V4PolicyConfig, ...]
    schema_version: str = "teacher_v4_generator_v1"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "V4GeneratorConfig":
        """Validate a complete reusable config; unknown/missing fields fail."""
        if not isinstance(value, Mapping) or set(value) != _CONFIG_KEYS:
            raise ValueError("v4 config requires exactly {}".format(sorted(_CONFIG_KEYS)))
        if value["schema_version"] != "teacher_v4_generator_v1":
            raise ValueError("unsupported v4 generator schema_version")
        count = value["candidate_count"]
        if isinstance(count, bool) or not isinstance(count, int) or not 6 <= count <= 12:
            raise ValueError("v4 candidate_count must be an integer in 6..12")
        horizon = _finite(value["horizon_s"], "horizon_s")
        dt = _finite(value["dt_s"], "dt_s")
        acceleration_limit = _finite(value["max_acceleration_mps2"], "max_acceleration_mps2")
        deceleration_limit = _finite(value["max_deceleration_mps2"], "max_deceleration_mps2")
        minimum_separation = _finite(value["minimum_trajectory_separation_m"], "minimum_trajectory_separation_m")
        if not math.isclose(horizon, 3.0, abs_tol=1e-9) or not 0 < dt <= 0.1 or min(acceleration_limit, deceleration_limit, minimum_separation) <= 0:
            raise ValueError("v4 requires a 3 s dense horizon and positive dynamics/separation limits")
        steps = round(horizon / dt)
        if steps < 30 or not math.isclose(steps * dt, horizon, abs_tol=1e-9):
            raise ValueError("v4 dt_s must evenly divide the 3 s horizon at >=10 Hz")
        raw_policies = value["policies"]
        if not isinstance(raw_policies, (list, tuple)) or not count <= len(raw_policies) <= 12:
            raise ValueError("v4 config must define candidate_count..12 ordered policies")
        policies = []
        for index, raw in enumerate(raw_policies):
            if not isinstance(raw, Mapping) or set(raw) != _POLICY_KEYS:
                raise ValueError("v4 policy {} requires exactly {}".format(index, sorted(_POLICY_KEYS)))
            name = raw["name"]
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError("v4 policy name must be a stable snake_case ID")
            numbers = {key: _finite(raw[key], "policy {} {}".format(name, key)) for key in _POLICY_KEYS - {"name"}}
            if any(number < 0 for number in numbers.values()) or numbers["deceleration_mps2"] <= 0:
                raise ValueError("v4 policy dynamics/target must be nonnegative with positive braking")
            if numbers["acceleration_mps2"] > acceleration_limit or numbers["deceleration_mps2"] > deceleration_limit:
                raise ValueError("v4 policy exceeds configured dynamics limits")
            policies.append(V4PolicyConfig(name=name, **numbers))
        if len({policy.name for policy in policies}) != len(policies):
            raise ValueError("v4 policy IDs must be unique")
        return cls(
            candidate_count=count, horizon_s=horizon, dt_s=dt,
            max_acceleration_mps2=acceleration_limit,
            max_deceleration_mps2=deceleration_limit,
            minimum_trajectory_separation_m=minimum_separation,
            policies=tuple(policies),
        )

    @classmethod
    def load_yaml(cls, path: Optional[Path] = None) -> "V4GeneratorConfig":
        """Load the single reusable v4 config; callers may pin a copied path."""
        source = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        return cls.from_mapping(load_v4_profile(source)["generator"])

    def validate(self) -> int:
        # Direct dataclass construction must not bypass the same boundary.
        data = {
            "schema_version": self.schema_version, "candidate_count": self.candidate_count,
            "horizon_s": self.horizon_s, "dt_s": self.dt_s,
            "max_acceleration_mps2": self.max_acceleration_mps2,
            "max_deceleration_mps2": self.max_deceleration_mps2,
            "minimum_trajectory_separation_m": self.minimum_trajectory_separation_m,
            "policies": [vars(policy) for policy in self.policies],
        }
        type(self).from_mapping(data)
        return round(self.horizon_s / self.dt_s)


def _route_arclength(centerline_xy: Iterable[Sequence[float]]) -> Tuple[List[Tuple[float, float]], List[float]]:
    points: List[Tuple[float, float]] = []
    for point in centerline_xy:
        if len(point) != 2:
            raise ValueError("v4 centerline point must be XY")
        xy = (_finite(point[0], "centerline.x"), _finite(point[1], "centerline.y"))
        if not points or math.hypot(xy[0] - points[-1][0], xy[1] - points[-1][1]) > 1e-9:
            points.append(xy)
    if len(points) < 2 or math.hypot(*points[0]) > 1e-3:
        raise ValueError("v4 centerline must start at ego origin and contain a segment")
    distances = [0.0]
    for before, after in zip(points, points[1:]):
        distances.append(distances[-1] + math.hypot(after[0] - before[0], after[1] - before[1]))
    return points, distances


def _sample_route(points: Sequence[Tuple[float, float]], distances: Sequence[float], progress_m: float) -> Tuple[List[float], float]:
    if progress_m < -1e-9 or progress_m > distances[-1] + 1e-9:
        raise ValueError("v4 candidate extends beyond the supplied route")
    index = min(bisect_right(distances, progress_m) - 1, len(points) - 2)
    index = max(index, 0)
    span = distances[index + 1] - distances[index]
    ratio = max(0.0, min(1.0, (progress_m - distances[index]) / span))
    start, end = points[index], points[index + 1]
    xy = [start[0] + ratio * (end[0] - start[0]), start[1] + ratio * (end[1] - start[1])]
    heading = math.atan2(end[1] - start[1], end[0] - start[0])
    return xy, heading


def headings_from_xy(points: Sequence[Sequence[float]], initial_heading_rad: float) -> List[float]:
    """Estimate local yaw from dense XY, retaining the last yaw while stopped."""
    headings = []
    last = initial_heading_rad
    for index in range(len(points)):
        before = points[max(0, index - 1)]
        after = points[min(len(points) - 1, index + 1)]
        dx, dy = after[0] - before[0], after[1] - before[1]
        if math.hypot(dx, dy) > 1e-6:
            last = math.atan2(dy, dx)
        headings.append(last)
    return headings


class TeacherV4Generator(TeacherPolicyAdapter):
    """Produce the configured 6..12 short-horizon longitudinal branches."""

    name = "teacher_v4_multimodal"
    version = "1"

    def __init__(self, config: Optional[V4GeneratorConfig] = None) -> None:
        self.config = config if config is not None else V4GeneratorConfig.load_yaml()
        self._steps = self.config.validate()

    def reset(self, episode_meta: Mapping[str, Any]) -> None:
        return None

    def propose(
        self,
        privileged_state: Mapping[str, Any],
        route_context: Mapping[str, Any],
        scenario_context: Mapping[str, Any],
    ) -> TeacherProposalBatch:
        """Generate candidates from explicitly aligned state/route/seed data."""
        for label, source in (("privileged_state", privileged_state),
                              ("route_context", route_context),
                              ("scenario_context", scenario_context)):
            if not isinstance(source, Mapping):
                raise ValueError("v4 {} must be a mapping".format(label))
        required = {
            "privileged_state": (privileged_state, ("timestamp", "world_frame", "coordinate_frame", "ego_speed_mps")),
            "route_context": (route_context, ("centerline_xy", "target_speed_mps", "coordinate_frame")),
            "scenario_context": (scenario_context, ("timestamp", "world_frame", "coordinate_frame", "candidate_seed")),
        }
        for label, (source, keys) in required.items():
            for key in keys:
                if key not in source:
                    raise ValueError("v4 {} missing required {}".format(label, key))
        frames = (privileged_state["world_frame"], scenario_context["world_frame"])
        if frames[0] != frames[1]:
            raise ValueError("v4 world_frame mismatch")
        stamps = (_finite(privileged_state["timestamp"], "state timestamp"),
                  _finite(scenario_context["timestamp"], "scenario timestamp"))
        if not math.isclose(stamps[0], stamps[1], abs_tol=1e-6):
            raise ValueError("v4 timestamp mismatch")
        if any(source["coordinate_frame"] != COORDINATE_FRAME for source in
               (privileged_state, route_context, scenario_context)):
            raise ValueError("v4 requires matching CARLA ego x-forward y-right coordinates")
        return self._generate(
            route_context["centerline_xy"], stamps[0],
            privileged_state["ego_speed_mps"], route_context["target_speed_mps"],
            frames[0], scenario_context["candidate_seed"],
        )

    def _generate(
        self, centerline_xy: Iterable[Sequence[float]], timestamp: float,
        initial_speed_mps: float, target_speed_mps: float,
        world_frame: int, seed: int,
    ) -> TeacherProposalBatch:
        if isinstance(world_frame, bool) or not isinstance(world_frame, int) or world_frame < 0:
            raise ValueError("v4 world_frame must be a nonnegative integer")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("v4 candidate seed must be a nonnegative integer")
        speed0, target = _finite(initial_speed_mps, "initial speed"), _finite(target_speed_mps, "target speed")
        if min(speed0, target) < 0:
            raise ValueError("v4 speeds must be nonnegative")
        points, route_s = _route_arclength(centerline_xy)
        dt = self.config.dt_s
        times = [round(i * dt, 10) for i in range(self._steps + 1)]
        proposals = []
        for policy in self.config.policies[:self.config.candidate_count]:
            desired = max(0.0, target * policy.target_speed_scale + policy.target_speed_increment_mps)
            speeds = [speed0]
            progress = [0.0]
            accelerations = [0.0]
            for _ in range(self._steps):
                current = speeds[-1]
                if desired > current:
                    next_speed = min(desired, current + policy.acceleration_mps2 * dt)
                else:
                    next_speed = max(desired, current - policy.deceleration_mps2 * dt)
                actual_acceleration = (next_speed - current) / dt
                if (not math.isfinite(next_speed) or next_speed < 0 or
                    actual_acceleration > self.config.max_acceleration_mps2 + 1e-9 or
                    actual_acceleration < -self.config.max_deceleration_mps2 - 1e-9):
                    raise ValueError("v4 candidate violates finite longitudinal dynamics")
                speeds.append(next_speed)
                accelerations.append(actual_acceleration)
                progress.append(progress[-1] + (current + next_speed) * dt / 2.0)
            if progress[-1] > route_s[-1] + 1e-6:
                raise ValueError("v4 route is too short for candidate {}".format(policy.name))
            sampled = [_sample_route(points, route_s, distance) for distance in progress]
            xy = [sample[0] for sample in sampled]
            headings = headings_from_xy(xy, sampled[0][1])
            proposals.append(TeacherProposal(
                proposal_id=policy.name, trajectory=xy, speed_profile=speeds,
                source=self.name, timestamp=timestamp,
                metadata={
                    "world_frame": world_frame,
                    "coordinate_frame": COORDINATE_FRAME,
                    "relative_timestamps_s": times,
                    "heading_rad": headings,
                    "acceleration_mps2": accelerations,
                    "route_progress_m": progress,
                    "candidate_seed": seed,
                    "candidate_count": self.config.candidate_count,
                    "generator_version": self.version,
                    "generator_config_schema": self.config.schema_version,
                    "trajectory_origin": "project_generated_v4",
                    "longitudinal_policy": policy.name,
                    "policy_target_speed_mps": desired,
                },
            ))
        if len(proposals) != self.config.candidate_count:
            raise ValueError("v4 produced fewer candidates than configured")
        for index, first in enumerate(proposals):
            for second in proposals[index + 1:]:
                maximum_distance = max(
                    math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))
                    for a, b in zip(first.trajectory, second.trajectory)
                )
                if maximum_distance < self.config.minimum_trajectory_separation_m:
                    raise ValueError("v4 policies produced duplicate physical trajectories: {} and {}".format(
                        first.proposal_id, second.proposal_id))
        return TeacherProposalBatch(proposals=proposals, timestamp=timestamp, source=self.name)
