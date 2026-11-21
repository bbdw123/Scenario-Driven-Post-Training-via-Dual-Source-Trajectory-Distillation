"""Strict 3-second candidate proxy shaped by the published score dimensions.

This scorer predicts clearance, local kinematics, route progress and immediate
traffic-rule behavior. It never creates official collision events or claims a
competition_v1 result. Unknown world/map/signal context is an error, not safety.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from ..contracts import TeacherProposal, TeacherProposalBatch, TeacherScore, TeacherScoreBatch, TeacherScorerAdapter
from .generator import (
    COORDINATE_FRAME, DEFAULT_CONFIG_PATH, _route_arclength, _sample_route,
    headings_from_xy, load_v4_profile,
)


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


def _xy(value: Any, label: str) -> Tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("{} must be an XY pair".format(label))
    return _finite(value[0], label + ".x"), _finite(value[1], label + ".y")


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("{} must be an explicit sequence".format(label))
    return value


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("{} must be an explicit mapping".format(label))
    return value


def _required(mapping: Mapping[str, Any], key: str, label: str) -> Any:
    if key not in mapping:
        raise ValueError("{} missing required {}".format(label, key))
    return mapping[key]


def _section(parent: Mapping[str, Any], name: str, expected: Sequence[str]) -> Mapping[str, Any]:
    value = _mapping(_required(parent, name, "v4 scorer config"), name)
    if set(value) != set(expected):
        raise ValueError("v4 scorer {} requires exactly {}".format(name, sorted(expected)))
    return value


@dataclass(frozen=True)
class V4ScorerConfig:
    """One immutable, validated set of proxy parameters, never official rules."""

    horizon_s: float
    minimum_samples: int
    maximum_sample_interval_s: float
    full_safety_clearance_m: float
    maximum_heading_error_rad: float
    speed_displacement_absolute_tolerance_m: float
    speed_displacement_relative_tolerance: float
    comfort_mean_filter_radius: int
    comfort_penalty_per_exceedance_ratio: float
    comfort_thresholds: Tuple[float, float, float, float, float]
    speed_thresholds_mps: Tuple[float, float]
    speed_scores: Tuple[float, float]
    aggregate_weights: Tuple[float, float, float]
    efficiency_exponent: float
    schema_version: str = "teacher_v4_proxy_scorer_v2"
    namespace: str = "teacher_candidate_proxy_v4"
    version: str = "2"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "V4ScorerConfig":
        """Parse only the v4 `scorer` section of canonical teacher.yaml."""
        expected = {"schema_version", "namespace", "version", "temporal",
                    "geometry", "comfort", "compliance", "aggregate"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ValueError("v4 scorer config requires exactly {}".format(sorted(expected)))
        temporal = _section(value, "temporal", (
            "horizon_s", "minimum_samples", "maximum_sample_interval_s"))
        geometry = _section(value, "geometry", (
            "full_safety_clearance_m", "maximum_heading_error_rad",
            "speed_displacement_absolute_tolerance_m",
            "speed_displacement_relative_tolerance"))
        comfort = _section(value, "comfort", (
            "mean_filter_radius", "penalty_per_exceedance_ratio", "thresholds"))
        thresholds = _section(comfort, "thresholds", (
            "longitudinal_acceleration_mps2", "longitudinal_jerk_mps3",
            "lateral_acceleration_mps2", "lateral_jerk_mps3", "yaw_rate_radps"))
        compliance = _section(value, "compliance", ("speed_thresholds_mps", "speed_scores"))
        aggregate = _section(value, "aggregate", (
            "safety_weight", "comfort_weight", "compliance_weight", "efficiency_exponent"))
        minimum_samples = temporal["minimum_samples"]
        radius = comfort["mean_filter_radius"]
        if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int):
            raise ValueError("v4 scorer minimum_samples must be integer")
        if isinstance(radius, bool) or not isinstance(radius, int):
            raise ValueError("v4 scorer mean_filter_radius must be integer")
        speed_limits = _sequence(compliance["speed_thresholds_mps"], "speed_thresholds_mps")
        speed_scores = _sequence(compliance["speed_scores"], "speed_scores")
        if len(speed_limits) != 2 or len(speed_scores) != 2:
            raise ValueError("v4 scorer requires two speed thresholds and scores")
        config = cls(
            horizon_s=_finite(temporal["horizon_s"], "horizon_s"),
            minimum_samples=minimum_samples,
            maximum_sample_interval_s=_finite(temporal["maximum_sample_interval_s"], "maximum_sample_interval_s"),
            full_safety_clearance_m=_finite(geometry["full_safety_clearance_m"], "full_safety_clearance_m"),
            maximum_heading_error_rad=_finite(geometry["maximum_heading_error_rad"], "maximum_heading_error_rad"),
            speed_displacement_absolute_tolerance_m=_finite(geometry["speed_displacement_absolute_tolerance_m"], "speed_displacement_absolute_tolerance_m"),
            speed_displacement_relative_tolerance=_finite(geometry["speed_displacement_relative_tolerance"], "speed_displacement_relative_tolerance"),
            comfort_mean_filter_radius=radius,
            comfort_penalty_per_exceedance_ratio=_finite(comfort["penalty_per_exceedance_ratio"], "comfort penalty"),
            comfort_thresholds=tuple(_finite(thresholds[key], key) for key in (
                "longitudinal_acceleration_mps2", "longitudinal_jerk_mps3",
                "lateral_acceleration_mps2", "lateral_jerk_mps3", "yaw_rate_radps")),
            speed_thresholds_mps=tuple(_finite(item, "speed threshold") for item in speed_limits),
            speed_scores=tuple(_finite(item, "speed score") for item in speed_scores),
            aggregate_weights=tuple(_finite(aggregate[key], key) for key in (
                "safety_weight", "comfort_weight", "compliance_weight")),
            efficiency_exponent=_finite(aggregate["efficiency_exponent"], "efficiency_exponent"),
            schema_version=value["schema_version"], namespace=value["namespace"],
            version=value["version"],
        )
        config.validate()
        return config

    @classmethod
    def load_yaml(cls, path: Optional[Path] = None) -> "V4ScorerConfig":
        source = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        return cls.from_mapping(load_v4_profile(source)["scorer"])

    def validate(self) -> None:
        if (self.namespace != "teacher_candidate_proxy_v4" or
                (self.schema_version, self.version) not in (
                    ("teacher_v4_proxy_scorer_v2", "2"),
                    ("teacher_v4_proxy_scorer_v3", "3"),
                    ("teacher_v4_proxy_scorer_v4", "4"))):
            raise ValueError("v4 scorer identity must remain proxy namespace/version 2, 3 or 4")
        if (not math.isclose(self.horizon_s, 3.0, abs_tol=1e-9) or
                not 0 < self.maximum_sample_interval_s <= 0.1 or
                isinstance(self.minimum_samples, bool) or not isinstance(self.minimum_samples, int) or
                self.minimum_samples < math.ceil(self.horizon_s / self.maximum_sample_interval_s) + 1):
            raise ValueError("v4 scorer requires a dense complete 3 s horizon")
        if any(not math.isfinite(value) or value <= 0 for value in (
                self.full_safety_clearance_m, self.maximum_heading_error_rad,
                self.speed_displacement_absolute_tolerance_m,
                self.speed_displacement_relative_tolerance, *self.comfort_thresholds,
                *self.speed_thresholds_mps, self.efficiency_exponent)):
            raise ValueError("v4 scorer thresholds must be finite positive")
        if (self.maximum_heading_error_rad > math.pi or
                self.speed_displacement_relative_tolerance >= 1 or
                isinstance(self.comfort_mean_filter_radius, bool) or
                not isinstance(self.comfort_mean_filter_radius, int) or
                self.comfort_mean_filter_radius < 0 or
                not math.isfinite(self.comfort_penalty_per_exceedance_ratio) or
                self.comfort_penalty_per_exceedance_ratio < 0):
            raise ValueError("v4 scorer geometry/comfort parameters are invalid")
        if (self.speed_thresholds_mps[0] >= self.speed_thresholds_mps[1] or
                not all(0 <= value <= 100 for value in self.speed_scores) or
                self.speed_scores[0] < self.speed_scores[1]):
            raise ValueError("v4 scorer compliance speed thresholds/scores are invalid")
        if (not all(math.isfinite(value) and value >= 0 for value in self.aggregate_weights) or
                not math.isclose(sum(self.aggregate_weights), 1.0, abs_tol=1e-9)):
            raise ValueError("v4 scorer aggregate weights must be nonnegative and sum to one")


@dataclass(frozen=True)
class _Actor:
    actor_id: int
    semantic_class: str
    positions: Sequence[Tuple[float, float]]
    times: Sequence[float]
    headings: Sequence[float]
    half_lengths: Sequence[float]
    half_widths: Sequence[float]


@dataclass(frozen=True)
class _Context:
    world_frame: int
    timestamp: float
    route: Sequence[Tuple[float, float]]
    legal_half_width_m: float
    expected_progress_m: float
    ego_half_length_m: float
    ego_half_width_m: float
    actors: Sequence[_Actor]
    signal_states: Sequence[str]
    stop_line_progress_m: Any


def _read_context(proposals: TeacherProposalBatch, state: Mapping[str, Any], scenario: Mapping[str, Any], config: V4ScorerConfig) -> _Context:
    if _required(scenario, "context_complete", "scenario_context") is not True:
        raise ValueError("v4 scorer requires context_complete=True")
    if _required(scenario, "actor_prediction_complete", "scenario_context") is not True:
        raise ValueError("v4 scorer requires complete aligned actor predictions")
    frame = _required(scenario, "world_frame", "scenario_context")
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ValueError("v4 world_frame must be a nonnegative integer")
    if _required(state, "world_frame", "privileged_state") != frame:
        raise ValueError("v4 privileged world_frame differs from scenario")
    timestamp = _finite(_required(scenario, "timestamp", "scenario_context"), "scenario timestamp")
    if not math.isclose(timestamp, _finite(proposals.timestamp, "batch timestamp"), abs_tol=1e-6):
        raise ValueError("v4 batch timestamp differs from scenario")
    if not math.isclose(timestamp, _finite(_required(state, "timestamp", "privileged_state"), "state timestamp"), abs_tol=1e-6):
        raise ValueError("v4 privileged timestamp differs from scenario")
    for name, source in (("scenario", scenario), ("privileged", state)):
        if _required(source, "coordinate_frame", name) != COORDINATE_FRAME:
            raise ValueError("v4 {} coordinate frame mismatch".format(name))
    route_data = _mapping(_required(scenario, "route", "scenario_context"), "route")
    route_points = tuple(_xy(p, "route.centerline_xy") for p in _sequence(_required(route_data, "centerline_xy", "route"), "route.centerline_xy"))
    if len(route_points) < 2 or math.hypot(*route_points[0]) > 1e-3:
        raise ValueError("v4 route centerline must start at ego origin and have two points")
    legal_width = _finite(_required(route_data, "legal_half_width_m", "route"), "route legal_half_width_m")
    expected_progress = _finite(_required(route_data, "expected_progress_m", "route"), "route expected_progress_m")
    ego_half_length = _finite(
        _required(scenario, "ego_half_length_m", "scenario_context"),
        "ego half length",
    )
    ego_half_width = _finite(
        _required(scenario, "ego_half_width_m", "scenario_context"),
        "ego half width",
    )
    if min(legal_width, expected_progress, ego_half_length, ego_half_width) <= 0:
        raise ValueError("v4 route/ego geometry must be positive")
    if legal_width <= ego_half_width:
        raise ValueError("v4 route must have positive lateral legal clearance")
    traffic = _mapping(_required(scenario, "traffic", "scenario_context"), "traffic")
    signal_times = tuple(
        _finite(value, "traffic relative_timestamps_s")
        for value in _sequence(
            _required(traffic, "relative_timestamps_s", "traffic"),
            "traffic relative_timestamps_s",
        )
    )
    signals = tuple(
        str(value) for value in _sequence(
            _required(traffic, "signal_states", "traffic"), "traffic signal_states")
    )
    if (len(signal_times) != len(signals) or len(signals) < config.minimum_samples
            or abs(signal_times[0]) > 1e-6
            or abs(signal_times[-1] - config.horizon_s) > 1e-6
            or any(not 0 < after - before <= config.maximum_sample_interval_s + 1e-6
                   for before, after in zip(signal_times, signal_times[1:]))
            or any(signal not in ("none", "green", "yellow", "red")
                   for signal in signals)):
        raise ValueError("v4 traffic signal timeline must cover 0..3 s at >=10 Hz")
    stop_line = _required(traffic, "stop_line_progress_m", "traffic")
    if stop_line is not None:
        stop_line = _finite(stop_line, "traffic stop_line_progress_m")
        if stop_line < 0:
            raise ValueError("v4 stop line progress must be nonnegative")
    has_signal = any(signal != "none" for signal in signals)
    if has_signal and stop_line is None:
        raise ValueError("v4 active signal requires stop-line geometry")
    if not has_signal and stop_line is not None:
        raise ValueError("v4 stop-line geometry requires an explicit signal")
    actors = []
    for index, item in enumerate(_sequence(_required(scenario, "actors", "scenario_context"), "actors")):
        actor = _mapping(item, "actor {}".format(index))
        if _required(actor, "world_frame", "actor") != frame:
            raise ValueError("v4 actor prediction world_frame mismatch")
        actor_id = _required(actor, "actor_id", "actor")
        if isinstance(actor_id, bool) or not isinstance(actor_id, int) or actor_id < 0:
            raise ValueError("v4 actor_id must be a nonnegative integer")
        semantic_class = _required(actor, "semantic_class", "actor")
        if not isinstance(semantic_class, str) or not semantic_class:
            raise ValueError("v4 actor semantic_class must be nonempty")
        positions = tuple(_xy(p, "actor.positions_xy") for p in _sequence(_required(actor, "positions_xy", "actor"), "actor.positions_xy"))
        actor_times = tuple(_finite(t, "actor.relative_timestamps_s") for t in _sequence(_required(actor, "relative_timestamps_s", "actor"), "actor.relative_timestamps_s"))
        headings = tuple(_finite(value, "actor.heading_rad") for value in _sequence(
            _required(actor, "heading_rad", "actor"), "actor.heading_rad"))
        half_lengths = tuple(_finite(value, "actor.half_length_m") for value in _sequence(
            _required(actor, "half_length_m", "actor"), "actor.half_length_m"))
        half_widths = tuple(_finite(value, "actor.half_width_m") for value in _sequence(
            _required(actor, "half_width_m", "actor"), "actor.half_width_m"))
        if any(value <= 0 for value in (*half_lengths, *half_widths)):
            raise ValueError("v4 actor half extents must be positive")
        actors.append(_Actor(
            actor_id, semantic_class, positions, actor_times, headings,
            half_lengths, half_widths,
        ))
    if len({actor.actor_id for actor in actors}) != len(actors):
        raise ValueError("v4 actor IDs must be unique")
    return _Context(
        frame, timestamp, route_points, legal_width, expected_progress,
        ego_half_length, ego_half_width, tuple(actors), signals, stop_line,
    )


def _project(
    point: Tuple[float, float], route: Sequence[Tuple[float, float]],
    *, max_progress_m: Optional[float] = None,
    min_progress_m: float = 0.0,
) -> Tuple[float, float]:
    """Project to a physically reachable part of the route when bounded.

    A PDM route may revisit the same XY hundreds of metres later. Scoring
    callers must supply a bound derived from travelled or verified route
    arclength; unbounded mode is retained only to replay immutable v2 scores.
    """
    if (not math.isfinite(min_progress_m) or min_progress_m < 0 or
            (max_progress_m is not None and
             (not math.isfinite(max_progress_m) or max_progress_m < min_progress_m))):
        raise ValueError("route projection bounds must be finite ordered arclength")
    best_distance = float("inf")
    best_progress = 0.0
    cumulative = 0.0
    for start, end in zip(route, route[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        span_sq = dx * dx + dy * dy
        if span_sq <= 1e-12:
            continue
        span = math.sqrt(span_sq)
        lower = max(0.0, (min_progress_m - cumulative) / span)
        upper = 1.0 if max_progress_m is None else min(1.0, (max_progress_m - cumulative) / span)
        if lower > upper + 1e-9:
            cumulative += span
            continue
        fraction = max(lower, min(upper, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / span_sq))
        distance = math.hypot(point[0] - start[0] - fraction * dx, point[1] - start[1] - fraction * dy)
        if distance < best_distance:
            best_distance = distance
            best_progress = cumulative + fraction * span
        cumulative += span
    if not math.isfinite(best_distance):
        raise ValueError("v4 route has no nonzero segment")
    return best_progress, best_distance


def _physical_path_lengths(points: Sequence[Tuple[float, float]]) -> List[float]:
    lengths = [0.0]
    for start, end in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(
            end[0] - start[0], end[1] - start[1]))
    return lengths


def _body_lateral_extent(
    point: Tuple[float, float], heading: float,
    half_length: float, half_width: float,
    route: Sequence[Tuple[float, float]],
) -> float:
    """Maximum lateral body reach around the closest route segment."""
    best_distance = float("inf")
    best_tangent = None
    for start, end in zip(route, route[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        span_sq = dx * dx + dy * dy
        if span_sq <= 1e-12:
            continue
        fraction = max(0.0, min(1.0, (
            (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
        ) / span_sq))
        residual = (point[0] - start[0] - fraction * dx,
                    point[1] - start[1] - fraction * dy)
        distance = math.hypot(*residual)
        if distance < best_distance:
            span = math.sqrt(span_sq)
            best_distance = distance
            best_tangent = (dx / span, dy / span)
    if best_tangent is None:
        raise ValueError("v4 route has no nonzero segment")
    route_normal = (-best_tangent[1], best_tangent[0])
    forward, right = _obb_axes(heading)
    footprint = (
        half_length * abs(forward[0] * route_normal[0]
                          + forward[1] * route_normal[1])
        + half_width * abs(right[0] * route_normal[0]
                           + right[1] * route_normal[1])
    )
    return best_distance + footprint


def _validate_proposal(proposal: TeacherProposal, context: _Context, config: V4ScorerConfig) -> Tuple[List[float], List[Tuple[float, float]], List[float], List[float]]:
    if not proposal.valid:
        raise ValueError("v4 scorer received proposal marked invalid")
    if proposal.timestamp is None or not math.isclose(_finite(proposal.timestamp, "proposal timestamp"), context.timestamp, abs_tol=1e-6):
        raise ValueError("v4 proposal timestamp mismatch")
    meta = _mapping(proposal.metadata, "proposal metadata")
    if _required(meta, "world_frame", "proposal metadata") != context.world_frame:
        raise ValueError("v4 proposal world_frame mismatch")
    if _required(meta, "coordinate_frame", "proposal metadata") != COORDINATE_FRAME:
        raise ValueError("v4 proposal coordinate frame mismatch")
    times = [_finite(value, "relative_timestamps_s") for value in _sequence(_required(meta, "relative_timestamps_s", "proposal metadata"), "relative_timestamps_s")]
    points = [_xy(value, "proposal.trajectory") for value in _sequence(proposal.trajectory, "proposal.trajectory")]
    speeds = [_finite(value, "proposal.speed_profile") for value in _sequence(proposal.speed_profile, "proposal.speed_profile")]
    headings = [_finite(value, "proposal.heading_rad") for value in _sequence(_required(meta, "heading_rad", "proposal metadata"), "proposal.heading_rad")]
    if len(times) != len(points) or len(times) != len(speeds) or len(times) != len(headings) or len(times) < config.minimum_samples:
        raise ValueError("v4 scorer requires aligned dense time/XY/speed/heading samples")
    if abs(times[0]) > 1e-6 or abs(times[-1] - config.horizon_s) > 1e-6:
        raise ValueError("v4 proposal must cover the full 0..3 s horizon")
    if any(not 0 < after - before <= config.maximum_sample_interval_s + 1e-6 for before, after in zip(times, times[1:])):
        raise ValueError("v4 proposal must use strictly increasing >=10 Hz timestamps")
    if len(context.signal_states) != len(times):
        raise ValueError("v4 signal and proposal timelines differ")
    if any(speed < 0 for speed in speeds):
        raise ValueError("v4 proposal speed must be nonnegative")
    if math.hypot(*points[0]) > 1e-3:
        raise ValueError("v4 proposal must start at ego origin")
    # Piecewise-linear UniAD plans have velocity jumps at sparse 0.5 s knots.
    # Their central arclength derivative is mathematically correct at sampled
    # times, while trapezoidal integration across a kink is not exact. Require
    # the declared derivative itself to match the stored polyline. Teacher
    # generator speeds integrate along the supplied route arclength.
    student_arclength_source = (
        proposal.source == "uniad_single_mode_plan"
        and meta.get("native_uniad_plan") is True
        and meta.get("resampling") == "piecewise_linear"
        and meta.get("speed_source") == "predicted_polyline_arclength"
        and meta.get("generator_version") == "uniad_plan_adapter_v1"
    )
    if student_arclength_source:
        arc = [0.0]
        for a, b in zip(points, points[1:]):
            arc.append(arc[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        derived = [(arc[1] - arc[0]) / (times[1] - times[0])]
        derived.extend((arc[index + 1] - arc[index - 1]) /
                       (times[index + 1] - times[index - 1])
                       for index in range(1, len(times) - 1))
        derived.append((arc[-1] - arc[-2]) / (times[-1] - times[-2]))
        if any(abs(speed - expected) > 1e-5 + 1e-5 * abs(expected)
               for speed, expected in zip(speeds, derived)):
            raise ValueError("UniAD declared arclength derivative differs from its trajectory")
    elif proposal.source == "teacher_v4_multimodal":
        if (meta.get("trajectory_origin") != "project_generated_v4"
                or meta.get("generator_version") != "1"):
            raise ValueError("v4 generator proposal provenance is invalid")
        # The generator integrates speed along the supplied route polyline.
        # Across a corner, the endpoint chord is shorter than the traveled
        # arclength; validate the exact route sample and progress instead.
        progress = [_finite(value, "route_progress_m") for value in _sequence(
            _required(meta, "route_progress_m", "proposal metadata"),
            "route_progress_m")]
        if len(progress) != len(times) or abs(progress[0]) > 1e-6:
            raise ValueError("v4 route progress must align with proposal samples")
        route_points, route_s = _route_arclength(context.route)
        for index, (distance, point) in enumerate(zip(progress, points)):
            if distance < -1e-6 or distance > route_s[-1] + 1e-6:
                raise ValueError("v4 route progress exceeds supplied route")
            expected_xy, _ = _sample_route(route_points, route_s, distance)
            if math.hypot(point[0] - expected_xy[0], point[1] - expected_xy[1]) > 1e-5:
                raise ValueError("v4 trajectory differs from route arclength sample")
            if index:
                expected_step = ((speeds[index - 1] + speeds[index])
                                 * (times[index] - times[index - 1]) / 2.0)
                if abs(progress[index] - progress[index - 1] - expected_step) > 1e-5:
                    raise ValueError("v4 trajectory/speed route arclength inconsistency")
    else:
        for index, (a, b) in enumerate(zip(points, points[1:])):
            observed = math.hypot(b[0] - a[0], b[1] - a[1])
            expected = (speeds[index] + speeds[index + 1]) * (times[index + 1] - times[index]) / 2.0
            if abs(observed - expected) > max(config.speed_displacement_absolute_tolerance_m, expected * config.speed_displacement_relative_tolerance):
                raise ValueError("v4 trajectory/speed geometry inconsistency")
    derived_headings = headings_from_xy(points, headings[0])
    for index, (declared, derived) in enumerate(zip(headings, derived_headings)):
        if speeds[index] > 0.5 and abs((declared - derived + math.pi) % (2 * math.pi) - math.pi) > config.maximum_heading_error_rad:
            raise ValueError("v4 declared heading is inconsistent with dense XY")
    for actor in context.actors:
        if any(len(values) != len(times) for values in (
                actor.positions, actor.times, actor.headings,
                actor.half_lengths, actor.half_widths)):
            raise ValueError("v4 actor geometry is not time-aligned")
        if any(not math.isclose(expected, actual, abs_tol=1e-6) for expected, actual in zip(times, actor.times)):
            raise ValueError("v4 actor prediction timestamps are not aligned")
    return times, points, speeds, derived_headings


def _obb_axes(heading: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    forward = (math.cos(heading), math.sin(heading))
    right = (-forward[1], forward[0])
    return forward, right


def _obb_corners(
    center: Tuple[float, float], heading: float,
    half_length: float, half_width: float,
) -> Tuple[Tuple[float, float], ...]:
    forward, right = _obb_axes(heading)
    return tuple((
        center[0] + longitudinal * half_length * forward[0]
        + lateral * half_width * right[0],
        center[1] + longitudinal * half_length * forward[1]
        + lateral * half_width * right[1],
    ) for longitudinal, lateral in ((1, 1), (1, -1), (-1, -1), (-1, 1)))


def _point_segment_distance(
    point: Tuple[float, float], start: Tuple[float, float], end: Tuple[float, float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    squared = dx * dx + dy * dy
    if squared <= 1e-15:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    ratio = max(0.0, min(1.0, (
        (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
    ) / squared))
    return math.hypot(point[0] - start[0] - ratio * dx,
                      point[1] - start[1] - ratio * dy)


def _signed_obb_clearance(
    first_center: Tuple[float, float], first_heading: float,
    first_half_length: float, first_half_width: float,
    second_center: Tuple[float, float], second_heading: float,
    second_half_length: float, second_half_width: float,
) -> float:
    """Exact positive rectangle distance; negative SAT penetration on overlap."""
    first_axes = _obb_axes(first_heading)
    second_axes = _obb_axes(second_heading)
    delta = (second_center[0] - first_center[0],
             second_center[1] - first_center[1])
    gaps = []
    for axis in (*first_axes, *second_axes):
        first_radius = (
            first_half_length * abs(axis[0] * first_axes[0][0] + axis[1] * first_axes[0][1])
            + first_half_width * abs(axis[0] * first_axes[1][0] + axis[1] * first_axes[1][1])
        )
        second_radius = (
            second_half_length * abs(axis[0] * second_axes[0][0] + axis[1] * second_axes[0][1])
            + second_half_width * abs(axis[0] * second_axes[1][0] + axis[1] * second_axes[1][1])
        )
        gaps.append(abs(delta[0] * axis[0] + delta[1] * axis[1])
                    - first_radius - second_radius)
    if max(gaps) <= 0:
        return max(gaps)

    first = _obb_corners(
        first_center, first_heading, first_half_length, first_half_width)
    second = _obb_corners(
        second_center, second_heading, second_half_length, second_half_width)
    first_edges = tuple(zip(first, (*first[1:], first[0])))
    second_edges = tuple(zip(second, (*second[1:], second[0])))
    return min(
        *(_point_segment_distance(point, *edge)
          for point in first for edge in second_edges),
        *(_point_segment_distance(point, *edge)
          for point in second for edge in first_edges),
    )


def _clearance(
    times: Sequence[float], points: Sequence[Tuple[float, float]],
    headings: Sequence[float], actors: Sequence[_Actor],
    ego_half_length: float, ego_half_width: float,
) -> Tuple[float, Mapping[str, Any]]:
    if not actors:
        return float("inf"), {
            "geometry": "time_aligned_oriented_box_2d",
            "minimum_signed_clearance_m": None,
            "blocking_actor_id": None,
            "blocking_actor_semantic_class": None,
            "blocking_relative_time_s": None,
            "first_overlap_relative_time_s": None,
        }
    minimum = float("inf")
    blocker = None
    first_overlap_time = None
    for actor in actors:
        for index, (time_s, point, heading) in enumerate(zip(times, points, headings)):
            clearance = _signed_obb_clearance(
                point, heading, ego_half_length, ego_half_width,
                actor.positions[index], actor.headings[index],
                actor.half_lengths[index], actor.half_widths[index],
            )
            if clearance <= 0 and (first_overlap_time is None or time_s < first_overlap_time):
                first_overlap_time = time_s
            if clearance < minimum:
                minimum = clearance
                blocker = (actor.actor_id, actor.semantic_class, time_s)
    assert blocker is not None
    return minimum, {
        "geometry": "time_aligned_oriented_box_2d",
        "minimum_signed_clearance_m": minimum,
        "blocking_actor_id": blocker[0],
        "blocking_actor_semantic_class": blocker[1],
        "blocking_relative_time_s": blocker[2],
        "first_overlap_relative_time_s": first_overlap_time,
    }


def _mean_filter(values: Sequence[float], radius: int = 2) -> List[float]:
    return [sum(values[max(0, index - radius):min(len(values), index + radius + 1)]) /
            len(values[max(0, index - radius):min(len(values), index + radius + 1)])
            for index in range(len(values))]


def _comfort(times: Sequence[float], speeds: Sequence[float], headings: Sequence[float], config: V4ScorerConfig) -> float:
    # Thresholds follow the published comfort dimension; this is a 3 s proxy.
    vx = [speed * math.cos(yaw) for speed, yaw in zip(speeds, headings)]
    vy = [speed * math.sin(yaw) for speed, yaw in zip(speeds, headings)]
    longitudinal, lateral, yaw_rate = [], [], []
    for index in range(1, len(times)):
        dt = times[index] - times[index - 1]
        ax, ay = (vx[index] - vx[index - 1]) / dt, (vy[index] - vy[index - 1]) / dt
        yaw = headings[index]
        longitudinal.append(ax * math.cos(yaw) + ay * math.sin(yaw))
        lateral.append(-ax * math.sin(yaw) + ay * math.cos(yaw))
        delta_yaw = (yaw - headings[index - 1] + math.pi) % (2 * math.pi) - math.pi
        yaw_rate.append(delta_yaw / dt)
    longitudinal, lateral = _mean_filter(longitudinal, config.comfort_mean_filter_radius), _mean_filter(lateral, config.comfort_mean_filter_radius)
    longitudinal_jerk = [(longitudinal[i] - longitudinal[i - 1]) / (times[i + 1] - times[i]) for i in range(1, len(longitudinal))]
    lateral_jerk = [(lateral[i] - lateral[i - 1]) / (times[i + 1] - times[i]) for i in range(1, len(lateral))]
    checks = tuple(zip((longitudinal, longitudinal_jerk, lateral, lateral_jerk, yaw_rate), config.comfort_thresholds))
    return max(0.0, 100.0 - config.comfort_penalty_per_exceedance_ratio * sum(sum(abs(value) > threshold for value in values) / len(values) for values, threshold in checks))


class TeacherV4Scorer(TeacherScorerAdapter):
    """Strict current-state ranking proxy; never an official episode evaluator."""

    namespace = "teacher_candidate_proxy_v4"
    version = "2"

    def __init__(self, config: Optional[V4ScorerConfig] = None, *, road_geometry=None) -> None:
        self.config = config if config is not None else V4ScorerConfig.load_yaml()
        if not isinstance(self.config, V4ScorerConfig):
            raise ValueError("v4 scorer requires V4ScorerConfig")
        self.config.validate()
        self.road_geometry = road_geometry
        if road_geometry is not None:
            self.config = replace(self.config, schema_version="teacher_v4_proxy_scorer_v4", version="4")
        elif self.config.version == "3":
            raise ValueError("v3 scoring requires explicit native road geometry")
        self.version = self.config.version

    def reset(self, episode_meta: Mapping[str, Any]) -> None:
        return None

    def score(self, proposal_batch: TeacherProposalBatch, privileged_state: Mapping[str, Any], scenario_context: Mapping[str, Any], *, reject_hard_constraints: bool = True) -> TeacherScoreBatch:
        context = _read_context(proposal_batch, privileged_state, scenario_context, self.config)
        if self.road_geometry is not None:
            self.road_geometry.validate_context(scenario_context)
        elif "road_geometry" in scenario_context:
            raise ValueError("v2 scorer cannot ignore native road geometry")
        if not proposal_batch.proposals:
            raise ValueError("v4 scorer requires at least one candidate")
        ids = [proposal.proposal_id for proposal in proposal_batch.proposals]
        if len(ids) != len(set(ids)):
            raise ValueError("v4 candidate IDs must be unique")
        results = []
        for proposal in proposal_batch.proposals:
            times, points, speeds, headings = _validate_proposal(proposal, context, self.config)
            if self.version == "4":
                if proposal.source == "teacher_v4_multimodal":
                    # Validation proved exact route samples and speed-integrated arclength.
                    progress_bounds = [
                        float(value) for value in proposal.metadata["route_progress_m"]]
                else:
                    progress_bounds = _physical_path_lengths(points)
                projections = [_project(point, context.route,
                                        max_progress_m=bound)
                               for point, bound in zip(points, progress_bounds)]
            else:
                progress_bounds = None
                projections = [_project(point, context.route) for point in points]
            if self.road_geometry is not None:
                # All proposals start from the observed ego orientation. A route
                # tangent or noisy near-zero displacement cannot rotate t=0.
                headings = (0.0,) + tuple(headings[1:])
                first_offroad_time = next((time_s for time_s, point in zip(times, points)
                                           if self.road_geometry.outside((point,))), None)
            else:
                first_offroad_time = next((time_s for time_s, point, heading in
                                           zip(times, points, headings)
                                           if _body_lateral_extent(
                                               point, heading, context.ego_half_length_m,
                                               context.ego_half_width_m, context.route)
                                           > context.legal_half_width_m + 1e-6), None)
            outside = first_offroad_time is not None
            violations = ["predicted_offroad"] if outside else []
            clearance, diagnostic = _clearance(
                times, points, headings, context.actors,
                context.ego_half_length_m, context.ego_half_width_m,
            )
            if clearance <= 0:
                violations.append("predicted_actor_overlap")
            first_red_crossing_time = None
            if context.stop_line_progress_m is not None:
                first_red_crossing_time = next((
                    time_s for index, (time_s, signal, point, heading) in enumerate(
                        zip(times, context.signal_states, points, headings))
                    if signal == "red" and _project((
                        point[0] + context.ego_half_length_m * math.cos(heading),
                        point[1] + context.ego_half_length_m * math.sin(heading),
                    ), context.route, **({
                        "min_progress_m": max(0.0, projections[index][0] - context.ego_half_length_m),
                        "max_progress_m": progress_bounds[index] + context.ego_half_length_m,
                    } if progress_bounds is not None else {}))[0]
                    > context.stop_line_progress_m + 1e-6), None)
            if first_red_crossing_time is not None:
                violations.append("predicted_red_light_crossing")
            safety = min(100.0, max(0.0, clearance / self.config.full_safety_clearance_m * 100.0))
            if outside:
                safety = 0.0
            comfort = _comfort(times, speeds, headings, self.config)
            progress = max(0.0, (
                progress_bounds[-1] if self.version == "4" and
                proposal.source == "teacher_v4_multimodal"
                else projections[-1][0] - projections[0][0]))
            efficiency = min(100.0, progress / context.expected_progress_m * 100.0)
            max_speed = max(speeds)
            compliance = (self.config.speed_scores[1] if max_speed > self.config.speed_thresholds_mps[1]
                          else self.config.speed_scores[0] if max_speed > self.config.speed_thresholds_mps[0]
                          else 100.0)
            if "predicted_red_light_crossing" in violations:
                compliance = 0.0
            weights = self.config.aggregate_weights
            total = round((weights[0] * safety + weights[1] * comfort + weights[2] * compliance)
                          * (efficiency / 100.0) ** self.config.efficiency_exponent, 2)
            components = {"safety": safety, "comfort": comfort, "compliance": compliance, "efficiency": efficiency}
            diagnostic = dict(
                diagnostic, hard_constraint_violations=violations,
                first_offroad_relative_time_s=first_offroad_time,
                first_red_crossing_relative_time_s=first_red_crossing_time,
                unfiltered_total_score=total, score_policy="shared_components_v1")
            rejected = reject_hard_constraints and bool(violations)
            results.append(TeacherScore(
                proposal.proposal_id, None if rejected else total, components,
                not rejected, violations[0] if rejected else None,
                self.namespace, self.version, diagnostics=diagnostic))
        return TeacherScoreBatch(results, self.namespace, self.version)
