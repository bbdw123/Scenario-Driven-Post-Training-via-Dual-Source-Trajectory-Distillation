"""Canonical same-frame scorer inputs shared by Teacher and Student.

The proposal-inclusive input hashes are separate from this common context hash.
"""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from typing import Any, Mapping, Optional

from .contracts import strict_json_mapping

SCORE_CONTEXT_SCHEMA_VERSION = "teacher_score_context_v1"


def _frame(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("{} must be a nonnegative integer".format(label))
    return value


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError("{} must be finite numeric".format(label))
    return float(value)


def _pairs(value: Any, label: str, count: int) -> None:
    if not isinstance(value, list) or len(value) != count:
        raise ValueError("{} must have {} XY pairs".format(label, count))
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("{} requires XY pairs".format(label))
        _finite(pair[0], label + ".x")
        _finite(pair[1], label + ".y")


def _timeline(value: Any, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) < 31:
        raise ValueError("{} requires a complete horizon".format(label))
    times = [_finite(item, label) for item in value]
    if (abs(times[0]) > 1e-6 or abs(times[-1] - 3.0) > 1e-6
            or any(not 0 < end - start <= 0.100001
                   for start, end in zip(times, times[1:]))):
        raise ValueError("{} must cover 0..3 s at >=10 Hz".format(label))
    return times


def _validate_inputs(state: Mapping[str, Any], scenario: Mapping[str, Any],
                     frame: int, elapsed: float) -> None:
    for label, source in (("privileged_state", state), ("scenario_context", scenario)):
        if _frame(source.get("world_frame"), label + ".world_frame") != frame:
            raise ValueError("{} world frame mismatch".format(label))
        if not math.isclose(_finite(source.get("timestamp"), label + ".timestamp"),
                            elapsed, abs_tol=1e-6):
            raise ValueError("{} timestamp mismatch".format(label))
    coordinate = state.get("coordinate_frame")
    if not isinstance(coordinate, str) or not coordinate or scenario.get("coordinate_frame") != coordinate:
        raise ValueError("scorer coordinate frame mismatch")
    if scenario.get("context_complete") is not True or scenario.get("actor_prediction_complete") is not True:
        raise ValueError("scorer context and actor forecast must be complete")
    if _finite(state.get("ego_speed_mps"), "ego speed") < 0:
        raise ValueError("ego speed must be nonnegative")
    for name in ("ego_half_length_m", "ego_half_width_m"):
        if _finite(scenario.get(name), name) <= 0:
            raise ValueError("{} must be positive".format(name))
    route = scenario.get("route")
    if not isinstance(route, Mapping):
        raise ValueError("scorer route is required")
    points = route.get("centerline_xy")
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("route centerline must have at least two points")
    _pairs(points, "route.centerline_xy", len(points))
    if math.hypot(*points[0]) > 1e-3:
        raise ValueError("route centerline must start at ego origin")
    for name in ("legal_half_width_m", "expected_progress_m"):
        if _finite(route.get(name), "route." + name) <= 0:
            raise ValueError("route {} must be positive".format(name))
    traffic = scenario.get("traffic")
    if not isinstance(traffic, Mapping):
        raise ValueError("traffic horizon is required")
    times = _timeline(traffic.get("relative_timestamps_s"), "traffic timeline")
    signals = traffic.get("signal_states")
    if (not isinstance(signals, list) or len(signals) != len(times)
            or any(signal not in ("none", "green", "yellow", "red") for signal in signals)):
        raise ValueError("traffic signal states must align with horizon")
    if "stop_line_progress_m" not in traffic:
        raise ValueError("traffic stop-line geometry must be explicit")
    stop_line = traffic["stop_line_progress_m"]
    if stop_line is not None and _finite(stop_line, "traffic stop line") < 0:
        raise ValueError("traffic stop line must be nonnegative")
    if any(signal != "none" for signal in signals) != (stop_line is not None):
        raise ValueError("traffic signal and stop line disagree")
    actors = scenario.get("actors")
    if not isinstance(actors, list):
        raise ValueError("actor forecast must be an explicit list")
    actor_ids = set()
    for actor in actors:
        if not isinstance(actor, Mapping):
            raise ValueError("forecast actor must be a mapping")
        actor_id = _frame(actor.get("actor_id"), "forecast actor ID")
        if actor_id in actor_ids:
            raise ValueError("forecast actor IDs must be unique")
        actor_ids.add(actor_id)
        if _frame(actor.get("world_frame"), "forecast actor frame") != frame:
            raise ValueError("forecast actor world frame mismatch")
        if not isinstance(actor.get("semantic_class"), str) or not actor["semantic_class"]:
            raise ValueError("forecast actor semantic class is required")
        actor_times = _timeline(actor.get("relative_timestamps_s"), "actor timeline")
        if len(actor_times) != len(times) or any(abs(a - b) > 1e-6 for a, b in zip(actor_times, times)):
            raise ValueError("actor forecast and traffic timelines disagree")
        _pairs(actor.get("positions_xy"), "actor.positions_xy", len(times))
        for name in ("heading_rad", "half_length_m", "half_width_m"):
            values = actor.get(name)
            if not isinstance(values, list) or len(values) != len(times):
                raise ValueError("actor {} must align with horizon".format(name))
            for value in values:
                number = _finite(value, "actor." + name)
                if name != "heading_rad" and number <= 0:
                    raise ValueError("actor {} must be positive".format(name))


def canonical_score_context(privileged_state: Mapping[str, Any],
                            scenario_context: Mapping[str, Any], *,
                            world_frame: int, timestamp: float) -> dict[str, Any]:
    """Snapshot the exact scorer inputs, including forecast/route/signal horizon."""
    frame = _frame(world_frame, "score context world frame")
    elapsed = _finite(timestamp, "score context timestamp")
    state = strict_json_mapping(privileged_state, label="privileged scorer state")
    scenario = strict_json_mapping(scenario_context, label="scorer scenario context")
    _validate_inputs(state, scenario, frame, elapsed)
    _reject_scored_trajectory(state)
    _reject_scored_trajectory(scenario)
    return {
        "schema_version": SCORE_CONTEXT_SCHEMA_VERSION,
        "world_frame": frame,
        "carla_elapsed_seconds": elapsed,
        "privileged_state": state,
        "scenario_context": scenario,
    }


def _reject_scored_trajectory(value: Any) -> None:
    """Common context cannot embed any candidate or Student scored plan."""
    forbidden = {"trajectory", "candidate_trajectories", "proposal_trajectory",
                 "student_trajectory", "proposals", "speed_profile"}
    if isinstance(value, Mapping):
        overlap = forbidden.intersection(value)
        if overlap:
            raise ValueError("scorer context contains scored trajectory field: {}".format(
                sorted(overlap)[0]))
        for child in value.values():
            _reject_scored_trajectory(child)
    elif isinstance(value, list):
        for child in value:
            _reject_scored_trajectory(child)


def _encoded(snapshot: Mapping[str, Any]) -> bytes:
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def score_context_sha256(snapshot: Mapping[str, Any]) -> str:
    """Hash insertion-order-independent, lossless UTF-8 canonical JSON bytes."""
    return hashlib.sha256(_encoded(verify_score_context(snapshot))).hexdigest()


def verify_score_context(snapshot: Mapping[str, Any],
                         digest: Optional[str] = None, *,
                         world_frame: Optional[int] = None,
                         timestamp: Optional[float] = None) -> dict[str, Any]:
    """Reject altered, unsupported, incomplete, or wrong-frame score context."""
    normalized = strict_json_mapping(snapshot, label="scoring context snapshot")
    if set(normalized) != {"schema_version", "world_frame", "carla_elapsed_seconds",
                           "privileged_state", "scenario_context"}:
        raise ValueError("score context snapshot keys differ from schema")
    if normalized["schema_version"] != SCORE_CONTEXT_SCHEMA_VERSION:
        raise ValueError("unsupported score context snapshot schema")
    frame = _frame(normalized["world_frame"], "snapshot world frame")
    elapsed = _finite(normalized["carla_elapsed_seconds"], "snapshot timestamp")
    if world_frame is not None and frame != _frame(world_frame, "observed world frame"):
        raise ValueError("score context world frame differs from observation")
    if timestamp is not None and not math.isclose(elapsed, _finite(timestamp, "observed timestamp"),
                                                   abs_tol=1e-6):
        raise ValueError("score context timestamp differs from observation")
    state = normalized["privileged_state"]
    scenario = normalized["scenario_context"]
    if not isinstance(state, Mapping) or not isinstance(scenario, Mapping):
        raise ValueError("score context requires both scorer input mappings")
    _validate_inputs(state, scenario, frame, elapsed)
    _reject_scored_trajectory(normalized)
    if digest is not None:
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("score context digest must be lowercase SHA-256")
        if hashlib.sha256(_encoded(normalized)).hexdigest() != digest:
            raise ValueError("score context snapshot SHA-256 mismatch")
    return dict(normalized)
