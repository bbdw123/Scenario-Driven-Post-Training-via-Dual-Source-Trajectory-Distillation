"""Build strict same-frame Teacher v4 inputs from a completed v4 control step.

The builder is an observation-only bridge.  It reads the route and target speed
that the selected v4 control package produced for the current frame, and uses Garage's existing PDM
vehicle and walker forecasts.  It never advances the route planner, changes
vehicle control, or writes to the CARLA world.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from .control_backend.shadow import _current_planner_route, _world_to_ego

COORDINATE_FRAME = "carla_ego_x_forward_y_right"
_TIME_TOLERANCE_SECONDS = 1e-6


@dataclass(frozen=True)
class TeacherV4LiveContext:
    """Four explicit inputs consumed by the registered v4 generator/scorer."""

    privileged_state: Mapping[str, Any]
    route_context: Mapping[str, Any]
    generation_context: Mapping[str, Any]
    scoring_context: Mapping[str, Any]


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError("{} must be finite numeric".format(label))
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be finite numeric".format(label)) from exc
    if not math.isfinite(number):
        raise ValueError("{} must be finite numeric".format(label))
    return number


def _uint32(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2 ** 32:
        raise ValueError("{} must be a uint32 integer".format(label))
    return value


def _actor_state(actor: Any) -> Tuple[float, ...]:
    """Compact read-only state used to detect accidental forecast mutation."""
    location = actor.get_location()
    transform = actor.get_transform()
    extent = actor.bounding_box.extent
    return (
        _finite(location.x, "actor location.x"),
        _finite(location.y, "actor location.y"),
        _finite(location.z, "actor location.z"),
        _finite(transform.rotation.roll, "actor roll"),
        _finite(transform.rotation.pitch, "actor pitch"),
        _finite(transform.rotation.yaw, "actor yaw"),
        _finite(extent.x, "actor extent.x"),
        _finite(extent.y, "actor extent.y"),
        _finite(extent.z, "actor extent.z"),
    )


def _bbox_half_extents(box: Any) -> Tuple[float, float]:
    extent = box.extent
    half_length = _finite(extent.x, "bbox extent.x")
    half_width = _finite(extent.y, "bbox extent.y")
    if min(half_length, half_width) <= 0:
        raise ValueError("actor OBB half extents must be positive")
    return half_length, half_width


def _center_xy(box: Any) -> Tuple[float, float]:
    return (_finite(box.location.x, "forecast location.x"),
            _finite(box.location.y, "forecast location.y"))


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _world_heading_to_ego(world_yaw_degrees: Any, ego_yaw_rad: float) -> float:
    return _wrap_angle(math.radians(_finite(world_yaw_degrees, "bbox world yaw"))
                       - ego_yaw_rad)


def _to_ego_points(
    world_xy: Sequence[Sequence[float]], ego_xy: Tuple[float, float], yaw_rad: float,
) -> list[list[float]]:
    local = _world_to_ego(world_xy, ego_xy, yaw_rad)
    return [[float(point[0]), float(point[1])] for point in local]


def _route_context(agent: Any, ego_xy: Tuple[float, float], yaw_rad: float,
                   horizon_s: float) -> Tuple[Mapping[str, Any], float, float]:
    # Use the planner's current dense route. Garage's remaining_route is a
    # presentation view that may drop a checkpoint and create a sparse jump.
    route = np.asarray(_current_planner_route(agent), dtype=np.float64)
    if route.ndim != 2 or route.shape[0] < 2 or route.shape[1] < 2 or not np.isfinite(route).all():
        raise ValueError("Teacher v4 requires a finite current v4 remaining_route")
    local = _world_to_ego(route[:, :2], ego_xy, yaw_rad)
    centerline = [[0.0, 0.0]]
    for point in local:
        xy = [float(point[0]), float(point[1])]
        if math.hypot(xy[0] - centerline[-1][0], xy[1] - centerline[-1][1]) > 1e-6:
            centerline.append(xy)
    if len(centerline) < 2:
        raise ValueError("Teacher v4 route has no usable centerline segment")

    planner = agent._waypoint_planner
    route_index = planner.route_index
    if isinstance(route_index, bool) or not isinstance(route_index, (int, np.integer)) or route_index < 0:
        raise ValueError("Teacher v4 requires a valid current PDM route index")
    dense_route = np.asarray(planner.route_points, dtype=np.float64)
    if (dense_route.ndim != 2 or dense_route.shape[0] < 2 or dense_route.shape[1] < 2
            or route_index >= dense_route.shape[0] or not np.isfinite(dense_route).all()):
        raise ValueError("Teacher v4 requires a finite PDM dense route for progress")
    segment_lengths = np.linalg.norm(np.diff(dense_route[:, :2], axis=0), axis=1)
    current_route_progress = float(np.sum(segment_lengths[:int(route_index)]))
    if not math.isfinite(current_route_progress):
        raise ValueError("Teacher v4 current route progress is nonfinite")
    first_offset = agent.config.tf_first_checkpoint_distance
    stride = agent.config.points_per_meter
    if (isinstance(first_offset, bool) or not isinstance(first_offset, (int, np.integer))
            or first_offset < 0 or isinstance(stride, bool)
            or not isinstance(stride, (int, np.integer)) or stride <= 0):
        raise ValueError("Teacher v4 requires integer PDM route sampling parameters")
    # route_points is the planner's dense geometry while route_waypoints is
    # the lower-rate map/checkpoint sequence. They are intentionally not
    # required to have the same cardinality. Use every remaining verified map
    # waypoint to obtain a conservative legal corridor for the dense geometry.
    aligned_waypoints = planner.route_waypoints[
        int(route_index) + int(first_offset)::int(stride)
    ]
    if len(aligned_waypoints) == 0:
        raise ValueError("PDM route has no remaining map waypoints")
    lane_widths = [_finite(waypoint.lane_width, "route waypoint lane_width")
                   for waypoint in aligned_waypoints]
    if not lane_widths or min(lane_widths) <= 0:
        raise ValueError("Teacher v4 route requires positive map lane widths")

    try:
        speed_limit = _finite(planner.speed_limits[int(route_index)],
                              "PDM route speed_limit")
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError("PDM planner lacks the current route speed limit") from exc
    ratio = _finite(agent.config.ratio_target_speed_limit,
                    "PDM ratio_target_speed_limit")
    target_speed = min(speed_limit * ratio, 72.0 / 3.6)
    lookahead = int(agent.config.max_lookahead_to_check_for_junction)
    if lookahead <= 0:
        raise ValueError("PDM junction lookahead must be positive")
    upcoming = planner.route_waypoints[int(route_index):int(route_index) + lookahead]
    if any(bool(waypoint.is_junction) for waypoint in upcoming):
        target_speed = min(
            target_speed,
            _finite(agent.config.max_speed_in_junction, "PDM max_speed_in_junction"),
        )
    if target_speed <= 0:
        raise ValueError("Teacher v4 efficiency reference requires positive route target speed")
    expected_progress = target_speed * horizon_s
    return ({
        "centerline_xy": centerline,
        "target_speed_mps": target_speed,
        "coordinate_frame": COORDINATE_FRAME,
        "current_route_progress_m": current_route_progress,
    }, min(lane_widths) / 2.0, expected_progress)


def _traffic_context(agent: Any, horizon_s: float, dt_s: float) -> Mapping[str, Any]:
    times = [round(index * dt_s, 10)
             for index in range(round(horizon_s / dt_s) + 1)]
    planner = agent._waypoint_planner
    index = int(planner.route_index)
    try:
        light = planner.next_traffic_lights[index]
        distance = planner.distances_to_next_traffic_lights[index]
    except (IndexError, TypeError) as exc:
        raise ValueError("PDM planner lacks current traffic-light context") from exc
    if light is None:
        if math.isfinite(float(distance)):
            raise ValueError("PDM planner has finite light distance without a light actor")
        return {
            "relative_timestamps_s": times,
            "signal_states": ["none"] * len(times),
            "stop_line_progress_m": None,
        }

    stop_line = _finite(distance, "distance_to_next_traffic_light")
    if stop_line < 0:
        raise ValueError("PDM next traffic light distance must be nonnegative")
    raw_state = getattr(light.state, "name", None)
    if raw_state is None:
        raw_state = str(light.state).split(".")[-1]
    signal = str(raw_state).lower()
    if signal not in ("green", "yellow", "red"):
        raise ValueError("Teacher v4 cannot score unsupported traffic-light state {}".format(raw_state))
    elapsed = _finite(light.get_elapsed_time(), "traffic-light elapsed phase time")
    if elapsed < 0:
        raise ValueError("traffic-light elapsed phase time must be nonnegative")
    durations = {}
    for phase in ("green", "yellow", "red"):
        method = getattr(light, "get_{}_time".format(phase), None)
        if not callable(method):
            raise ValueError("traffic-light actor lacks {} phase duration".format(phase))
        duration = _finite(method(), "traffic-light {} phase duration".format(phase))
        if duration <= 0:
            raise ValueError("traffic-light phase durations must be positive")
        durations[phase] = duration
    frozen_method = getattr(light, "is_frozen", None)
    frozen = bool(frozen_method()) if callable(frozen_method) else False
    order = {"green": "yellow", "yellow": "red", "red": "green"}
    states = []
    for future_time in times:
        future_state = signal
        phase_elapsed = elapsed + future_time
        if not frozen:
            transitions = 0
            while phase_elapsed + _TIME_TOLERANCE_SECONDS >= durations[future_state]:
                phase_elapsed -= durations[future_state]
                future_state = order[future_state]
                transitions += 1
                if transitions > 6:
                    raise ValueError("traffic-light phase schedule did not converge")
        states.append(future_state)
    return {
        "relative_timestamps_s": times,
        "signal_states": states,
        "stop_line_progress_m": stop_line,
    }


def _actor_predictions(
    agent: Any, ego_xy: Tuple[float, float], yaw_rad: float,
    world_frame: int, horizon_s: float, dt_s: float,
) -> list[Mapping[str, Any]]:
    if int(agent.visualize) != 0:
        raise RuntimeError("Teacher v4 live context requires PDM visualization disabled")
    frame_rate = _finite(agent.config.bicycle_frame_rate, "PDM bicycle_frame_rate")
    if not math.isclose(frame_rate, 20.0, abs_tol=1e-9):
        raise ValueError("Teacher v4 live context requires the pinned 20 Hz PDM forecast")
    future_frames = round(horizon_s * frame_rate)
    sample_stride = round(dt_s * frame_rate)
    if (future_frames <= 0 or sample_stride <= 0
            or not math.isclose(future_frames / frame_rate, horizon_s, abs_tol=1e-9)
            or not math.isclose(sample_stride / frame_rate, dt_s, abs_tol=1e-9)):
        raise ValueError("Teacher v4 horizon/dt must align with the PDM frame rate")
    sample_indices = list(range(sample_stride - 1, future_frames, sample_stride))
    times = [round(index * dt_s, 10) for index in range(len(sample_indices) + 1)]
    if not math.isclose(times[-1], horizon_s, abs_tol=1e-9):
        raise ValueError("Teacher v4 actor forecast does not cover the requested horizon")

    actor_list = agent._world.get_actors()
    ego_location = agent._vehicle.get_location()
    detection_radius = _finite(agent.config.detection_radius, "PDM detection_radius")
    if detection_radius <= 0:
        raise ValueError("PDM detection_radius must be positive")

    vehicles = list(actor_list.filter("*vehicle*"))
    nearby_vehicles = [actor for actor in vehicles if actor.id != agent._vehicle.id
                       and actor.get_location().distance(ego_location) < detection_radius]
    near_lane_change = agent.is_near_lane_change(
        _finite(agent._vehicle.get_velocity().length(), "ego speed"),
        np.asarray(_current_planner_route(agent), dtype=np.float64),
    )
    vehicle_boxes = agent.predict_other_actors_bounding_boxes(
        False, vehicles, ego_location, future_frames, near_lane_change)
    expected_vehicle_ids = {int(actor.id) for actor in nearby_vehicles}
    if set(map(int, vehicle_boxes)) != expected_vehicle_ids:
        raise ValueError("PDM vehicle forecast did not cover every nearby vehicle")

    walker_boxes, walker_ids = agent.forecast_walkers(
        actor_list, ego_location, future_frames)
    nearby_walkers = [actor for actor in actor_list.filter("*walker*")
                      if actor.get_location().distance(ego_location) < detection_radius]
    if len(walker_boxes) != len(walker_ids) or set(map(int, walker_ids)) != {
            int(actor.id) for actor in nearby_walkers}:
        raise ValueError("PDM walker forecast did not cover every nearby walker")
    relevant_actors = [*nearby_vehicles, *nearby_walkers]
    before = {int(actor.id): _actor_state(actor) for actor in relevant_actors}
    actors_by_id = {int(actor.id): actor for actor in relevant_actors}

    predictions = []
    forecast_sets = [("vehicle", vehicle_boxes[int(actor.id)], actor)
                     for actor in nearby_vehicles]
    forecast_sets.extend(("walker", boxes, actors_by_id[int(actor_id)])
                         for boxes, actor_id in zip(walker_boxes, walker_ids))
    for semantic_class, boxes, actor in sorted(forecast_sets, key=lambda item: int(item[2].id)):
        if len(boxes) != future_frames:
            raise ValueError("PDM {} forecast length is incomplete".format(semantic_class))
        selected = [boxes[index] for index in sample_indices]
        world_points = [[actor.get_location().x, actor.get_location().y]]
        world_points.extend([list(_center_xy(box)) for box in selected])
        current_box = actor.bounding_box
        current_transform = actor.get_transform()
        current_heading = (
            _finite(current_transform.rotation.yaw, "actor world yaw")
            + _finite(current_box.rotation.yaw, "actor bbox local yaw")
        )
        half_extents = [_bbox_half_extents(current_box)]
        half_extents.extend(_bbox_half_extents(box) for box in selected)
        headings = [_world_heading_to_ego(current_heading, yaw_rad)]
        headings.extend(
            _world_heading_to_ego(box.rotation.yaw, yaw_rad) for box in selected)
        predictions.append({
            "actor_id": int(actor.id),
            "semantic_class": semantic_class,
            "world_frame": world_frame,
            "positions_xy": _to_ego_points(world_points, ego_xy, yaw_rad),
            "relative_timestamps_s": times,
            "heading_rad": headings,
            "half_length_m": [item[0] for item in half_extents],
            "half_width_m": [item[1] for item in half_extents],
        })

    after = {int(actor.id): _actor_state(actor) for actor in relevant_actors}
    if before != after:
        raise RuntimeError("PDM forecast mutated a live CARLA actor")
    return predictions


def build_teacher_v4_live_context(
    agent: Any,
    *,
    world_frame: int,
    timestamp: float,
    candidate_seed: int,
    horizon_s: float = 3.0,
    dt_s: float = 0.1,
) -> TeacherV4LiveContext:
    """Observe the selected v4 control agent immediately after its current-frame ``run_step``.

    ``candidate_seed`` is mandatory so the global seed registry remains the
    sole source of randomness.  There is deliberately no default or fallback.
    """
    if isinstance(world_frame, bool) or not isinstance(world_frame, int) or world_frame < 0:
        raise ValueError("world_frame must be a nonnegative integer")
    timestamp = _finite(timestamp, "timestamp")
    candidate_seed = _uint32(candidate_seed, "candidate_seed")
    horizon_s = _finite(horizon_s, "horizon_s")
    dt_s = _finite(dt_s, "dt_s")
    if not math.isclose(horizon_s, 3.0, abs_tol=1e-9) or not math.isclose(dt_s, 0.1, abs_tol=1e-9):
        raise ValueError("Teacher v4 live context requires horizon_s=3.0 and dt_s=0.1")
    if not getattr(agent, "initialized", False):
        raise ValueError("Teacher v4 live context requires an initialized v4 control agent")
    for name in ("_vehicle", "_world", "_waypoint_planner", "remaining_route", "target_speed"):
        if not hasattr(agent, name) or getattr(agent, name) is None:
            raise ValueError("Teacher v4 live context requires post-run_step agent.{}".format(name))

    snapshot = agent._world.get_snapshot()
    if int(snapshot.frame) != world_frame:
        raise ValueError("Teacher v4 world snapshot does not match requested world_frame")
    planner = agent._waypoint_planner
    route_index_before = int(planner.route_index)
    route_points_before = np.asarray(planner.route_points).copy()
    remaining_before = np.asarray(agent.remaining_route).copy()

    vehicle = agent._vehicle
    location = vehicle.get_location()
    transform = vehicle.get_transform()
    ego_xy = (_finite(location.x, "ego location.x"), _finite(location.y, "ego location.y"))
    yaw_rad = math.radians(_finite(transform.rotation.yaw, "ego yaw"))
    ego_speed = _finite(vehicle.get_velocity().length(), "ego speed")
    if ego_speed < 0:
        raise ValueError("ego speed must be nonnegative")
    ego_half_length, ego_half_width = _bbox_half_extents(vehicle.bounding_box)

    route_context, legal_half_width, expected_progress = _route_context(
        agent, ego_xy, yaw_rad, horizon_s)
    if legal_half_width <= ego_half_width:
        raise ValueError("route lane is narrower than the ego vehicle")
    traffic = _traffic_context(agent, horizon_s, dt_s)
    actors = _actor_predictions(
        agent, ego_xy, yaw_rad, world_frame, horizon_s, dt_s)

    if (int(planner.route_index) != route_index_before
            or not np.array_equal(np.asarray(planner.route_points), route_points_before)
            or not np.array_equal(np.asarray(agent.remaining_route), remaining_before)):
        raise RuntimeError("Teacher v4 live context mutated PDM route state")

    privileged_state = {
        "timestamp": timestamp,
        "world_frame": world_frame,
        "coordinate_frame": COORDINATE_FRAME,
        "ego_speed_mps": ego_speed,
        "ego_half_length_m": ego_half_length,
        "ego_half_width_m": ego_half_width,
        "pdm_selected_target_speed_mps": _finite(
            agent.target_speed, "PDM selected target_speed"),
    }
    generation_context = {
        "timestamp": timestamp,
        "world_frame": world_frame,
        "coordinate_frame": COORDINATE_FRAME,
        "candidate_seed": candidate_seed,
    }
    scoring_context = {
        "context_complete": True,
        "actor_prediction_complete": True,
        "world_frame": world_frame,
        "timestamp": timestamp,
        "coordinate_frame": COORDINATE_FRAME,
        "actors": actors,
        "ego_half_length_m": ego_half_length,
        "ego_half_width_m": ego_half_width,
        "route": {
            "centerline_xy": route_context["centerline_xy"],
            "legal_half_width_m": legal_half_width,
            "expected_progress_m": expected_progress,
        },
        "traffic": traffic,
    }
    return TeacherV4LiveContext(
        privileged_state=privileged_state,
        route_context=route_context,
        generation_context=generation_context,
        scoring_context=scoring_context,
    )
