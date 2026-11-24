"""Read-only Teacher v4 shadow observation over the pinned Garage AutoPilot.

The v4 route/hazard planner produces six half-second command points. Model-owned
execution applies the original Student controller; this adapter never writes to
the CARLA world or applies an additional Teacher actuator filter.
"""
from __future__ import annotations

import inspect
import math
import os
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np

from .planning import (update_intent, route_trajectory, execution_blocker,
                       initialize_route_info, current_route_signal, route_endpoint_index,
                       _EXECUTION_SPEED_CANDIDATES, bind_teacher_detour_navigation,
                       has_crossing_traffic, crossing_stop_blocker)
from .route_connections import connect_junction_reference
from .motion import (ActorMotionView, install_traffic_observer,
                       _is_competition_yielding_vehicle)
from .forced_motion import install_observer, observed_phase, forecast_model
from ..generator import V4GeneratorConfig
from ...versions import ROOT, resolve_teacher

SAMPLE_TIMES_SECONDS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
_FORECAST_REPLAN_STRIDE = 2
_SIGNAL_CLEARANCE_MAX_STEPS = 200  # Recheck after ten seconds at the native 20 Hz.


@dataclass(frozen=True)
class V4ShadowObservation:
    world_frame: int
    timestamp: float
    control: Mapping[str, float]
    trajectory_xy: Tuple[Tuple[float, float], ...]
    sample_times_seconds: Tuple[float, ...]
    coordinate_frame: str
    teacher_version: str
    controller_input: Mapping[str, Any]
    static_recovery_hold: Optional[Mapping[str, Any]] = None
    planning_diagnostics: Optional[Mapping[str, Any]] = None
    static_detour_active: bool = False
    static_recovery_pending: bool = False
    forced_motion_escape: Optional[Mapping[str, Any]] = None

ROUTE_ADAPTER_VERSION = "teacher_v4_route_adapter_v1"


def _limiter_diagnostics(limiter: Any) -> Any:
    """Record Garage's absent-object distance without changing hazard state.

    Garage can lower a previous scenario cap to the nominal speed even when
    there is no light or stop sign. Its returned object identity is then None
    and its distance is +inf. This is an absent diagnostic, not a numeric
    control target. Real objects and every executable value remain strict.
    """
    if limiter is None:
        return None
    if not isinstance(limiter, (list, tuple)) or len(limiter) != 4:
        raise ValueError("Teacher limiter must have speed, type, id and distance")
    result = list(limiter)
    if not math.isfinite(float(result[0])):
        raise ValueError("Teacher limiter speed must be finite")
    if result[3] is not None:
        distance = float(result[3])
        if distance == math.inf and result[1] is None and result[2] is None:
            result[3] = None
        elif not math.isfinite(distance):
            raise ValueError("Teacher limiter object distance must be finite")
    return result


_STATIC_OBSTACLE_DETECTION_DISTANCE_M = 45.0
_STATIC_OBSTACLE_SPEED_MPS = 0.2
_STATIC_OBSTACLE_MIN_CLEARANCE_M = 2.0
_STATIC_OBSTACLE_SAMPLE_STEP_M = 2.0
_STATIC_OBSTACLE_SAMPLE_COUNT = 8
_STATIC_OBSTACLE_CLEARANCE_HORIZON_SECONDS = 4.0
_STATIC_OBSTACLE_CLEARANCE_STEP_SECONDS = 0.5
_STATIC_OBSTACLE_BODY_MARGIN_M = 0.5
_STATIC_OBSTACLE_RECOVERY_BUFFER_M = 3.0
_STATIC_OBSTACLE_RECOVERY_DECEL_MPS2 = 3.0
_STATIC_OBSTACLE_REACTION_SECONDS = 0.5
_STATIC_OBSTACLE_QUEUE_GAP_M = 8.0
_SLOW_APPROACH_MAX_SPEED_MPS = 2.5
_SLOW_APPROACH_MAX_DISTANCE_M = 20.0
_SLOW_APPROACH_BLOCKER_GAP_M = 10.0


def _lane_type_name(waypoint: Any) -> str:
    value = getattr(waypoint, "lane_type", "")
    return str(getattr(value, "name", value)).lower()


def _is_driving_waypoint(waypoint: Any) -> bool:
    return _lane_type_name(waypoint).endswith("driving")


def _vector_length(vector: Any) -> float:
    if callable(getattr(vector, "length", None)):
        return float(vector.length())
    return math.sqrt(sum(float(getattr(vector, name, 0.0)) ** 2
                        for name in ("x", "y", "z")))


def _is_static_obstacle(actor: Any, ego: Any, stationary_ids: FrozenSet[int]) -> bool:
    if getattr(actor, "id", None) == getattr(ego, "id", None):
        return False
    if _vector_length(actor.get_velocity()) >= _STATIC_OBSTACLE_SPEED_MPS:
        return False
    # A scenario may drive a physics-disabled actor by setting its transform
    # each tick. The physics flag alone does not establish a permanent obstacle.
    control = actor.get_control()
    if bool(getattr(control, "hand_brake", False)):
        return True
    attributes = getattr(actor, "attributes", {})
    role_name = str(attributes.get("role_name", "")).lower()
    return "broken" in role_name or actor.id in stationary_ids


def _body_lateral_projection(actor: Any, normal: np.ndarray) -> Tuple[float, float]:
    """Project the actual bounding box, including its local offset and yaw."""
    transform = actor.get_transform()
    actor_yaw = math.radians(float(transform.rotation.yaw))
    box = actor.bounding_box
    body_yaw = actor_yaw + math.radians(float(box.rotation.yaw))
    forward = np.asarray((math.cos(actor_yaw), math.sin(actor_yaw)))
    left = np.asarray((-forward[1], forward[0]))
    longitudinal = np.asarray((math.cos(body_yaw), math.sin(body_yaw)))
    lateral = np.asarray((-longitudinal[1], longitudinal[0]))
    center = np.asarray(_xyz(actor.get_location())[:2], dtype=np.float64)
    center += float(box.location.x) * forward + float(box.location.y) * left
    support = (float(box.extent.x) * abs(float(longitudinal @ normal))
               + float(box.extent.y) * abs(float(lateral @ normal)))
    return float(center @ normal), support


def _static_obstacle_overlaps_route(agent: Any, actor: Any) -> bool:
    """A projected lane ID is insufficient when the body is on the shoulder."""
    planner = agent._waypoint_planner
    base = np.asarray(planner.original_route_points, dtype=np.float64)
    index = int(planner.get_closest_route_index(
        int(planner.route_index), actor.get_location()))
    tangent = base[min(index + 10, len(base) - 1), :2] - base[max(index - 10, 0), :2]
    length = float(np.linalg.norm(tangent))
    if length <= 1e-8:
        return True  # Defer to the existing road and lane checks.
    tangent /= length
    normal = np.asarray((-tangent[1], tangent[0]))
    center, support = _body_lateral_projection(actor, normal)
    ego_box = agent._vehicle.bounding_box
    local_yaw = math.radians(float(ego_box.rotation.yaw))
    ego_support = (float(ego_box.extent.x) * abs(math.sin(local_yaw))
                   + float(ego_box.extent.y) * abs(math.cos(local_yaw)))
    ego_center = float(base[index, :2] @ normal)
    ego_center += (float(ego_box.location.x) * math.sin(local_yaw)
                   + float(ego_box.location.y) * math.cos(local_yaw))
    return abs(center - ego_center) <= (
        support + ego_support + _STATIC_OBSTACLE_BODY_MARGIN_M)


def _is_parking_waypoint(waypoint: Any) -> bool:
    return _lane_type_name(waypoint).endswith("parking")


def _borrowed_lane_is_usable(original: Any, neighbor: Any, side: str) -> bool:
    if neighbor is None or original.road_id != neighbor.road_id:
        return False
    if int(original.lane_id) * int(neighbor.lane_id) <= 0:
        return False  # Never borrow an opposing lane.
    return (_is_driving_waypoint(neighbor)
            or (side == "right" and _is_parking_waypoint(neighbor)))




def _detour_lane_connections_are_usable(
    planner: Any, first: int, arc: np.ndarray, entry_begin: float,
    before: float, after: float, end: Optional[float], side: str,
) -> bool:
    """Validate native departure and return lanes independently of road paint."""
    for offset, distance in enumerate(arc):
        route_index = first + offset
        if route_index >= len(planner.route_waypoints):
            return False
        original = planner.route_waypoints[route_index]
        if entry_begin <= distance <= before:
            # An unpainted native junction has no lane boundary to cross.
            # The complete body and executable path still face road, actor
            # and signal checks below.
            if bool(getattr(original, "is_junction", False)):
                borrowed = (original.get_left_lane() if side == "left"
                            else original.get_right_lane())
                if not _borrowed_lane_is_usable(original, borrowed, side):
                    return False
                continue
            borrowed = (original.get_left_lane() if side == "left"
                        else original.get_right_lane())
            if not _borrowed_lane_is_usable(original, borrowed, side):
                return False
        if end is not None and after <= distance <= end:
            # No painted lane line exists inside a native junction. The
            # separate full-body road, actor and signal gates still apply.
            if bool(getattr(original, "is_junction", False)):
                continue
            borrowed = (original.get_left_lane() if side == "left"
                        else original.get_right_lane())
            if not _borrowed_lane_is_usable(original, borrowed, side):
                return False
    return True


def _candidate_lane_samples(waypoint: Any) -> list[Any]:
    samples = [waypoint]
    current = waypoint
    for _ in range(_STATIC_OBSTACLE_SAMPLE_COUNT):
        next_waypoints = current.next(_STATIC_OBSTACLE_SAMPLE_STEP_M)
        if not next_waypoints:
            break
        current = next_waypoints[0]
        samples.append(current)
    current = waypoint
    for _ in range(_STATIC_OBSTACLE_SAMPLE_COUNT // 2):
        previous_waypoints = current.previous(_STATIC_OBSTACLE_SAMPLE_STEP_M)
        if not previous_waypoints:
            break
        current = previous_waypoints[0]
        samples.append(current)
    return samples


def _xyz(value: Any) -> Tuple[float, float, float]:
    if isinstance(value, (tuple, list, np.ndarray)):
        if len(value) < 2:
            raise ValueError("point must have at least two coordinates")
        return (
            float(value[0]),
            float(value[1]),
            float(value[2]) if len(value) > 2 else 0.0,
        )
    return (
        float(getattr(value, "x")),
        float(getattr(value, "y")),
        float(getattr(value, "z", 0.0)),
    )


def _distance_xyz(first: Any, second: Any) -> float:
    first_xyz = _xyz(first)
    second_xyz = _xyz(second)
    return math.sqrt(sum(
        (first_xyz[index] - second_xyz[index]) ** 2 for index in range(3)
    ))


def _current_obb_clearance(first: Any, second: Any) -> float:
    """Return exact current-body clearance, failing closed on malformed actors."""
    from ..scorer import _signed_obb_clearance

    try:
        def body(actor: Any):
            box = actor.bounding_box
            transform = actor.get_transform()
            yaw = math.radians(float(transform.rotation.yaw))
            location = np.asarray(_xyz(actor.get_location())[:2])
            offset = np.asarray(_xyz(box.location)[:2])
            cosine, sine = math.cos(yaw), math.sin(yaw)
            center = location + np.asarray((
                cosine * offset[0] - sine * offset[1],
                sine * offset[0] + cosine * offset[1],
            ))
            return center, yaw + math.radians(float(box.rotation.yaw)), box
        first_center, first_yaw, first_box = body(first)
        second_center, second_yaw, second_box = body(second)
        return float(_signed_obb_clearance(
            tuple(first_center), first_yaw,
            float(first_box.extent.x), float(first_box.extent.y),
            tuple(second_center), second_yaw,
            float(second_box.extent.x), float(second_box.extent.y),
        ))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return float("-inf")


def _cooperative_vehicle_can_be_prescreened(ego: Any, actor: Any) -> bool:
    """Allow only a non-overlapping rear four-wheel actor past prefilter.

    The static-lane prefilter runs before a concrete ego detour candidate is
    available. It may therefore use the competition's existing four-wheel
    yielding classification only for a body that is already behind the ego.
    A vehicle ahead or alongside remains a blocker until the candidate-bound
    response model and final full-body execution check can evaluate it. The
    current OBB gate is deliberately first: an overlap is never treated as a
    cooperative yield. Unknown/fixture actors also fail closed because the
    shared classifier cannot establish the competition vehicle contract.
    """
    if not _is_competition_yielding_vehicle(actor):
        return False
    if _current_obb_clearance(ego, actor) < 0.0:
        return False
    try:
        ego_transform = ego.get_transform()
        forward = ego_transform.get_forward_vector()
        delta = actor.get_location() - ego.get_location()
        rear_projection = float(forward.dot(delta))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False
    # The non-overlap check above handles body extent. A negative centre
    # projection is the only additional permission: front and same-position
    # actors must remain in the conservative blocking path.
    return math.isfinite(rear_projection) and rear_projection < 0.0


def _lane_clear_for_static_obstacle(
    lane_waypoint: Any, obstacle: Any, ego: Any, vehicles: Sequence[Any],
    *, check_static_full_segment: bool = False,
    allow_cooperative_yield: bool = False,
    allow_front_queue: bool = False,
) -> bool:
    samples = _candidate_lane_samples(lane_waypoint)
    sample_locations = [sample.transform.location for sample in samples]
    obstacle_location = obstacle.get_location()
    try:
        ego_transform = ego.get_transform()
        ego_forward = ego_transform.get_forward_vector()
        ego_location = ego.get_location()
        obstacle_projection = float(ego_forward.dot(
            obstacle_location - ego_location))
    except (AttributeError, TypeError, ValueError, OverflowError):
        ego_forward = None
        ego_location = None
        obstacle_projection = None
    horizon_steps = int(_STATIC_OBSTACLE_CLEARANCE_HORIZON_SECONDS /
                        _STATIC_OBSTACLE_CLEARANCE_STEP_SECONDS)
    for vehicle in vehicles:
        vehicle_id = getattr(vehicle, "id", None)
        if vehicle_id in (getattr(ego, "id", None), getattr(obstacle, "id", None)):
            continue
        # A moving four-wheel traffic actor follows the same competition
        # response contract as execution/crossing forecasts: leave it to the
        # candidate-bound response and final full-body OBB gate. Bicycles and
        # other two-wheel actors stay in this conservative lane-clear check;
        # their observed motion never receives an assumed yield.
        moving_yielding = (
            _is_competition_yielding_vehicle(vehicle)
            and _vector_length(vehicle.get_velocity()) >= 1.0
        )
        cooperative_yielding = (
            allow_cooperative_yield
            and _cooperative_vehicle_can_be_prescreened(ego, vehicle)
        )
        # A vehicle already beyond the static anchor in the borrowed lane
        # does not occupy the merge gap: the ego can enter behind it. The
        # native execution/OBB gate remains responsible for any later conflict.
        if allow_front_queue and ego_forward is not None:
            try:
                vehicle_projection = float(ego_forward.dot(
                    vehicle.get_location() - ego_location))
                vehicle_box = vehicle.bounding_box
                obstacle_box = obstacle.bounding_box
                body_gap = (
                    math.hypot(float(vehicle_box.extent.x),
                               float(vehicle_box.extent.y))
                    + math.hypot(float(obstacle_box.extent.x),
                                 float(obstacle_box.extent.y))
                    + _STATIC_OBSTACLE_BODY_MARGIN_M)
                if (obstacle_projection is not None
                        and vehicle_projection > obstacle_projection + body_gap
                        and _current_obb_clearance(ego, vehicle) >= 0.0):
                    continue
            except (AttributeError, TypeError, ValueError, OverflowError):
                pass
        location = vehicle.get_location()
        # Road/lane IDs change at junction boundaries. Decide from physical
        # projected occupancy; a vehicle on a connecting road may enter this
        # very same borrowed lane within the forecast horizon.
        location_xyz = _xyz(location)
        velocity_xyz = _xyz(vehicle.get_velocity())
        extent = getattr(getattr(vehicle, "bounding_box", None), "extent", None)
        lane_width = float(getattr(lane_waypoint, "lane_width", 0.0))
        half_lane_width = lane_width / 2.0 if lane_width > 0.0 else 0.0
        clearance = max(
            _STATIC_OBSTACLE_MIN_CLEARANCE_M,
            half_lane_width + float(getattr(extent, "y", 0.0)) + 0.5,
        )
        obstacle_extent = getattr(
            getattr(obstacle, "bounding_box", None), "extent", None)
        immediate_zone = max(
            2.0,
            float(getattr(obstacle_extent, "x", 0.0))
            + float(getattr(extent, "x", 0.0))
            + 1.0,
        )
        for step in range(horizon_steps + 1):
            # Never admit an already overlapping body. A non-overlapping moving
            # four-wheel actor may enter the low-speed placeholder stage during
            # static recovery; the final native execution forecast then applies
            # its full front-channel reaction and OBB/road/signal gates.
            if step == 0 and _current_obb_clearance(ego, vehicle) < 0.0:
                return False
            if step == 0 and cooperative_yielding:
                continue
            # A four-wheel car that follows the competition response contract
            # is allowed to respond to a future ego occupation. Later samples
            # are evaluated by native execution. This also covers a momentary
            # zero-speed observation while the actor is preparing to yield.
            if (moving_yielding or cooperative_yielding) and step > 0:
                continue
            seconds = step * _STATIC_OBSTACLE_CLEARANCE_STEP_SECONDS
            projected = tuple(
                location_xyz[index] + velocity_xyz[index] * seconds
                for index in range(3)
            )
            # A moving lane actor outside the physical crossing zone is
            # handled by the native execution forecast. A stationary actor
            # anywhere along a preemptive borrowed segment blocks the route.
            outside_crossing = (
                _distance_xyz(projected, obstacle_location) > immediate_zone)
            if outside_crossing and (
                    not check_static_full_segment
                    or _vector_length(vehicle.get_velocity())
                       >= _STATIC_OBSTACLE_SPEED_MPS):
                continue
            if min(_distance_xyz(projected, sample_location)
                   for sample_location in sample_locations) < clearance:
                return False
    return True


def _candidate_static_obstacle_lanes(
    agent: Any, obstacle: Any, vehicles: Sequence[Any], *,
    allow_cooperative_yield: bool = False,
    allow_front_queue: bool = False,
    prefer_open_side: bool = False,
    base_waypoint: Any = None,
) -> Tuple[str, ...]:
    # A stopped four-wheel vehicle can be on a connecting road after crossing
    # the ego route. Candidate lanes must then come from the ego's native route
    # waypoint, while the obstacle remains the clearance anchor.
    obstacle_waypoint = (base_waypoint if base_waypoint is not None else
                         agent.world_map.get_waypoint(
                             obstacle.get_location(), project_to_road=True))
    if obstacle_waypoint is None:
        return ()
    choices = []
    for side, lane_waypoint in (
            ("left", obstacle_waypoint.get_left_lane()),
            ("right", obstacle_waypoint.get_right_lane())):
        if not _borrowed_lane_is_usable(obstacle_waypoint, lane_waypoint, side):
            continue
        if not _lane_clear_for_static_obstacle(
                lane_waypoint, obstacle, agent._vehicle, vehicles,
                allow_cooperative_yield=allow_cooperative_yield,
                allow_front_queue=allow_front_queue):
            continue
        open_gap = 0.0
        if prefer_open_side:
            try:
                forward = agent._vehicle.get_transform().get_forward_vector()
                origin = agent._vehicle.get_location()
                gaps = []
                for vehicle in vehicles:
                    if vehicle.id in (agent._vehicle.id, obstacle.id):
                        continue
                    waypoint = agent.world_map.get_waypoint(
                        vehicle.get_location(), project_to_road=True)
                    if (waypoint is None
                            or waypoint.road_id != lane_waypoint.road_id
                            or int(waypoint.lane_id) != int(lane_waypoint.lane_id)):
                        continue
                    projection = float(forward.dot(
                        vehicle.get_location() - origin))
                    if projection > 0.0:
                        gaps.append(projection)
                open_gap = min(gaps) if gaps else float("inf")
            except (AttributeError, TypeError, ValueError, OverflowError):
                open_gap = 0.0
        # For early queue avoidance, prefer the adjacent lane with the larger
        # currently available longitudinal gap. Ties retain right-side order.
        if prefer_open_side:
            choices.append((0 if _is_driving_waypoint(lane_waypoint) else 1,
                            -open_gap, 0 if side == "right" else 1, side))
        else:
            choices.append((0 if _is_driving_waypoint(lane_waypoint) else 1,
                            0 if side == "right" else 1, side))
    choices.sort()
    return tuple(item[-1] for item in choices)


def _detour_actor_bodies_are_clear(
    centers: np.ndarray, headings: np.ndarray, ego_box: Any,
    actor_boxes: Sequence[Any],
) -> bool:
    """Bound all pose/body pairs before the unchanged exact distance test.

    A separating-axis gap lower-bounds rectangle distance. Negative gaps on
    all four axes prove overlap; a gap beyond the reserve proves clearance.
    Ambiguous pairs, including numerical boundaries, retain the exact scorer.
    These are current-candidate bounds, never a cached actor exemption.
    """
    from ..scorer import _signed_obb_clearance

    if not actor_boxes:
        return True
    ego_extents = np.asarray((ego_box.extent.x, ego_box.extent.y))
    actor_extents = np.asarray([
        (box.extent.x, box.extent.y) for _, _, box in actor_boxes
    ])
    delta = np.asarray([center for center, _, _ in actor_boxes])[None, :, :] - centers[:, None, :]
    tolerance = 1e-9
    radius = (math.hypot(*ego_extents) + np.hypot(actor_extents[:, 0], actor_extents[:, 1])
              + _STATIC_OBSTACLE_BODY_MARGIN_M + tolerance)
    # The enclosing circles prove clearance for distant pairs. Compute SAT
    # only for the remaining pairs, still using their original body geometry.
    pose_indices, actor_indices = np.nonzero(np.sum(delta * delta, axis=2) <= radius[None, :] ** 2)
    if len(pose_indices) == 0:
        return True
    ego_angles = headings[pose_indices]
    actor_angles = np.asarray([angle for _, angle, _ in actor_boxes])[actor_indices]
    def axes(angles: np.ndarray) -> np.ndarray:
        cosine = np.asarray([math.cos(angle) for angle in angles])
        sine = np.asarray([math.sin(angle) for angle in angles])
        return np.stack((np.column_stack((cosine, sine)),
                         np.column_stack((-sine, cosine))), axis=1)
    ego_axes, actor_axes = axes(ego_angles), axes(actor_angles)
    near_delta = delta[pose_indices, actor_indices]
    near_extents = actor_extents[actor_indices]
    products = np.abs(np.einsum("pkd,pld->pkl", ego_axes, actor_axes))
    ego_gaps = (
        np.abs(np.einsum("pd,pkd->pk", near_delta, ego_axes))
        - ego_extents[None, :]
        - np.sum(products * near_extents[:, None, :], axis=2)
    )
    actor_gaps = (
        np.abs(np.einsum("pd,pld->pl", near_delta, actor_axes))
        - near_extents
        - np.sum(products * ego_extents[None, :, None], axis=1)
    )
    separation = np.maximum(np.max(ego_gaps, axis=1), np.max(actor_gaps, axis=1))
    if np.any(separation < -tolerance):
        return False
    ambiguous = separation <= _STATIC_OBSTACLE_BODY_MARGIN_M + tolerance
    for pose_index, actor_index in zip(pose_indices[ambiguous], actor_indices[ambiguous]):
        other_center, other_yaw, other_box = actor_boxes[int(actor_index)]
        if _signed_obb_clearance(
                tuple(centers[int(pose_index)]), float(headings[int(pose_index)]),
                ego_box.extent.x, ego_box.extent.y,
                tuple(other_center), other_yaw,
                other_box.extent.x, other_box.extent.y,
        ) < _STATIC_OBSTACLE_BODY_MARGIN_M:
            return False
    return True


def _detour_body_is_clear(
    agent: Any, points: np.ndarray, obstacles: Sequence[Any],
    parking_lane_type: Any = None,
) -> bool:
    """Check every actor OBB and the native road for each swept ego body."""
    from ..scorer import _obb_corners

    ego_box = agent._vehicle.bounding_box
    actor_boxes = []
    for obstacle in obstacles:
        box = obstacle.bounding_box
        transform = obstacle.get_transform()
        yaw = math.radians(float(transform.rotation.yaw))
        center = np.asarray(_xyz(obstacle.get_location())[:2])
        offset = np.asarray(_xyz(box.location)[:2])
        c, s = math.cos(yaw), math.sin(yaw)
        center += np.asarray([[c, -s], [s, c]]) @ offset
        actor_boxes.append((center, yaw + math.radians(float(box.rotation.yaw)), box))
    directions = np.gradient(points[:, :2], axis=0)
    headings = np.arctan2(directions[:, 1], directions[:, 0])
    location_type = type(agent._vehicle.get_location())
    ego_offset = np.asarray(_xyz(ego_box.location)[:2])
    cosine = np.asarray([math.cos(angle) for angle in headings])
    sine = np.asarray([math.sin(angle) for angle in headings])
    centers = points[:, :2] + np.column_stack((
        cosine * ego_offset[0] - sine * ego_offset[1],
        sine * ego_offset[0] + cosine * ego_offset[1],
    ))
    box_headings = headings + math.radians(float(ego_box.rotation.yaw))
    if not _detour_actor_bodies_are_clear(centers, box_headings, ego_box, actor_boxes):
        return False
    for point, center, box_heading in zip(points, centers, box_headings):
        # CARLA float32 lane-boundary queries can return None at a shared
        # boundary. Check projected native lane width with 1 mm tolerance.
        for x, y in (tuple(center), *_obb_corners(
                tuple(center), box_heading, ego_box.extent.x, ego_box.extent.y)):
            location = location_type(x=float(x), y=float(y), z=float(point[2]))
            waypoints = [agent.world_map.get_waypoint(
                location, project_to_road=True)]
            if parking_lane_type is not None:
                waypoints.append(agent.world_map.get_waypoint(
                    location, project_to_road=True,
                    lane_type=parking_lane_type))
            if not any(
                waypoint is not None
                and (_is_driving_waypoint(waypoint)
                     or (parking_lane_type is not None
                         and _is_parking_waypoint(waypoint)))
                and math.hypot(x - waypoint.transform.location.x,
                               y - waypoint.transform.location.y)
                    <= float(waypoint.lane_width) / 2.0 + 1e-3
                and abs(float(waypoint.transform.location.z) - point[2]) <= 2.0
                for waypoint in waypoints
            ):
                return False
    return True


def _static_obstacle_body_span(agent: Any, obstacle: Any) -> float:
    return sum(
        math.hypot(actor.bounding_box.extent.x, actor.bounding_box.extent.y)
        + math.hypot(actor.bounding_box.location.x, actor.bounding_box.location.y)
        for actor in (agent._vehicle, obstacle)
    ) + _STATIC_OBSTACLE_BODY_MARGIN_M


def _static_obstacle_recovery_reserve(agent: Any, obstacle: Any) -> float:
    planner = agent._waypoint_planner
    transition_m = float(agent.config.transition_smoothness_distance) / float(
        planner.points_per_meter)
    if not math.isfinite(transition_m) or transition_m <= 0:
        raise ValueError("Teacher static-obstacle transition must be positive")
    speed = _vector_length(agent._vehicle.get_velocity())
    if not math.isfinite(speed) or speed < 0:
        raise ValueError("Teacher static-obstacle speed must be finite and nonnegative")
    braking_buffer = max(
        _STATIC_OBSTACLE_RECOVERY_BUFFER_M,
        speed * _STATIC_OBSTACLE_REACTION_SECONDS
        + speed ** 2 / (2.0 * _STATIC_OBSTACLE_RECOVERY_DECEL_MPS2),
    )
    return _static_obstacle_body_span(agent, obstacle) + transition_m + braking_buffer


def _queued_obstacles(agent: Any, anchor: Any, anchor_distance: float,
                      vehicles: Sequence[Any]) -> Tuple[Any, ...]:
    """Include only a contiguous stopped queue upstream of a verified anchor."""
    ego = agent._vehicle
    origin = ego.get_location()
    forward = ego.get_transform().get_forward_vector()
    waypoint = agent.world_map.get_waypoint(anchor.get_location(), project_to_road=True)
    candidates = []
    for actor in vehicles:
        if getattr(actor, "id", None) in (getattr(ego, "id", None),
                                          getattr(anchor, "id", None)):
            continue
        if _vector_length(actor.get_velocity()) >= _STATIC_OBSTACLE_SPEED_MPS:
            continue
        distance = float(forward.dot(actor.get_location() - origin))
        if not 0.5 < distance < anchor_distance:
            continue
        actor_waypoint = agent.world_map.get_waypoint(
            actor.get_location(), project_to_road=True)
        if (actor_waypoint is None or waypoint is None
                or actor_waypoint.road_id != waypoint.road_id
                or actor_waypoint.lane_id != waypoint.lane_id
                or not _static_obstacle_overlaps_route(agent, actor)):
            continue
        candidates.append((distance, actor))
    candidates.sort(key=lambda item: item[0], reverse=True)
    chain = [anchor]
    last_distance = anchor_distance
    last_actor = anchor
    for distance, actor in candidates:
        half_lengths = (float(last_actor.bounding_box.extent.x)
                        + float(actor.bounding_box.extent.x))
        if last_distance - distance > half_lengths + _STATIC_OBSTACLE_QUEUE_GAP_M:
            break
        chain.append(actor)
        last_distance, last_actor = distance, actor
    return tuple(chain)


def _laterally_clear_of_obstacle(agent: Any, obstacle: Any) -> bool:
    """Check actual body separation across the original route normal."""
    planner = agent._waypoint_planner
    base = np.asarray(planner.original_route_points, dtype=np.float64)
    ego = agent._vehicle
    index = int(planner.get_closest_route_index(
        int(planner.route_index), obstacle.get_location()))
    tangent = base[min(index + 10, len(base) - 1), :2] - base[max(index - 10, 0), :2]
    length = float(np.linalg.norm(tangent))
    if length <= 1e-8:
        return False
    normal = np.asarray((-tangent[1], tangent[0])) / length

    ego_center, ego_radius = _body_lateral_projection(ego, normal)
    obstacle_center, obstacle_radius = _body_lateral_projection(obstacle, normal)
    return abs(ego_center - obstacle_center) >= (
        ego_radius + obstacle_radius + _STATIC_OBSTACLE_BODY_MARGIN_M)


def _borrowed_lane_body_is_stable(agent: Any) -> bool:
    """Require the complete ego body and heading to settle in the borrowed lane.

    Clearing the obstacle in the original route-normal projection is not enough:
    at a junction the vehicle can be beside the obstacle while still straddling
    two lanes. Keep Teacher control until the body fits inside the native
    adjacent lane and its heading agrees with that lane.
    """
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if corridor is None:
        return True
    try:
        side, first, last = corridor
        planner = agent._waypoint_planner
        current = int(planner.route_index)
        if current > int(last):
            return True
        if current < int(first) or current >= len(planner.route_waypoints):
            return False
        route_wp = planner.route_waypoints[current]
        native_lane = (route_wp.get_left_lane() if side == "left"
                       else route_wp.get_right_lane())
        if not _borrowed_lane_is_usable(route_wp, native_lane, side):
            return False
        lane_yaw = math.radians(
            float(native_lane.transform.rotation.yaw))
        lane_forward = np.asarray((math.cos(lane_yaw), math.sin(lane_yaw)))
        lane_right = np.asarray((-math.sin(lane_yaw), math.cos(lane_yaw)))
        lane_center = np.asarray(
            _xyz(native_lane.transform.location)[:2], dtype=np.float64)
        ego_center, ego_support = _body_lateral_projection(
            agent._vehicle, lane_right)
        lane_half_width = float(native_lane.lane_width) / 2.0
        if not math.isfinite(lane_half_width) or lane_half_width <= 0.0:
            return False
        inside = (abs(ego_center - float(lane_center @ lane_right))
                  + ego_support <= lane_half_width + 0.1)
        ego_yaw = math.radians(
            float(agent._vehicle.get_transform().rotation.yaw))
        ego_forward = np.asarray((math.cos(ego_yaw), math.sin(ego_yaw)))
        heading_ok = float(ego_forward @ lane_forward) >= math.cos(
            math.radians(30.0))
        return bool(inside and heading_ok)
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def _static_obstacle_body_is_clear(agent: Any, obstacle: Any) -> bool:
    """Require obstacle separation and complete native-lane entry."""
    return (_laterally_clear_of_obstacle(agent, obstacle)
            and _borrowed_lane_body_is_stable(agent))


def _shift_static_obstacle_route(
    agent: Any, obstacle: Any, obstacle_index: int, side: str,
    transition_m: float, blockers: Sequence[Any] = (), *,
    prefer_terminal_if_full_return_unavailable: bool = False,
    route_waypoint: Any = None,
    clearance_actors: Sequence[Any] = (),
    lateral_fractions: Sequence[float] = (1.0,),
    _body_checked_entry: bool = False,
    recovery: bool = False,
) -> bool:
    """Build one continuous detour in route arclength across lane-ID changes.

    A missing adjacent waypoint inside a junction must not snap the path back
    into the obstacle. Both ends blend to the canonical route with zero first
    and second derivatives; the full offset spans both vehicle body lengths.
    """
    from agents.navigation.local_planner import RoadOption

    planner = agent._waypoint_planner
    base = np.asarray(planner.original_route_points, dtype=np.float64)
    start = int(planner.route_index)
    distances = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1)
    if len(base) < 3 or not np.isfinite(base).all() or np.any(distances <= 0):
        raise ValueError("Teacher detour requires a finite nondegenerate route")
    arc = np.r_[0.0, np.cumsum(distances)]
    wp = (route_waypoint if route_waypoint is not None else
          agent.world_map.get_waypoint(obstacle.get_location(), project_to_road=True))
    if wp is None:
        return False
    neighbor = wp.get_left_lane() if side == "left" else wp.get_right_lane()
    if not _borrowed_lane_is_usable(wp, neighbor, side):
        return False
    # Use a metre on each side to avoid rotating the lateral offset abruptly
    # at the piecewise-linear dense route's individual waypoint joins.
    indices = np.arange(len(base))
    span = max(1, int(planner.points_per_meter))
    tangent = (base[np.minimum(indices + span, len(base) - 1), :2]
               - base[np.maximum(indices - span, 0), :2])
    lengths = np.linalg.norm(tangent, axis=1)
    if np.any(lengths < 1e-8):
        return False
    tangent /= lengths[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    lane_delta = np.asarray(_xyz(neighbor.transform.location)[:2]) - np.asarray(
        _xyz(wp.transform.location)[:2])
    lateral_offset = float(lane_delta @ normal[obstacle_index])
    # A constant normal offset is only correct when the borrowed lane follows
    # the official route tangent. At a junction the adjacent native lane can
    # continue straight while the official route turns; using the old offset
    # then leaves the ego body with one lane's center and another lane's yaw.
    # Build a native centerline offset for every route sample when CARLA
    # exposes the corresponding adjacent waypoint, and fall back to the
    # verified geometric offset only for missing junction waypoints.
    native_offsets = np.empty((len(base), 2), dtype=np.float64)
    fallback_offsets = lateral_offset * normal
    last_native = None
    for route_index in range(len(base)):
        route_wp = (planner.route_waypoints[route_index]
                    if route_index < len(planner.route_waypoints) else None)
        candidate_lane = None
        if route_wp is not None:
            candidate_lane = (route_wp.get_left_lane() if side == "left"
                              else route_wp.get_right_lane())
        if (_borrowed_lane_is_usable(route_wp, candidate_lane, side)
                if route_wp is not None else False):
            candidate_xy = np.asarray(
                _xyz(candidate_lane.transform.location)[:2], dtype=np.float64)
            raw_offset = candidate_xy - base[route_index, :2]
            tangent_component = float(raw_offset @ tangent[route_index])
            lateral_component = float(raw_offset @ normal[route_index])
            # Test doubles and a few junction projections expose a waypoint
            # at the right lane but at a different longitudinal station. Do
            # not turn that station mismatch into a backwards/forward jump;
            # retain the native point only when it is aligned with this route
            # sample, otherwise keep its verified lateral component.
            if (np.isfinite(raw_offset).all()
                    and abs(tangent_component) <= max(0.05, 0.5 / max(
                        float(planner.points_per_meter), 1.0))
                    and 0.5 <= float(np.linalg.norm(raw_offset)) <= 8.0):
                last_native = raw_offset
            elif (np.isfinite(lateral_component)
                  and 0.5 <= abs(lateral_component) <= 8.0):
                last_native = normal[route_index] * lateral_component
        native_offsets[route_index] = (
            last_native if last_native is not None else fallback_offsets[route_index])
    # The bounding-circle support is conservative for differently oriented
    # bodies; actual oriented-body clearance is checked on the completed path.
    blockers = tuple(blockers) or (obstacle,)
    entry = blockers[-1]
    entry_index = (obstacle_index if len(blockers) == 1 else int(
        planner.get_closest_route_index(start, entry.get_location())))
    before = arc[entry_index] - _static_obstacle_body_span(agent, entry)
    if _body_checked_entry:
        # The two bounding circles can force a short entry into an abrupt
        # turn that pushes ego corners outside the road. Complete the offset
        # before the blocker itself, then let the unchanged full ego/obstacle
        # OBB and road gates prove the complete transition's clearance.
        box = entry.bounding_box
        before = arc[entry_index] - (
            math.hypot(float(box.extent.x), float(box.extent.y))
            + math.hypot(float(box.location.x), float(box.location.y))
            + _STATIC_OBSTACLE_BODY_MARGIN_M)

    def retry_body_checked_entry() -> bool:
        if _body_checked_entry:
            return False
        return _shift_static_obstacle_route(
            agent, obstacle, obstacle_index, side, transition_m, blockers,
            prefer_terminal_if_full_return_unavailable=prefer_terminal_if_full_return_unavailable,
            route_waypoint=route_waypoint, clearance_actors=clearance_actors,
            lateral_fractions=lateral_fractions, _body_checked_entry=True,
            recovery=recovery)

    after = arc[obstacle_index] + _static_obstacle_body_span(agent, obstacle)
    begin = max(arc[start], before - transition_m)
    if before <= begin:
        return retry_body_checked_entry()
    first = max(start, int(np.searchsorted(arc, begin)) - 1)

    def blend(value: np.ndarray, order: int = 3) -> np.ndarray:
        # Symmetric beta CDF; cubic short entries start turning sooner while
        # retaining a continuous tangent. Full body and native execution gates
        # still decide whether the resulting proposal is usable.
        unit = np.clip(value, 0.0, 1.0)
        return sum(
            math.comb(2 * order - 1, term)
            * unit ** term * (1.0 - unit) ** (2 * order - 1 - term)
            for term in range(order, 2 * order)
        )

    def candidate_points(first_index, last_index, entry_factor, fraction,
                         return_factor=1.0):
        # A second obstacle can be revealed during an existing bypass. Its
        # new segment must join the current route at both ends, rather than
        # snapping to original_route_points and crossing nearby traffic.
        original = base[first_index:last_index + 1]
        previous = planner.route_points[first_index:last_index + 1]
        delta = previous[:, :2] - original[:, :2]
        if recovery:
            # Restart the entry at the observed ego, not an unachieved point
            # on a cached curve. The full body/road/marking gates below still
            # validate every new point before the planner can publish it.
            position = np.asarray(_xyz(agent._vehicle.get_location())[:2])
            delta = np.broadcast_to(position - original[0, :2], delta.shape)
        target = (native_offsets[first_index:last_index + 1]
                  * float(fraction))
        entry = entry_factor[:, None]
        returning = np.asarray(return_factor).reshape(-1, 1)
        points = original.copy()
        points[:, :2] += delta + returning * entry * (target - delta)
        return points

    # Prefer the gentlest return that fits the entire native driving surface.
    # A long borrowed-lane offset can run outside the road at a later turn.
    minimum_return = min(transition_m, float(
        agent.config.transition_smoothness_distance) / planner.points_per_meter)
    terminal_borrow = False
    # A moving preemptive flow may advance after this route is built. If the
    # full smooth return cannot fit, do not squeeze an early return into the
    # flow. A terminal borrow still needs the existing same-direction, body,
    # marking, road and obstacle checks below.
    required_return = (transition_m if prefer_terminal_if_full_return_unavailable
                       else minimum_return)
    official_end_index = (getattr(planner, "_onsite_official_route_end_index", None)
                          if prefer_terminal_if_full_return_unavailable else len(base) - 1)
    if (isinstance(official_end_index, bool)
            or not isinstance(official_end_index, (int, np.integer))
            or not 0 <= int(official_end_index) < len(base)):
        raise ValueError("Teacher requires the verified official route end index")
    if start >= int(official_end_index):
        # The planner may enter Garage's preview tail before the evaluator
        # confirms completion. No new borrowed route can end before the
        # verified official endpoint, so leave the current route untouched.
        return False
    official_end_arc = float(arc[int(official_end_index)])
    if after + required_return >= official_end_arc:
        # A short route may finish alongside the obstacle. Hold an adjacent
        # same-direction drivable lane through the endpoint only when there is
        # enough route past the obstacle body and no room for a safe return.
        same_direction = _borrowed_lane_is_usable(wp, neighbor, side)
        box = obstacle.bounding_box
        obstacle_support = (math.hypot(float(box.extent.x), float(box.extent.y))
                            + math.hypot(float(box.location.x), float(box.location.y)))
        obstacle_rear_clear = (official_end_arc - arc[obstacle_index]
                               > obstacle_support + _STATIC_OBSTACLE_BODY_MARGIN_M)
        if not same_direction or not obstacle_rear_clear:
            return False
        terminal_borrow = True
        last = len(base) - 1
        segment_arc = arc[first:last + 1]
        # A full-body road check can reject a nominal quintic lane change
        # where its long vehicle corners briefly cross the outer road edge.
        # Search smooth endpoint-flat curves and a bounded later entry; every
        # candidate must independently pass the unchanged body/road gate.
        latest_begin = min(
            begin + transition_m / 4.0,
            before - 2.0 * _static_obstacle_body_span(agent, obstacle),
        )
        if latest_begin < begin:
            if route_waypoint is None:
                return False
            latest_begin = begin
        parking_lane_type = neighbor.lane_type if _is_parking_waypoint(neighbor) else None
        for entry_begin in ((begin,) if recovery else np.linspace(begin, latest_begin, 13)):
            if not _detour_lane_connections_are_usable(
                    planner, first, segment_arc, entry_begin, before,
                    after, None, side):
                continue
            unit = (segment_arc - entry_begin) / (before - entry_begin)
            for fraction in lateral_fractions:
                for order in ((2, 3, 5, 7, 10) if _body_checked_entry else (3, 5, 7, 10)):
                    factor = blend(unit, order)
                    points = candidate_points(first, last, factor, fraction)
                    if _detour_body_is_clear(
                            agent, points, (*blockers, *clearance_actors),
                            parking_lane_type):
                        break
                else:
                    continue
                break
            else:
                continue
            break
        else:
            return retry_body_checked_entry()
    else:
        parking_lane_type = neighbor.lane_type if _is_parking_waypoint(neighbor) else None
        # A geometric return fits. If its actual road/body check fails, do
        # not turn that safety failure into a terminal-lane exemption. A right
        # parking corridor can end at a junction: its return may start before
        # the conservative circular-body span, but the exact obstacle OBB and
        # entire ego body must still clear on every sampled point.
        advances = (np.linspace(0.0, 0.75 * _static_obstacle_body_span(
            agent, obstacle), 9) if parking_lane_type is not None else (0.0,))
        # The nominal quintic can put a long vehicle corner outside a curved
        # native road. Try a lane-width-delayed entry and one lane-width-longer
        # return, with endpoint-flat profiles. Every candidate keeps the full
        # body, obstacle, marking and return safety gates.
        latest_begin = min(begin + transition_m / 3.0,
                           before - _static_obstacle_body_span(agent, entry) - 2.0)
        lane_width_m = math.ceil(abs(lateral_offset))
        entry_begins = (begin,) if recovery or latest_begin <= begin else tuple(dict.fromkeys((
            begin, min(begin + lane_width_m, latest_begin), latest_begin,
        )))
        return_lengths = tuple(dict.fromkeys((
            math.ceil(transition_m) + lane_width_m,
            *np.linspace(transition_m, minimum_return, 9),
        )))
        found = False
        for entry_begin in entry_begins:
            entry_first = max(start, int(np.searchsorted(arc, entry_begin)) - 1)
            # Lane connectivity depends only on the transition intervals on
            # this side of the route. Each distinct curve still gets a body check.
            lane_connections = {}
            for fraction in lateral_fractions:
                for order in ((2, 3, 5, 7, 10) if _body_checked_entry else (3, 5, 7, 10)):
                    for return_m in return_lengths:
                        for advance in advances:
                            return_start = after - advance
                            end = return_start + return_m
                            if end >= arc[-1]:
                                continue
                            last = min(len(base) - 1, int(np.searchsorted(arc, end)) + 1)
                            segment_arc = arc[entry_first:last + 1]
                            interval = (return_start, end)
                            if interval not in lane_connections:
                                lane_connections[interval] = _detour_lane_connections_are_usable(
                                    planner, entry_first, segment_arc, entry_begin,
                                    before, return_start, end, side)
                            if not lane_connections[interval]:
                                continue
                            factor = blend(
                                (segment_arc - entry_begin) / (before - entry_begin),
                                order,
                            )
                            returning = blend((end - segment_arc) / return_m, order)
                            points = candidate_points(
                                entry_first, last, factor, fraction, returning)
                            if _detour_body_is_clear(
                                    agent, points, (*blockers, *clearance_actors),
                                    parking_lane_type):
                                first = entry_first
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if not found:
            return retry_body_checked_entry()
    signal = _detour_signal(agent, first, last, wp, neighbor, side)
    # Preserve route_np views already obtained by the controller this frame.
    planner.route_points[first:last + 1] = points
    command_out = RoadOption.CHANGELANELEFT if side == "left" else RoadOption.CHANGELANERIGHT
    command_back = RoadOption.CHANGELANERIGHT if side == "left" else RoadOption.CHANGELANELEFT
    commands = planner.commands[first:last + 1]
    commands[segment_arc < before] = command_out
    if not terminal_borrow:
        commands[segment_arc > return_start] = command_back
    planner.rotation_angles = planner.compute_rotation_angles(planner.route_points)
    previous_signal = getattr(agent, "_onsite_detour_signal", None)
    if (previous_signal is not None and start <= previous_signal[1]
            and (signal is None or previous_signal[1] <= signal[1])):
        signal = previous_signal
    agent._onsite_detour_signal = signal
    previous_corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if (previous_corridor is not None and previous_corridor[0] == side
            and start <= previous_corridor[2]):
        # The new route rejoins this still-active bypass; keep its complete
        # navigation/signal corridor instead of dropping the surviving tail.
        first = min(first, previous_corridor[1])
        last = max(last, previous_corridor[2])
    agent._onsite_detour_borrowed_corridor = (side, first, last)
    agent._onsite_detour_end_index = max(
        last, getattr(agent, "_onsite_detour_end_index", last))
    agent._onsite_static_entry_policy = (
        "swept_body_checked" if _body_checked_entry else "conservative_body_span")
    return True


def _detour_signal(agent: Any, first: int, last: int,
                   waypoint: Any, neighbor: Any, side: str) -> Any:
    """Bind the original signal across the finite original and borrowed lanes."""
    if not _borrowed_lane_is_usable(waypoint, neighbor, side):
        return None
    planner = agent._waypoint_planner
    from src.onsite_common.teacher.v4.takeover import SignalStopLine

    for record in planner._onsite_route_signals:
        if not first <= record.index <= last:
            continue
        stop = record.waypoint
        borrowed = stop.get_left_lane() if side == "left" else stop.get_right_lane()
        if not _borrowed_lane_is_usable(stop, borrowed, side):
            raise ValueError("signal detour has no verified borrowed lane at stop line")
        point = np.asarray(record.line.point_xy)
        forward = np.asarray(record.line.forward_xy)
        right = np.array([-forward[1], forward[0]])
        other = np.asarray(_xyz(borrowed.transform.location)[:2])
        lateral = float((other - point) @ right)
        borrowed_yaw = math.radians(float(borrowed.transform.rotation.yaw))
        borrowed_right = np.array([-math.sin(borrowed_yaw), math.cos(borrowed_yaw)])
        borrowed_half = float(borrowed.lane_width) / 2. * abs(float(borrowed_right @ right))
        if borrowed_half <= 0:
            raise ValueError("signal detour requires positive native lane widths")
        gate = SignalStopLine(
            light=record.line.light, point_xy=tuple(point), forward_xy=tuple(forward),
            lateral_min=min(record.line.lateral_min, lateral - borrowed_half),
            lateral_max=max(record.line.lateral_max, lateral + borrowed_half))
        return gate, record.index
    return None


def _detour_entry_signal(agent: Any) -> Any:
    """Return the real signal that constrains a new borrowed-lane entry."""
    signal = getattr(agent, "_onsite_detour_signal", None)
    if signal is None:
        return None
    gate, stop_index = signal
    light = gate.light
    planner = agent._waypoint_planner
    start = int(planner.route_index)
    if start > stop_index:
        return None
    ego = agent._vehicle
    transform = ego.get_transform()
    yaw = math.radians(float(transform.rotation.yaw))
    box = ego.bounding_box
    center = np.asarray(_xyz(transform.location)[:2])
    offset = np.asarray(_xyz(box.location)[:2])
    center += np.array([[math.cos(yaw), -math.sin(yaw)],
                        [math.sin(yaw), math.cos(yaw)]]) @ offset
    base = planner.original_route_points
    # Check the entire current body against the canonical lane. Once borrowing
    # has begun, braking for a new entry-time veto could itself strand the car.
    back = max(0, start - int(math.ceil(box.extent.x * planner.points_per_meter)) - 1)
    nearest = back + int(np.argmin(np.linalg.norm(base[back:stop_index + 1, :2] - center, axis=1)))
    tangent = base[min(nearest + 1, len(base) - 1), :2] - base[max(0, nearest - 1), :2]
    tangent /= np.linalg.norm(tangent)
    lateral = abs(float(np.cross(tangent, center - base[nearest, :2])))
    angle = yaw + math.radians(float(box.rotation.yaw)) - math.atan2(tangent[1], tangent[0])
    radius = box.extent.x * abs(math.sin(angle)) + box.extent.y * abs(math.cos(angle))
    if lateral + radius >= float(planner.route_waypoints[nearest].lane_width) / 2:
        return None
    return light


def _apply_static_obstacle_adaptation(
    agent: Any, route_waypoints: Sequence[Any], vehicles: Sequence[Any],
) -> bool:
    """Plan around a broken vehicle and its contiguous stopped upstream queue.

    A computed route does not prove that the actual ego has entered the
    borrowed lane. Until its body is laterally clear of the nearest blocker,
    request takeover inside the remaining entry reserve. A safe existing route
    may keep propelling; an unavailable route must brake before entry is lost.
    """
    del route_waypoints
    previous_context = getattr(agent, "_onsite_static_recovery_context", None)
    pending_reanchor = bool(getattr(agent, "_onsite_static_reanchor_pending", False))
    agent._onsite_static_recovery_hold = None
    agent._onsite_static_recovery_brake = False
    planner = getattr(agent, "_waypoint_planner", None)
    if planner is None:
        return False
    handled = getattr(agent, "_onsite_static_obstacle_ids", None)
    if handled is None:
        handled = set()
        agent._onsite_static_obstacle_ids = handled
    covered = getattr(agent, "_onsite_static_detour_actor_ids", None)
    if covered is None:
        covered = {}
        agent._onsite_static_detour_actor_ids = covered
    ego = agent._vehicle
    if pending_reanchor and isinstance(previous_context, dict):
        obstacle = getattr(agent, "_world", None)
        obstacle = (None if obstacle is None else
                    obstacle.get_actor(int(previous_context.get("obstacle_id", -1))))
        if obstacle is not None:
            # Restore the official route suffix, then reuse the normal
            # full-body/road/marking gates for one fresh detour. A failure
            # restores every planner field and leaves the safe brake active.
            start = int(getattr(planner, "route_index", 0))
            original_points = planner.route_points.copy()
            original_commands = planner.commands.copy()
            original_angles = planner.rotation_angles.copy()
            saved_attrs = {
                name: (hasattr(agent, name), getattr(agent, name, None))
                for name in ("_onsite_detour_signal",
                             "_onsite_detour_borrowed_corridor",
                             "_onsite_detour_end_index",
                             "_onsite_static_entry_policy")
            }
            try:
                planner.route_points[start:] = planner.original_route_points[start:]
                if hasattr(planner, "commands_orig"):
                    planner.commands[start:] = list(planner.commands_orig[start:])
                planner.rotation_angles = planner.compute_rotation_angles(planner.route_points)
                index = int(planner.get_closest_route_index(start, obstacle.get_location()))
                waypoint = agent.world_map.get_waypoint(
                    obstacle.get_location(), project_to_road=True)
                others = tuple(actor for actor in vehicles
                               if actor.id not in (ego.id, obstacle.id))
                transition = max(
                    float(agent.config.transition_smoothness_distance)
                    / max(float(planner.points_per_meter), 1.0), 4.0)
                blocker_ids = set(previous_context.get("blocker_ids", ()))
                blockers = tuple(actor for actor in vehicles if actor.id in blocker_ids)
                if not blockers:
                    blockers = (obstacle,)
                changed = False
                for side in _candidate_static_obstacle_lanes(
                        agent, obstacle, vehicles, allow_cooperative_yield=True):
                    if _shift_static_obstacle_route(
                            agent, obstacle, index, side, transition, blockers,
                            route_waypoint=waypoint,
                            clearance_actors=tuple(
                                actor for actor in others
                                if not _cooperative_vehicle_can_be_prescreened(
                                    ego, actor)),
                            lateral_fractions=(1.0, .85, .7), recovery=True):
                        changed = True
                        break
                if changed:
                    agent._onsite_static_reanchor_pending = False
                    agent._onsite_static_recovery_pending = False
                    agent._onsite_static_reanchor_count = (
                        getattr(agent, "_onsite_static_reanchor_count", 0) + 1)
                    previous_context["watch_frames"] = 600
                    agent._onsite_static_recovery_hold = {
                        "obstacle_id": int(obstacle.id),
                        "forward_distance_m": 1.0,
                        "recovery_reserve_m": max(1.0, transition),
                    }
                    return True
            except (AttributeError, IndexError, TypeError, ValueError):
                pass
            planner.route_points[:] = original_points
            planner.commands[:] = original_commands
            planner.rotation_angles = original_angles
            for name, (exists, value) in saved_attrs.items():
                if exists:
                    setattr(agent, name, value)
                elif hasattr(agent, name):
                    delattr(agent, name)
            agent._onsite_static_reanchor_pending = False
            agent._onsite_static_recovery_pending = False
            agent._onsite_static_recovery_brake = True
    ego = agent._vehicle
    # Keep a bounded watch after the last validated static detour. The route
    # can leave the original lane before the body is stable on a native
    # surface; dropping recovery state there caused the r6 lane-boundary
    # deadlock to bypass takeover. This watch never authorizes an unvalidated
    # route.
    if isinstance(previous_context, dict):
        remaining = int(previous_context.get("watch_frames", 0)) - 1
        previous_context["watch_frames"] = remaining
        obstacle = getattr(agent, "_world", None)
        obstacle = (None if obstacle is None else
                    obstacle.get_actor(int(previous_context.get("obstacle_id", -1))))
        if obstacle is not None and (pending_reanchor or remaining > 0):
            try:
                distance = float(ego.get_transform().get_forward_vector().dot(
                    obstacle.get_location() - ego.get_location()))
                reserve = _static_obstacle_recovery_reserve(agent, obstacle)
            except (AttributeError, TypeError, ValueError):
                distance, reserve = 1.0, 1.0
            if pending_reanchor:
                distance = max(1.0, min(abs(distance), reserve))
            elif (0.5 < distance <= reserve
                  and not _static_obstacle_body_is_clear(agent, obstacle)):
                agent._onsite_static_recovery_hold = {
                    "obstacle_id": int(obstacle.id),
                    "forward_distance_m": distance,
                    "recovery_reserve_m": reserve,
                }
    ego_location = ego.get_location()
    ego_forward = ego.get_transform().get_forward_vector()
    detection_distance = float(getattr(
        agent.config, "default_max_distance_to_process_scenario",
        _STATIC_OBSTACLE_DETECTION_DISTANCE_M,
    ))
    stationary_ids = getattr(agent, "_onsite_stationary_actor_ids", frozenset())
    anchors = sorted(
        (actor for actor in vehicles if _is_static_obstacle(actor, ego, stationary_ids)),
        key=lambda actor: float(ego_forward.dot(actor.get_location() - ego_location)),
    )
    for anchor in anchors:
        anchor_id = getattr(anchor, "id", None)
        anchor_distance = float(ego_forward.dot(anchor.get_location() - ego_location))
        if not 0.5 < anchor_distance <= detection_distance:
            continue
        waypoint = agent.world_map.get_waypoint(
            anchor.get_location(), project_to_road=True)
        if waypoint is None or not _is_driving_waypoint(waypoint):
            continue
        try:
            route_index = int(planner.get_closest_route_index(
                int(planner.route_index), anchor.get_location()))
            route_waypoint = planner.route_waypoints[route_index]
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
        same_route_lane = (
            getattr(route_waypoint, "road_id", None) == waypoint.road_id
            and getattr(route_waypoint, "lane_id", None) == waypoint.lane_id
        )
        physically_blocks_route = _static_obstacle_overlaps_route(agent, anchor)
        # A four-wheel vehicle may have crossed from a connecting road and
        # stopped in the ego's turn channel. Its road/lane IDs are expected to
        # differ, so retain the physical OBB overlap as the route gate and
        # generate the borrowed lane from the ego route waypoint below.
        if not same_route_lane and not (
                _is_competition_yielding_vehicle(anchor)
                and physically_blocks_route):
            continue
        if not physically_blocks_route:
            continue
        blockers = _queued_obstacles(agent, anchor, anchor_distance, vehicles)
        entry = blockers[-1]
        entry_distance = float(ego_forward.dot(entry.get_location() - ego_location))
        reserve = _static_obstacle_recovery_reserve(agent, entry)
        inside_reserve = (
            entry_distance <= reserve
            and not _static_obstacle_body_is_clear(agent, entry)
        )
        ids = {int(actor.id) for actor in blockers}
        replan_actor_id = getattr(agent, "_onsite_static_replan_actor_id", None)
        replan_actor = next(
            (actor for actor in vehicles if int(getattr(actor, "id", -1)) == replan_actor_id),
            None)
        # A validated static detour can become stale when a different actor
        # enters its borrowed corridor. Rebuild it from the current world
        # occupancy instead of tying recovery to the original blocker IDs.
        recovery = replan_actor is not None
        needs_route = anchor_id not in handled or not ids.issubset(
            covered.get(anchor_id, set())) or recovery
        if needs_route:
            if recovery:
                agent._onsite_static_replan_actor_id = None
                agent._onsite_static_replan_count = getattr(
                    agent, "_onsite_static_replan_count", 0) + 1
            for side in _candidate_static_obstacle_lanes(
                    agent, anchor, vehicles, allow_cooperative_yield=True,
                    allow_front_queue=True, prefer_open_side=True,
                    base_waypoint=route_waypoint):
                blocker_lanes_clear = True
                # A cross-road yielding vehicle has no useful adjacent lane
                # relation to the ego route. The candidate lane above was
                # already derived from route_waypoint and checked against the
                # full physical clearance gate; do not reject it by asking the
                # cross-road actor for a same-road neighbor.
                if same_route_lane:
                    for blocker in blockers:
                        blocker_waypoint = agent.world_map.get_waypoint(
                            blocker.get_location(), project_to_road=True)
                        if blocker_waypoint is None:
                            blocker_lanes_clear = False
                            break
                        borrowed = (blocker_waypoint.get_left_lane() if side == "left"
                                    else blocker_waypoint.get_right_lane())
                        if (not _borrowed_lane_is_usable(
                                blocker_waypoint, borrowed, side)
                                or not _lane_clear_for_static_obstacle(
                                    borrowed, blocker, ego, vehicles,
                                    allow_cooperative_yield=True,
                                    allow_front_queue=True)):
                            blocker_lanes_clear = False
                            break
                if not blocker_lanes_clear:
                    continue
                points_per_meter = max(
                    float(getattr(planner, "points_per_meter", 10.0)), 1.0)
                base_transition_m = float(getattr(
                    agent.config, "transition_smoothness_distance", 80.0)
                ) / points_per_meter
                transition_m = max(
                    base_transition_m, min(anchor_distance, detection_distance))
                if recovery:
                    clearance_actors = tuple(
                        actor for actor in vehicles
                        if actor.id != ego.id and actor.id not in ids
                        and (_vector_length(actor.get_velocity()) < .2
                             or (actor is replan_actor
                                 and not _cooperative_vehicle_can_be_prescreened(
                                     ego, actor))))
                    shift_options = {
                        "recovery": True,
                        "clearance_actors": clearance_actors,
                    }
                else:
                    shift_options = {}
                if _shift_static_obstacle_route(
                        agent, anchor, route_index, side, transition_m, blockers,
                        route_waypoint=route_waypoint, **shift_options):
                    handled.add(anchor_id)
                    covered[anchor_id] = ids
                    agent._onsite_static_recovery_context = {
                        "anchor_id": int(anchor_id),
                        "obstacle_id": int(entry.id),
                        "blocker_ids": tuple(sorted(ids)),
                        "watch_frames": 600,
                    }
                    if inside_reserve:
                        agent._onsite_static_recovery_hold = {
                            "obstacle_id": int(entry.id),
                            "forward_distance_m": entry_distance,
                            "recovery_reserve_m": reserve,
                        }
                    return True
            if inside_reserve:
                agent._onsite_static_recovery_context = {
                    "anchor_id": int(anchor_id),
                    "obstacle_id": int(entry.id),
                    "blocker_ids": tuple(sorted(ids)),
                    "watch_frames": 600,
                }
                agent._onsite_static_recovery_hold = {
                    "obstacle_id": int(entry.id),
                    "forward_distance_m": entry_distance,
                    "recovery_reserve_m": reserve,
                }
                agent._onsite_static_recovery_brake = True
                return False
            continue
        if inside_reserve:
            agent._onsite_static_recovery_context = {
                "anchor_id": int(anchor_id),
                "obstacle_id": int(entry.id),
                "blocker_ids": tuple(sorted(ids)),
                "watch_frames": 600,
            }
            agent._onsite_static_recovery_hold = {
                "obstacle_id": int(entry.id),
                "forward_distance_m": entry_distance,
                "recovery_reserve_m": reserve,
            }
            # The already validated detour exists: retain native Teacher
            # propulsion while takeover protects its physical entry space.
            return False
    return False


def _apply_forced_motion_bypass(agent: Any, vehicles: Sequence[Any]) -> bool:
    """Find an executable legal lane before ineffective braking reaches a car.

    Only a verified active official override enables this search. Each proposal
    first passes the existing whole-body geometry/marking gate, then all native
    execution actor/road/signal checks. Rejected private planner changes roll back.
    """
    import copy
    phase = getattr(agent, "_onsite_forced_motion_phase", None)
    agent._onsite_forced_motion_escape = None
    agent._onsite_forced_bypass_attempts = []
    agent._onsite_forced_brake_blocker = None
    if phase is None or phase.speed_mps <= 0:
        return False
    planner, ego = agent._waypoint_planner, agent._vehicle
    transform = ego.get_transform()
    yaw = math.radians(float(transform.rotation.yaw))
    local = _world_to_ego(_current_planner_route(agent),
                          (transform.location.x, transform.location.y), yaw)
    controller = copy.deepcopy(agent._onsite_controller)
    brake = controller.forecast(local, 0., forecast_model(agent), steps=60,
                               replan_every=_FORECAST_REPLAN_STRIDE)
    agent._onsite_actor_forecast_cache = {}
    blocker = execution_blocker(agent, brake)
    agent._onsite_forced_brake_blocker = blocker
    if blocker is None or not blocker.startswith("collision actor="):
        return False
    identity = int(blocker.split("actor=", 1)[1].split()[0])
    obstacle = next((actor for actor in vehicles if actor.id == identity), None)
    if obstacle is None:
        return False
    distance = float(transform.get_forward_vector().dot(
        obstacle.get_location() - transform.location))
    if not 0.5 < distance <= _STATIC_OBSTACLE_DETECTION_DISTANCE_M:
        return False
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if corridor is not None and int(planner.route_index) <= int(corridor[2]):
        candidate = copy.deepcopy(agent._onsite_controller)
        bind_teacher_detour_navigation(agent, candidate, local)
        trajectory, speed, veto = _select_safe_execution(agent, candidate, local, 0.)
        if veto is None:
            agent._onsite_forced_motion_escape = {
                **phase.diagnostics(), "obstacle_id": identity,
                "braking_blocker": blocker, "native_execution_validated": True}
            return True
    wp = planner.route_waypoints[int(planner.route_index)]
    index = int(planner.get_closest_route_index(int(planner.route_index),
                                               obstacle.get_location()))
    attrs = ("_onsite_detour_signal", "_onsite_detour_borrowed_corridor",
             "_onsite_detour_end_index", "_onsite_static_entry_policy")
    saved = {name: (hasattr(agent, name), getattr(agent, name, None)) for name in attrs}
    original_points, original_commands = planner.route_points, planner.commands
    original_angles = planner.rotation_angles
    points, commands = original_points.copy(), original_commands.copy()
    angles = original_angles.copy()

    def rollback():
        original_points[:] = points
        original_commands[:] = commands
        original_angles[:] = angles
        planner.route_points, planner.commands = original_points, original_commands
        planner.rotation_angles = original_angles
        for name, (exists, value) in saved.items():
            if exists:
                setattr(agent, name, value)
            elif hasattr(agent, name):
                delattr(agent, name)
    others = tuple(actor for actor in vehicles if actor.id not in (ego.id, identity))
    for side in ("left", "right"):
        neighbor = wp.get_left_lane() if side == "left" else wp.get_right_lane()
        if (neighbor is None or not _is_driving_waypoint(neighbor)
                or not _borrowed_lane_is_usable(wp, neighbor, side)):
            agent._onsite_forced_bypass_attempts.append(
                {"side": side, "rejection": "unusable_lane"})
            continue
        committed = False
        try:
            changed = _shift_static_obstacle_route(
                agent, obstacle, index, side, distance,
                prefer_terminal_if_full_return_unavailable=True,
                route_waypoint=wp, clearance_actors=others,
                lateral_fractions=(1., .85, .75, .65, .55))
            veto = "body_geometry"
            if changed:
                route = _world_to_ego(_current_planner_route(agent),
                                      (transform.location.x, transform.location.y), yaw)
                candidate = copy.deepcopy(agent._onsite_controller)
                bind_teacher_detour_navigation(agent, candidate, route)
                _, _, veto = _select_safe_execution(agent, candidate, route, 0.)
            agent._onsite_forced_bypass_attempts.append({"side": side, "rejection": veto})
            if changed and veto is None:
                agent._onsite_forced_motion_escape = {
                    **phase.diagnostics(), "obstacle_id": identity,
                    "braking_blocker": blocker, "native_execution_validated": True}
                committed = True
                return True
        finally:
            if not committed:
                rollback()
    return False


_SLOW_BYPASS_ATTRIBUTES = (
    "_onsite_detour_signal", "_onsite_detour_borrowed_corridor",
    "_onsite_detour_end_index", "_onsite_static_entry_policy",
)


@dataclass
class _SlowTrafficBypass:
    """Own one revocable native-route edit until the body starts borrowing."""

    actor_id: int
    first: int
    last: int
    points_object: np.ndarray
    commands_object: np.ndarray
    points_before: np.ndarray
    commands_before: np.ndarray
    points_after: np.ndarray
    commands_after: np.ndarray
    attributes_before: Mapping[str, Tuple[bool, Any]]
    attributes_after: Mapping[str, Tuple[bool, Any]]
    entered_borrowed_lane: bool = False

    def withdraw_if_obsolete(self, agent: Any, vehicles: Sequence[Any],
                             slow_limit: float) -> bool:
        planner = agent._waypoint_planner
        index = int(planner.route_index)
        first = max(index, self.first)
        if index > self.last:
            del agent._onsite_slow_traffic_bypass
            return False
        if self.entered_borrowed_lane:
            return False
        offset = first - self.first
        owned = (
            planner.route_points is self.points_object
            and planner.commands is self.commands_object
            and np.array_equal(planner.route_points[first:self.last + 1],
                               self.points_after[offset:])
            and np.array_equal(planner.commands[first:self.last + 1],
                               self.commands_after[offset:])
            and all(hasattr(agent, name) == present
                    and (not present or getattr(agent, name) is value)
                    for name, (present, value) in self.attributes_after.items())
        )
        if not owned:
            # Another native update owns this route now; never overwrite it.
            del agent._onsite_slow_traffic_bypass
            return False
        waypoint = planner.route_waypoints[index]
        if waypoint.is_junction or not _is_driving_waypoint(waypoint):
            self.entered_borrowed_lane = True
            return False
        forward = np.asarray(_xyz(waypoint.transform.get_forward_vector())[:2])
        length = float(np.linalg.norm(forward))
        if length <= 1e-8:
            self.entered_borrowed_lane = True
            return False
        normal = np.array((-forward[1], forward[0])) / length
        center, support = _body_lateral_projection(agent._vehicle, normal)
        lane_center = float(np.asarray(_xyz(waypoint.transform.location)[:2]) @ normal)
        if abs(center - lane_center) + support + .2 > float(waypoint.lane_width) / 2.:
            self.entered_borrowed_lane = True
            return False
        actor = next((item for item in vehicles if item.id == self.actor_id), None)
        if actor is not None and _slow_traffic_actor_eligible(agent, actor, slow_limit):
            return False
        # Calculate before committing, preserving every already-travelled angle.
        points = planner.route_points.copy()
        points[first:self.last + 1] = self.points_before[offset:]
        angles = planner.compute_rotation_angles(points)
        if np.shape(angles) != np.shape(planner.rotation_angles):
            raise ValueError("native slow-bypass rotation shape changed")
        planner.route_points[first:self.last + 1] = self.points_before[offset:]
        planner.commands[first:self.last + 1] = self.commands_before[offset:]
        planner.rotation_angles[first:self.last + 1] = angles[first:self.last + 1]
        for name, (present, value) in self.attributes_before.items():
            if present:
                setattr(agent, name, value)
            else:
                delattr(agent, name)
        agent._onsite_traffic_detour_actor_ids.discard(self.actor_id)
        del agent._onsite_slow_traffic_bypass
        return True


def _slow_traffic_actor_eligible(agent: Any, actor: Any, slow_limit: float) -> bool:
    ego = agent._vehicle
    distance = float(ego.get_transform().get_forward_vector().dot(
        actor.get_location() - ego.get_location()))
    return (slow_limit > 0.0
            and 0.5 < distance <= _STATIC_OBSTACLE_DETECTION_DISTANCE_M
            and _vector_length(actor.get_velocity()) < slow_limit
            and _static_obstacle_overlaps_route(agent, actor))


def _apply_slow_traffic_bypass(
    agent: Any, vehicles: Sequence[Any], target_speed: float,
) -> bool:
    """Consider overtaking a physically slow road blocker before it deadlocks.

    Use route/body overlap instead of the other car's road ID: junction traffic
    can project to a connector road even while blocking the ego lane. This
    creates a candidate route only; the unchanged Garage hazard planner and
    native executable actor, road and signal checks decide whether to move.
    """
    planner = agent._waypoint_planner
    slow_limit = min(.6 * target_speed, target_speed - 1.0)
    pending = getattr(agent, "_onsite_slow_traffic_bypass", None)
    withdrawn = (pending.withdraw_if_obsolete(agent, vehicles, slow_limit)
                 if pending is not None else False)
    active = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if active is not None and int(planner.route_index) <= int(active[2]):
        return withdrawn
    handled = getattr(agent, "_onsite_traffic_detour_actor_ids", None)
    if handled is None:
        handled = set()
        agent._onsite_traffic_detour_actor_ids = handled
    ego = agent._vehicle
    origin = ego.get_location()
    forward = ego.get_transform().get_forward_vector()
    # A nearly equal-speed leader costs little route progress. Require a
    # meaningful speed deficit; no arbitrary stationary dwell is imposed.
    if slow_limit <= 0.0:
        return withdrawn
    candidates = sorted(
        (actor for actor in vehicles if actor.id != ego.id),
        key=lambda actor: float(forward.dot(actor.get_location() - origin)))
    for actor in candidates:
        distance = float(forward.dot(actor.get_location() - origin))
        if actor.id in handled or not _slow_traffic_actor_eligible(agent, actor, slow_limit):
            continue
        index = int(planner.get_closest_route_index(
            int(planner.route_index), actor.get_location()))
        original = planner.route_waypoints[int(planner.route_index)]
        neighbor = original.get_right_lane()
        if not _borrowed_lane_is_usable(original, neighbor, "right"):
            continue
        # A full lane-center shift may hit another car. Search bounded
        # offsets, retaining exact OBB and native-road validation for all.
        others = tuple(item for item in vehicles
                       if item.id not in (ego.id, actor.id))
        transition = max(
            float(agent.config.transition_smoothness_distance)
            / max(float(planner.points_per_meter), 1.0), distance)
        points_object, commands_object = planner.route_points, planner.commands
        points_before, commands_before = points_object.copy(), commands_object.copy()
        attributes_before = {
            name: (hasattr(agent, name), getattr(agent, name, None))
            for name in _SLOW_BYPASS_ATTRIBUTES}
        if _shift_static_obstacle_route(
                agent, actor, index, "right", transition,
                prefer_terminal_if_full_return_unavailable=True,
                route_waypoint=original, clearance_actors=others,
                lateral_fractions=(1.0, .85, .75, .65, .55)):
            _, first, last = agent._onsite_detour_borrowed_corridor
            agent._onsite_slow_traffic_bypass = _SlowTrafficBypass(
                actor_id=actor.id, first=first, last=last,
                points_object=points_object, commands_object=commands_object,
                points_before=points_before[first:last + 1].copy(),
                commands_before=commands_before[first:last + 1].copy(),
                points_after=planner.route_points[first:last + 1].copy(),
                commands_after=planner.commands[first:last + 1].copy(),
                attributes_before=attributes_before,
                attributes_after={
                    name: (hasattr(agent, name), getattr(agent, name, None))
                    for name in _SLOW_BYPASS_ATTRIBUTES})
            handled.add(actor.id)
            return True
    return withdrawn


def _blocked_shoulder_approach(
    agent: Any, actor: Any, vehicles: Sequence[Any], distance: float,
) -> bool:
    """A slow adjacent actor may need to enter the route to pass its blocker."""
    ego = agent._vehicle
    if (actor.id == ego.id or not 4.0 < distance <= _SLOW_APPROACH_MAX_DISTANCE_M):
        return False
    velocity = actor.get_velocity()
    speed = _vector_length(velocity)
    forward = ego.get_transform().get_forward_vector()
    forward_velocity = sum(a * b for a, b in zip(_xyz(forward), _xyz(velocity)))
    if (not 0.3 <= speed <= _SLOW_APPROACH_MAX_SPEED_MPS
            or forward_velocity < 0.3):
        return False
    planner = agent._waypoint_planner
    index = int(planner.get_closest_route_index(
        int(planner.route_index), actor.get_location()))
    route_wp = planner.route_waypoints[index]
    projected = agent.world_map.get_waypoint(
        actor.get_location(), project_to_road=True)
    if (projected is None or not _is_driving_waypoint(projected)
            or bool(getattr(route_wp, "is_junction", False))
            or (projected.road_id, projected.lane_id)
               != (route_wp.road_id, route_wp.lane_id)
            or _static_obstacle_overlaps_route(agent, actor)):
        return False
    base = np.asarray(planner.original_route_points, dtype=np.float64)
    tangent = base[min(index + 10, len(base) - 1), :2] - base[max(index - 10, 0), :2]
    length = float(np.linalg.norm(tangent))
    if length <= 1e-8:
        return False
    normal = np.asarray((-tangent[1], tangent[0])) / length
    actor_center, actor_support = _body_lateral_projection(actor, normal)
    route_center = float(base[index, :2] @ normal)
    if abs(actor_center - route_center) > float(route_wp.lane_width):
        return False
    for blocker in vehicles:
        if blocker.id in (ego.id, actor.id):
            continue
        if _vector_length(blocker.get_velocity()) >= _STATIC_OBSTACLE_SPEED_MPS:
            continue
        gap = float(forward.dot(blocker.get_location() - actor.get_location()))
        if not 0.0 < gap <= _SLOW_APPROACH_BLOCKER_GAP_M:
            continue
        blocker_center, blocker_support = _body_lateral_projection(blocker, normal)
        if abs(actor_center - blocker_center) <= (
                actor_support + blocker_support + _STATIC_OBSTACLE_BODY_MARGIN_M):
            return True
    return False


def _apply_preemptive_bypass(agent: Any, vehicles: Sequence[Any]) -> bool:
    """Borrow a verified driving lane before a blocked shoulder flow cuts in.

    This only requests an alternative route. Native body, actor, signal and
    execution checks still decide whether the Teacher may actually drive it.
    """
    planner = agent._waypoint_planner
    ego = agent._vehicle
    origin = ego.get_location()
    forward = ego.get_transform().get_forward_vector()
    pinned = getattr(agent, "_onsite_preemptive_actor_id", None)
    if pinned is not None:
        actor = next((item for item in vehicles if item.id == pinned), None)
        corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
        if (actor is not None and corridor is not None
                and int(planner.route_index) <= int(corridor[2])):
            distance = float(forward.dot(actor.get_location() - origin))
            if distance > 0.0:
                agent._onsite_static_recovery_hold = {
                    "obstacle_id": int(actor.id),
                    "forward_distance_m": distance,
                    "recovery_reserve_m": max(
                        distance, _static_obstacle_recovery_reserve(agent, actor)),
                }
                return True
        agent._onsite_preemptive_actor_id = None
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if corridor is not None and int(planner.route_index) <= int(corridor[2]):
        return False
    candidates = sorted(
        vehicles, key=lambda item: float(forward.dot(item.get_location() - origin)))
    for actor in candidates:
        distance = float(forward.dot(actor.get_location() - origin))
        if not _blocked_shoulder_approach(agent, actor, vehicles, distance):
            continue
        index = int(planner.get_closest_route_index(
            int(planner.route_index), actor.get_location()))
        original = planner.route_waypoints[index]
        actor_xy = np.asarray(_xyz(actor.get_location())[:2])
        original_xy = np.asarray(_xyz(original.transform.location)[:2])
        for side in _candidate_static_obstacle_lanes(agent, actor, vehicles):
            neighbor = (original.get_left_lane() if side == "left"
                        else original.get_right_lane())
            if neighbor is None or not _is_driving_waypoint(neighbor):
                continue
            borrowed_xy = np.asarray(_xyz(neighbor.transform.location)[:2])
            if (np.linalg.norm(actor_xy - borrowed_xy)
                    <= np.linalg.norm(actor_xy - original_xy)
                    + float(original.lane_width) / 2.0):
                continue
            if not _lane_clear_for_static_obstacle(
                    neighbor, actor, ego, vehicles,
                    check_static_full_segment=True):
                continue
            transition_m = max(
                float(agent.config.transition_smoothness_distance)
                / max(float(planner.points_per_meter), 1.0),
                distance)
            if not _shift_static_obstacle_route(
                    agent, actor, index, side, transition_m,
                    prefer_terminal_if_full_return_unavailable=True):
                continue
            agent._onsite_preemptive_actor_id = int(actor.id)
            agent._onsite_static_recovery_hold = {
                "obstacle_id": int(actor.id),
                "forward_distance_m": distance,
                "recovery_reserve_m": max(
                    distance, _static_obstacle_recovery_reserve(agent, actor)),
            }
            return True
    return False


def _bind_private_scenario_registry(agent: Any, original: Any) -> str:
    """Bind private Garage scenarios and the v4 static-obstacle adaptation.

    The competition runner does not populate Garage's active_scenarios hook.
    The private registry keeps verified scenario actors isolated from the
    official evaluator.  The static-obstacle adapter only shifts to a clear
    driving lane and otherwise leaves the Teacher hazard planner's stop request
    unchanged.
    """
    provider = original.__globals__["CarlaDataProvider"]
    bridge_version = "garage_teacher_scenarios_v4_v1"
    if not hasattr(provider, "active_scenarios"):
        # The seeded runner may have imported the five verified Garage modules
        # through a second srunner package before this adapter's provider class
        # is resolved. Reuse the bridge and then reconcile all provider classes
        # that refer to the same CARLA world; never silently fall back to [].
        from .scenario_bridge import install

        try:
            install()
        except RuntimeError as exc:
            if "imported before bridge" not in str(exc):
                raise
    provider_classes = [provider]
    import sys
    for module in tuple(sys.modules.values()):
        if module is None or not str(getattr(module, "__name__", "")).endswith(
                "scenariomanager.carla_data_provider"):
            continue
        candidate = getattr(module, "CarlaDataProvider", None)
        if candidate is not None and candidate not in provider_classes:
            provider_classes.append(candidate)
    available = [
        getattr(candidate, "active_scenarios", None)
        for candidate in provider_classes
        if isinstance(getattr(candidate, "active_scenarios", None), list)
    ]
    if available:
        records = list(available[0])
        for candidate in provider_classes:
            setattr(candidate, "active_scenarios", list(records))
            setattr(candidate, "onsite_teacher_bridge_version", bridge_version)
        source = bridge_version
    else:
        raise RuntimeError("verified Teacher scenario registry is unavailable")

    class PrivateProvider:
        active_scenarios = records

    globals_copy = dict(original.__globals__)
    globals_copy["CarlaDataProvider"] = PrivateProvider
    isolated = types.FunctionType(
        original.__code__, globals_copy, original.__name__,
        original.__defaults__, original.__closure__,
    )
    isolated.__kwdefaults__ = original.__kwdefaults__
    agent._onsite_static_obstacle_ids = set()

    def managed(this: Any, target_speed: float, ego_speed: float,
                route_waypoints: Sequence[Any], list_vehicles: Sequence[Any],
                route_points: Any) -> Any:
        changed = _apply_forced_motion_bypass(this, list_vehicles)
        if not changed:
            changed = _apply_static_obstacle_adaptation(
                this, route_waypoints, list_vehicles)
        if (not changed and not this._onsite_static_recovery_brake
                and this._onsite_static_recovery_hold is None):
            changed = _apply_slow_traffic_bypass(this, list_vehicles, target_speed)
        if (not changed and not this._onsite_static_recovery_brake
                and this._onsite_static_recovery_hold is None):
            _apply_preemptive_bypass(this, list_vehicles)
        obstacle_target, keep_driving, reduced = isolated(
            this, target_speed, ego_speed, route_waypoints,
            list_vehicles, route_points)
        if this._onsite_static_recovery_brake:
            # No body-safe detour currently exists; preserve entry space.
            obstacle_target = 0.0
        return obstacle_target, keep_driving, reduced

    agent._manage_route_obstacle_scenarios = types.MethodType(managed, agent)
    return source + "+" + ROUTE_ADAPTER_VERSION


def _read_only_initialize(agent: Any, _hd_map: Any, dependencies: Mapping[str, Any]) -> None:
    """Mirror pinned AutoPilot._init except its actor.destroy mutation block."""
    provider = dependencies["CarlaDataProvider"]
    agent._vehicle = provider.get_hero_actor()
    agent._world = agent._vehicle.get_world()
    if not agent._world.get_settings().synchronous_mode:
        raise RuntimeError("Teacher v4 shadow requires synchronous CARLA world")
    route = agent.org_dense_route_world_coord
    if len(route) == 0:
        raise ValueError("Teacher v4 shadow requires a nonempty dense route")
    reference = route
    route = connect_junction_reference(
        reference, agent.world_map, agent.config, agent._vehicle.bounding_box)
    agent._onsite_reference_reconnected = route is not reference
    distance_to_road = route[0][0].location.distance(agent._vehicle.get_location())
    starts_with_parking_exit = distance_to_road > 2

    planner = dependencies["PrivilegedRoutePlanner"](agent.config)
    # Finalize metadata only after the private geometric path is installed.
    planner.compute_route_info = lambda world, world_map: None
    planner.setup_route(
        reference, agent._world, agent.world_map, starts_with_parking_exit,
        agent._vehicle.get_location(),
    )
    # Garage's prepend loop increments metres after initializing an index in
    # decimetres. Align the first control to the actual ego position instead
    # of starting several metres ahead of it.
    position = np.asarray(_xyz(agent._vehicle.get_location()))
    prefix = planner.route_points[:planner.route_index + 1]
    planner.route_index = int(np.argmin(np.linalg.norm(prefix - position, axis=1)))
    if agent._onsite_reference_reconnected:
        original = np.asarray([
            _xyz(agent.world_map.get_waypoint(p.location).transform.location)
            for p, _ in reference])
        old_end = route_endpoint_index(
            planner.original_route_points, original, planner.route_index)
        # Preserve private curve XY instead of projecting it onto a different
        # lane branch; retain native road elevation for unchanged reference points.
        original_ids = {id(p) for p, _ in reference}
        private_points = np.asarray([
            _xyz(agent.world_map.get_waypoint(p.location).transform.location)
            if id(p) in original_ids else _xyz(p.location) for p, _ in route])
        points = np.vstack([planner.route_points[:planner.route_index],
                            private_points, planner.route_points[old_end + 1:]])
        commands = list(planner.commands[:planner.route_index]) + [c for _, c in route] \
            + list(planner.commands[old_end + 1:])
        planner.route_points, planner.commands = planner.smooth_and_supersample(points, commands)
        planner.original_route_points = planner.route_points.copy()
        planner.commands_orig = planner.commands.copy()
        location_type = type(agent._vehicle.get_location())
        planner.route_waypoints = [
            agent.world_map.get_waypoint(location_type(x=float(p[0]), y=float(p[1]), z=float(p[2])))
            for p in planner.route_points]
        planner.route_index = int(np.argmin(np.linalg.norm(
            planner.route_points[:planner.route_index + 1] - position, axis=1)))
    planner.compute_route_info = types.MethodType(initialize_route_info, planner)
    planner.compute_route_info(agent._world, agent.world_map)
    # Garage appends 50 m after the official endpoint for its own lookahead.
    # A preemptive route must judge whether a return fits before the actual
    # competition endpoint, while keeping that tail continuous for the PID.
    official_points = np.asarray([
        _xyz(agent.world_map.get_waypoint(transform.location).transform.location)
        for transform, _ in route
    ]) if not agent._onsite_reference_reconnected else private_points
    planner._onsite_official_route_end_index = route_endpoint_index(
        planner.original_route_points, official_points, planner.route_index)
    planner.save()
    agent._waypoint_planner = planner
    command_planner = dependencies["RoutePlanner"](
        agent.config.route_planner_min_distance,
        agent.config.route_planner_max_distance,
    )
    command_planner.set_route(
        route if agent._onsite_reference_reconnected else agent._global_plan_world_coord)
    agent._command_planner = command_planner

    agent.list_traffic_lights = []
    for actor in agent._world.get_actors():
        if "traffic_light" in actor.type_id:
            center, waypoints = dependencies["t_u"].get_traffic_light_waypoints(
                actor, agent.world_map)
            agent.list_traffic_lights.append((actor, center, waypoints))
        if "vehicle" in actor.type_id:
            extent = actor.bounding_box.extent
            if min(extent.x, extent.y, extent.z) < 0.001:
                raise RuntimeError(
                    "Teacher v4 shadow found malformed vehicle actor {}; refusing "
                    "upstream actor.destroy".format(actor.id))
    agent.initialized = True


def _world_to_ego(
    route_xy: Sequence[Sequence[float]], ego_xy: Tuple[float, float], yaw_rad: float,
) -> np.ndarray:
    points = np.asarray(route_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        raise ValueError("Teacher v4 shadow requires at least two route XY points")
    points = points[:, :2]
    if not np.isfinite(points).all() or not all(map(math.isfinite, ego_xy)):
        raise ValueError("Teacher v4 route/ego pose must be finite")
    dx = points - np.asarray(ego_xy, dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.column_stack((c * dx[:, 0] + s * dx[:, 1],
                            -s * dx[:, 0] + c * dx[:, 1]))


def _current_planner_route(agent: Any) -> np.ndarray:
    """Return the dense route segment at the planner's current index.

    Garage remaining_route is a presentation view: it drops the first
    checkpoint distance and then subsamples the dense route. On routes with a
    sparse waypoint jump (notably route 27515), that view can begin on the far
    side of the jump even though the planner's dense route is still aligned
    with the ego. Teacher planning uses the planner's canonical dense segment
    and do not alter official controller state.
    """
    planner = getattr(agent, "_waypoint_planner", None)
    if planner is None:
        raise ValueError("Teacher v4 shadow planner is not initialized")
    points = np.asarray(getattr(planner, "route_points", None), dtype=np.float64)
    index = getattr(planner, "route_index", None)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        raise ValueError("Teacher v4 shadow planner has no usable dense route")
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError("Teacher v4 shadow planner index is invalid")
    index = int(index)
    if index < 0 or index >= points.shape[0] - 1:
        raise ValueError("Teacher v4 shadow planner index is outside its dense route")
    segment = points[index:, :2]
    if not np.isfinite(segment).all():
        raise ValueError("Teacher v4 shadow planner route is nonfinite")
    return segment


def _detour_stop_line(agent: Any) -> Tuple[np.ndarray, np.ndarray]:
    gate = agent._onsite_detour_signal[0]
    return np.asarray(gate.point_xy), np.asarray(gate.forward_xy)


def _signal_clearance_blocker(agent: Any, poses: np.ndarray) -> Optional[str]:
    """Clear the real stop line with the body and official rear probe in green."""
    from src.onsite_common.teacher.v4.takeover import signal_vehicle_points

    stop_xy, forward = _detour_stop_line(agent)
    vehicle = agent._vehicle
    transform = vehicle.get_transform()
    yaw = math.radians(float(transform.rotation.yaw))
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    pose = poses[-1]
    position = np.asarray(_xyz(transform.location)[:2]) + rotation @ pose[:2]
    points = signal_vehicle_points(
        vehicle, np.array([[position[0], position[1], yaw + pose[2]]]))[0]
    if np.min((points - stop_xy) @ forward) < _STATIC_OBSTACLE_BODY_MARGIN_M:
        return "signal_not_cleared"
    return execution_blocker(agent, poses)


def _signal_approach_blocker(agent: Any, poses: np.ndarray) -> Optional[str]:
    """Stop before the signal within the validated original/borrowed corridor."""
    from ..scorer import _obb_corners

    if poses.shape != (61, 3) or not np.isfinite(poses).all():
        raise ValueError("signal approach requires six seconds at 10 Hz")
    # The final half-second must be stationary after three seconds of braking.
    if np.max(np.linalg.norm(np.diff(poses[-6:, :2], axis=0), axis=1)) > 1e-4:
        return "signal_approach_not_stopped"
    _, stop_index = agent._onsite_detour_signal
    planner = agent._waypoint_planner
    vehicle = agent._vehicle
    transform = vehicle.get_transform()
    origin = np.asarray(_xyz(transform.location)[:2])
    yaw = math.radians(float(transform.rotation.yaw))
    box = vehicle.bounding_box
    start = max(0, int(planner.route_index) - int(math.ceil(
        (math.hypot(box.extent.x, box.extent.y)
         + math.hypot(box.location.x, box.location.y) + .2)
        * planner.points_per_meter)) - 1)
    base = np.asarray(planner.original_route_points[start:stop_index + 1, :2])
    if len(base) < 2:
        return "signal_approach_no_corridor"
    segments = np.diff(base, axis=0)
    squared = np.sum(segments * segments, axis=1)
    if np.any(squared <= 0):
        raise ValueError("signal approach corridor has degenerate segments")
    stop_xy, stop_forward = _detour_stop_line(agent)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    corners = np.asarray(_obb_corners(
        (0., 0.), math.radians(float(box.rotation.yaw)),
        box.extent.x, box.extent.y))
    # Edge samples at <= 0.2 m with 0.2 m clearance also protect intervening
    # points. Four corners alone miss a body edge cutting a curved-lane bend.
    footprint = [np.zeros(2)]
    for first, second in zip(corners, np.roll(corners, -1, axis=0)):
        count = max(1, int(math.ceil(np.linalg.norm(second - first) / .2)))
        footprint.extend(first + (second - first) * fraction
                         for fraction in np.linspace(0., 1., count + 1))
    footprint = np.asarray(footprint)
    widths = np.asarray([float(wp.lane_width)
                         for wp in planner.route_waypoints[start:stop_index + 1]])
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("signal approach corridor width must be positive")
    half_widths = np.minimum(widths[:-1], widths[1:]) / 2. - .2
    # A verified same-direction Driving lane, or the existing right Parking
    # corridor, may be approached before the signal. Red still forbids crossing
    # the stop line: check the full braking tail and both native lane surfaces.
    borrowed_surface = None
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if (corridor is not None
            and corridor[1] <= planner.route_index <= corridor[2]):
        adjacent = []
        for route_index in range(start, stop_index + 1):
            original = planner.route_waypoints[route_index]
            neighbor = (original.get_left_lane() if corridor[0] == "left"
                        else original.get_right_lane())
            same_direction = (neighbor is not None and
                original.transform.get_forward_vector().dot(
                    neighbor.transform.get_forward_vector()) > 0.0)
            if (corridor[1] <= route_index <= corridor[2]
                    and _borrowed_lane_is_usable(original, neighbor, corridor[0])
                    and ((same_direction and _is_driving_waypoint(neighbor))
                         or (corridor[0] == "right" and _is_parking_waypoint(neighbor)))):
                adjacent.append(neighbor)
            else:
                adjacent.append(None)
        valid = np.asarray([
            first is not None and second is not None
            and first.road_id == second.road_id
            and first.lane_id == second.lane_id
            for first, second in zip(adjacent, adjacent[1:])], dtype=bool)
        if valid.any():
            borrowed = np.asarray([
                [waypoint.transform.location.x, waypoint.transform.location.y]
                if waypoint is not None else [np.nan, np.nan]
                for waypoint in adjacent])
            borrowed_segments = np.diff(borrowed, axis=0)
            borrowed_squared = np.sum(borrowed_segments ** 2, axis=1)
            valid &= np.isfinite(borrowed_squared) & (borrowed_squared > 1e-8)
            borrowed_widths = np.asarray([
                waypoint.lane_width if waypoint is not None else np.nan
                for waypoint in adjacent])
            borrowed_surface = (borrowed, borrowed_segments, borrowed_squared,
                       np.minimum(borrowed_widths[:-1], borrowed_widths[1:]) / 2. - .2,
                       valid)
    for pose in poses:
        heading = yaw + pose[2]
        c, s = math.cos(heading), math.sin(heading)
        body_rotation = np.array([[c, -s], [s, c]])
        center = origin + rotation @ pose[:2] + body_rotation @ np.asarray(
            _xyz(box.location)[:2])
        points = center + footprint @ body_rotation.T
        if np.max((points - stop_xy) @ stop_forward) > -.2:
            return "signal_approach_stop_line"
        delta = points[:, None, :] - base[None, :-1, :]
        fraction = np.clip(np.sum(delta * segments[None, :, :], axis=2)
                           / squared[None, :], 0., 1.)
        projections = base[None, :-1, :] + fraction[:, :, None] * segments[None, :, :]
        distances = np.linalg.norm(projections - points[:, None, :], axis=2)
        nearest = np.argmin(distances, axis=1)
        outside = distances[np.arange(len(points)), nearest] > half_widths[nearest]
        if np.any(outside):
            if borrowed_surface is None:
                return "signal_approach_lane_boundary"
            borrowed, borrowed_segments, borrowed_squared, borrowed_half, valid = borrowed_surface
            if not valid.any():
                return "signal_approach_lane_boundary"
            edges = points[outside]
            fraction = np.zeros((len(edges), len(borrowed_segments)))
            fraction[:, valid] = np.clip(
                np.sum((edges[:, None, :] - borrowed[None, :-1, :])[:, valid, :]
                       * borrowed_segments[None, valid, :], axis=2)
                / borrowed_squared[None, valid], 0., 1.)
            projected = borrowed[None, :-1, :] + fraction[:, :, None] * borrowed_segments
            borrowed_distances = np.linalg.norm(projected - edges[:, None, :], axis=2)
            borrowed_distances[:, ~valid] = np.inf
            chosen = np.argmin(borrowed_distances, axis=1)
            original_projection = projections[np.arange(len(points)), nearest][outside]
            borrowed_projection = projected[np.arange(len(edges)), chosen]
            toward_borrowed = np.sum(
                (edges - original_projection)
                * (borrowed_projection - original_projection), axis=1) >= 0.
            toward_original = np.sum(
                (edges - borrowed_projection)
                * (original_projection - borrowed_projection), axis=1) >= 0.
            original_distance = distances[np.arange(len(points)), nearest][outside]
            borrowed_distance = borrowed_distances[np.arange(len(edges)), chosen]
            # The painted line is an internal boundary of two adjacent road
            # surfaces. Keep the 0.2 m reserve at their exterior edges, but
            # leave no artificial 0.4 m gap across the shared white line.
            adjoining = np.linalg.norm(
                borrowed_projection - original_projection, axis=1
            ) <= (half_widths[nearest][outside] + borrowed_half[chosen] + .5)
            inside = (
                (toward_borrowed & adjoining
                 & (original_distance <= half_widths[nearest][outside] + .2))
                | (borrowed_distance <= borrowed_half[chosen])
                | (toward_original
                   & (borrowed_distance <= borrowed_half[chosen] + .2))
            )
            if not np.all(inside):
                return "signal_approach_lane_boundary"
    return execution_blocker(agent, poses)


def _native_candidate_command(controller: Any, local_route: np.ndarray,
                              speed: float) -> Optional[np.ndarray]:
    """A motion candidate must survive the model's unchanged PID deadband."""
    trajectory, _ = route_trajectory(local_route, speed)
    trajectory = controller.route_command(trajectory)
    if speed > 0.0:
        _, metadata = controller.preview(trajectory)
        if metadata["desired_speed"] < controller._incoming.brake_speed:
            return None
    return trajectory


def _select_safe_execution(
    agent: Any, controller: Any, local_route: np.ndarray, command_speed: float,
) -> Tuple[np.ndarray, float, Optional[str]]:
    """Keep immutable forecast/map reuse scoped to one current world frame."""
    agent._onsite_actor_forecast_cache = {}
    agent._onsite_execution_actor_snapshot = {}
    agent._onsite_execution_road_cache = {}
    try:
        return _select_safe_execution_candidates(
            agent, controller, local_route, command_speed)
    finally:
        # Other hazard checks may run after selection or on another real frame.
        # Never let a planning-frame snapshot hide a later observed actor/map.
        agent._onsite_execution_actor_snapshot = None
        agent._onsite_execution_road_cache = None


def _select_safe_execution_candidates(
    agent: Any, controller: Any, local_route: np.ndarray, command_speed: float,
) -> Tuple[np.ndarray, float, Optional[str]]:
    """Select one current command using its executable future speed process.

    A green entry needs a complete ramped rollout that clears the stop line and
    checks every physical actor and road position through the same deadline.
    When entry is unavailable, the approach stays before the stop line within
    the validated original and emergency borrowed lane surfaces.
    """
    # Reuse only identical native forecasts; all distinct candidates remain.
    forecasts = {}
    capture_candidates = bool(getattr(agent, "_onsite_collect_candidate_bank", False))
    agent._onsite_runtime_candidate_bank = []

    def record_candidate(trajectory, speed, blocker=None, source="teacher_runtime"):
        if trajectory is None:
            return
        agent._onsite_runtime_candidate_bank.append({
            "source": source,
            "speed_mps": float(speed),
            "blocker": None if blocker is None else str(blocker),
            "trajectory": np.asarray(trajectory, dtype=np.float32).copy(),
        })

    def cached_forecast(cap, **options):
        key = (float(cap), tuple(sorted(options.items())))
        if key not in forecasts:
            forecasts[key] = controller.forecast(
                local_route, cap, forecast_model(agent), **options)
        return forecasts[key]

    agent._onsite_execution_interactive_vehicle_ids = []
    agent._onsite_execution_speed_policy = "ramped_candidates"
    signal = _detour_entry_signal(agent)
    # A bound signal does not prove that observed cross traffic will obey it.
    # Keep the same full-body crossing-stop forecast on green/unknown signal
    # approaches as on unsignalized approaches; the unchanged signal gate
    # still controls whether the route may cross the stop line.
    crossing_traffic_present = (
        has_crossing_traffic(agent)
        if hasattr(agent, "_vehicle") and hasattr(agent, "_world")
        else False
    )
    check_crossing_stop = crossing_traffic_present
    steps = 60
    if signal is not None:
        state = signal.get_state()
        remaining = float(signal.get_green_time()) - float(signal.get_elapsed_time())
        if not math.isfinite(remaining):
            raise ValueError("traffic-light green time must be finite")
        green = str(getattr(state, "name", state)).lower() == "green"
        # End strictly before the deadline, at a complete 10 Hz sample.
        # A long configured green phase is not a forecast horizon. Validate
        # clearance within ten seconds, then re-evaluate on the next live frame.
        # If clearance needs longer, only a stop-line-safe approach may move.
        steps = (min(_SIGNAL_CLEARANCE_MAX_STEPS,
                     max(0, (int(remaining / .05) - 1) // 2 * 2))
                 if green and not signal.is_frozen() else 0)
    target = float(agent.target_speed)
    if signal is not None and steps >= 2:
        planner = agent._waypoint_planner
        stop_index = agent._onsite_detour_signal[1]
        target = min(target, float(agent.config.max_speed_in_junction),
                     float(np.min(planner.speed_limits[planner.route_index:stop_index + 1]))
                     * float(agent.config.ratio_target_speed_limit))
    phase = getattr(agent, "_onsite_forced_motion_phase", None)
    if phase is not None:
        # Native steering still consumes a normal six-point command. A lower
        # speed or zero command cannot make this real longitudinal override stop.
        speed = min(phase.speed_mps, controller.maximum_speed_mps)
        forecast = cached_forecast(
            speed, steps=max(60, steps),
            replan_every=_FORECAST_REPLAN_STRIDE)
        blocker = (execution_blocker(agent, forecast) if signal is None or steps < 2
                   else _signal_clearance_blocker(agent, forecast))
        if blocker is None and check_crossing_stop:
            stopping = cached_forecast(
                speed, steps=120,
                replan_every=_FORECAST_REPLAN_STRIDE, stop_after_steps=1)
            blocker = crossing_stop_blocker(agent, stopping)
        agent._onsite_execution_speed_policy = "observed_forced_motion"
        if blocker is None:
            trajectory = _native_candidate_command(controller, local_route, speed)
            if trajectory is not None:
                record_candidate(trajectory, speed)
                return trajectory, speed, None
            blocker = "native_brake_deadband"
        # Report an unsafe unavoidable rollout, never a successfully stopped car.
        return np.zeros((6, 2), dtype=np.float32), 0., blocker
    if check_crossing_stop:
        # A hypothetical stop may reject motion only while immediate braking
        # can still hold a safe body. Once stopping itself blocks crossing
        # traffic, keep evaluating the unchanged all-actor moving gate instead
        # of forcing the same unsafe zero fallback. Recheck each real frame.
        stopping_now = cached_forecast(
            0., steps=120,
            replan_every=_FORECAST_REPLAN_STRIDE)
        check_crossing_stop = crossing_stop_blocker(agent, stopping_now) is None
    nominal_blocker = None
    if steps >= 2:
        for index in range(_EXECUTION_SPEED_CANDIDATES):
            cap = target * (1.0 - index / _EXECUTION_SPEED_CANDIDATES)
            # The ordinary candidate keeps the existing comfort command even
            # during deceleration. Only a rejected unsafe candidate permits an
            # immediate safety reduction, as the former emergency stop did.
            speed = command_speed if index == 0 else min(command_speed, cap)
            forecast = cached_forecast(
                cap, steps=steps,
                replan_every=_FORECAST_REPLAN_STRIDE,
                initial_command_speed=speed,
                acceleration=agent._onsite_planning_config.max_acceleration_mps2,
                deceleration=agent._onsite_planning_config.max_deceleration_mps2)
            blocker = (execution_blocker(agent, forecast) if signal is None
                       else _signal_clearance_blocker(agent, forecast))
            if blocker is None and check_crossing_stop:
                stopping = cached_forecast(
                    cap, steps=120,
                    replan_every=_FORECAST_REPLAN_STRIDE, stop_after_steps=1,
                    initial_command_speed=speed,
                    acceleration=agent._onsite_planning_config.max_acceleration_mps2,
                    deceleration=agent._onsite_planning_config.max_deceleration_mps2)
                blocker = crossing_stop_blocker(agent, stopping)
            if blocker is None:
                trajectory = _native_candidate_command(controller, local_route, speed)
                if trajectory is None:
                    nominal_blocker = nominal_blocker or "native_brake_deadband"
                    continue
                record_candidate(trajectory, speed)
                if capture_candidates:
                    continue
                return trajectory, speed, None
            if index == 0:
                nominal_blocker = blocker
            if cap == 0:
                break
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if (signal is None and corridor is not None
            and int(corridor[1]) <= int(agent._waypoint_planner.route_index) <= int(corridor[2])
            and min(command_speed, target) > controller._incoming.brake_speed):
        # A short, body-verified bypass can need a speed below target/8. The
        # coarse candidates above must not turn that omission into permanent
        # braking. Reuse the current comfort command as a bounded rollout cap;
        # all native controller, collision and road checks remain mandatory.
        speed = min(command_speed, target)
        forecast = cached_forecast(
            speed, steps=steps,
            replan_every=_FORECAST_REPLAN_STRIDE, initial_command_speed=speed,
            acceleration=agent._onsite_planning_config.max_acceleration_mps2,
            deceleration=agent._onsite_planning_config.max_deceleration_mps2)
        blocker = execution_blocker(agent, forecast)
        if blocker is None and check_crossing_stop:
            stopping = cached_forecast(
                speed, steps=120,
                replan_every=_FORECAST_REPLAN_STRIDE, stop_after_steps=1,
                initial_command_speed=speed,
                acceleration=agent._onsite_planning_config.max_acceleration_mps2,
                deceleration=agent._onsite_planning_config.max_deceleration_mps2)
            blocker = crossing_stop_blocker(agent, stopping)
        trajectory = _native_candidate_command(controller, local_route, speed)
        if trajectory is not None:
            record_candidate(trajectory, speed, blocker)
            if blocker is None:
                agent._onsite_execution_speed_policy = "verified_detour_comfort_cap"
                return trajectory, speed, None
            nominal_blocker = nominal_blocker or "native_brake_deadband"
    if signal is not None:
        for index in range(_EXECUTION_SPEED_CANDIDATES):
            speed = command_speed * (1.0 - index / _EXECUTION_SPEED_CANDIDATES)
            forecast = cached_forecast(
                speed, steps=120,
                replan_every=_FORECAST_REPLAN_STRIDE, stop_after_steps=60)
            blocker = _signal_approach_blocker(agent, forecast)
            if blocker is None:
                trajectory = _native_candidate_command(controller, local_route, speed)
                if trajectory is None:
                    nominal_blocker = nominal_blocker or "native_brake_deadband"
                    continue
                record_candidate(trajectory, speed)
                if capture_candidates:
                    continue
                agent._onsite_execution_speed_policy = "signal_approach"
                return trajectory, speed, None
            if nominal_blocker is None:
                nominal_blocker = blocker
            if command_speed == 0:
                break
    if capture_candidates and agent._onsite_runtime_candidate_bank:
        first = agent._onsite_runtime_candidate_bank[0]
        return first["trajectory"].copy(), float(first["speed_mps"]), None
    return np.zeros((6, 2), dtype=np.float32), 0.0, nominal_blocker


def _next_comfort_command(previous: float, target: float, *,
                          acceleration: float, deceleration: float,
                          brake_speed: float) -> float:
    """Cross the native PID brake deadband on a safe restart.

    A speed below brake_speed executes as a full brake, so repeatedly
    ramping from zero never moves the car when a short traffic gap opens.
    The execution forecast still checks collision, road and signal safety.
    """
    if target <= 0.0:
        return 0.0
    step = acceleration * .05
    command = float(np.clip(target, max(0.0, previous - deceleration * .05),
                            previous + step))
    if target > brake_speed and command <= brake_speed:
        command = min(target, brake_speed + step)
    return command


def _observe_static_execution(agent: Any, timestamp: float,
                              blocker: Optional[str], speed: float,
                              limiter: Any = None, target_speed: Optional[float] = None) -> None:
    """A cached curve cannot authorize endless attempts at a stationary ego.

    Request at most three fresh, fully validated plans per stuck position.
    Transient accepted commands do not reset the timer without actual motion.
    This feedback never authorizes a vetoed trajectory or ignores an actor.
    """
    hold = getattr(agent, "_onsite_static_recovery_hold", None)
    if hold is None:
        blocker_name = "" if blocker is None else str(blocker).split()[0]
        context = getattr(agent, "_onsite_static_recovery_context", None)
        if (isinstance(context, dict) and int(context.get("watch_frames", 0)) > 0
                and blocker_name == "offroad"
                and abs(float(speed)) < .2
                and getattr(agent, "_onsite_static_replan_count", 0) >= 3):
            agent._onsite_static_reanchor_pending = True
            agent._onsite_static_recovery_pending = True
        agent._onsite_static_execution_stall = None
        agent._onsite_static_replan_actor_id = None
        return
    actor_id = int(hold["obstacle_id"])
    position = np.asarray(_xyz(agent._vehicle.get_location())[:2])
    state = getattr(agent, "_onsite_static_execution_stall", None)
    if (state is None or state["actor_id"] != actor_id
            or np.linalg.norm(position - state["position"]) >= .25
            or abs(speed) >= .2):
        state = dict(actor_id=actor_id, position=position.copy(),
                     since=float(timestamp), attempts=0)
        agent._onsite_static_execution_stall = state
    collision = blocker is not None and blocker.startswith(
        "collision actor={} ".format(actor_id))
    # Keep the hold obstacle and the actor that invalidated its corridor
    # separate.  A dynamic collision can be reported for another actor while
    # the ego is still held behind the static obstacle.
    collision_actor_id = actor_id
    if (blocker is not None and str(blocker).split()[0]
            == "offroad"
            and abs(float(speed)) < .2
            and getattr(agent, "_onsite_static_replan_count", 0) >= 3):
        agent._onsite_static_reanchor_pending = True
        agent._onsite_static_recovery_pending = True
    # A zero upstream request can hide the execution collision entirely.
    # Replan the static anchor, using current stopped-actor occupancy, rather
    # than claiming that the unrelated vehicle itself is a verified detour.
    if not collision:
        ident = None
        if blocker is not None and blocker.startswith("collision actor="):
            ident = int(blocker.split("actor=", 1)[1].split()[0])
        elif limiter is not None and target_speed == 0.:
            ident = limiter[2]
        world = getattr(agent, "_world", None)
        actor = None if world is None or ident is None else world.get_actor(ident)
        collision = actor is not None and actor.type_id.startswith("vehicle.")
        if collision:
            collision_actor_id = int(ident)
    if (collision and timestamp - state["since"] >= 1.0
            and state["attempts"] < 3
            and getattr(agent, "_onsite_static_replan_actor_id", None) is None):
        agent._onsite_static_replan_actor_id = int(collision_actor_id)
        state["attempts"] += 1
        state["since"] = float(timestamp)


class TeacherV4ShadowAdapter:
    """Plan once per world frame and execute with the injected native Student controller."""

    def __init__(self, agent: Any, seed: int, root: Optional[Path] = None) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2 ** 32:
            raise ValueError("Teacher v4 RNG seed must be a uint32 integer")
        spec = resolve_teacher("teacher_v4_multimodal", root=root)
        if not any(Path(inspect.getfile(cls.run_step)).resolve() == spec.agent_path
                   for cls in type(agent).__mro__ if "run_step" in cls.__dict__):
            raise ValueError("Teacher v4 shadow agent does not match pinned source")
        upstream_path = (Path(root or ROOT) /
                         "third_party/carla_garage/Bench2Drive/leaderboard/team_code/autopilot.py")
        upstream_class = next((cls for cls in type(agent).__mro__
                               if cls.__name__ == "AutoPilot" and
                               Path(inspect.getfile(cls._get_control)).resolve() == upstream_path.resolve()), None)
        if upstream_class is None:
            raise ValueError("Teacher v4 shadow requires pinned Garage AutoPilot")
        if agent.initialized or agent.datagen:
            raise ValueError("Teacher v4 shadow agent must be set up, uninitialized and without upstream data generation")
        if float(agent.config.steer_noise) != 0.0:
            raise ValueError("Teacher v4 shadow requires comfort_v1 steer_noise=0")
        self._scenario_registry_source = _bind_private_scenario_registry(
            agent, upstream_class._manage_route_obstacle_scenarios)
        dependencies = upstream_class._init.__globals__

        def safe_init(this: Any, hd_map: Any) -> None:
            _read_only_initialize(this, hd_map, dependencies)

        agent._init = types.MethodType(safe_init, agent)
        self._agent = agent
        self._agent._onsite_collect_candidate_bank = (
            os.environ.get("ONSITE_CAPTURE_TEACHER_CANDIDATES", "0") == "1")
        self._destroyed = False
        self._last_frame: Optional[int] = None
        self._last_context = None
        self._spec = spec
        self._planning_config = V4GeneratorConfig.load_yaml(
            Path(root or ROOT) / "protocol/configs/teacher.yaml")
        self._agent._onsite_planning_config = self._planning_config
        self._command_speed = 0.0
        self._actor_motion = ActorMotionView()
        self._traffic_observer_classes = install_traffic_observer(Path(root or ROOT))
        self._force_observer_classes = install_observer(Path(root or ROOT))

    def signal_stop_line(self) -> Any:
        """Share the current route signal, including its active borrowed corridor."""
        return current_route_signal(self._agent)[1]

    def runtime_candidate_bank(self) -> Tuple[Mapping[str, Any], ...]:
        """Return the actual v4 execution candidates from the last live frame.

        The bank is populated only when the caller explicitly sets
        ``_onsite_collect_candidate_bank`` before ``step``. The default live
        control path remains one selected candidate and never pays this cost.
        """
        rows = getattr(self._agent, "_onsite_runtime_candidate_bank", ())
        return tuple({
            "source": str(row["source"]),
            "speed_mps": float(row["speed_mps"]),
            "blocker": (None if row.get("blocker") is None else str(row["blocker"])),
            "trajectory": tuple(tuple(float(value) for value in point)
                                for point in np.asarray(row["trajectory"]).tolist()),
        } for row in rows)

    def build_candidate_context(
        self, *, world_frame: int, timestamp: float, candidate_seed: int,
    ) -> Any:
        """Expose the versioned read-only context bridge without leaking agent state."""
        from ..live_context import build_teacher_v4_live_context

        if (self._last_context is not None
                and self._last_context.privileged_state.get("world_frame") == world_frame
                and math.isclose(float(self._last_context.privileged_state.get("timestamp")),
                                 float(timestamp), abs_tol=1e-6)
                and self._last_context.generation_context.get("candidate_seed") == candidate_seed):
            return self._last_context
        with self._actor_motion.view(self._agent):
            context = build_teacher_v4_live_context(
                self._agent,
                world_frame=world_frame,
                timestamp=timestamp,
                candidate_seed=candidate_seed,
            )
        self._last_context = context
        return context

    def destroy(self) -> None:
        """Release this adapter's native agent once, without touching CARLA actors."""
        if getattr(self, "_destroyed", False):
            return
        self._destroyed = True
        agent = getattr(self, "_agent", None)
        self._agent = None
        self._last_context = None
        self._actor_motion = None
        self._scenario_registry_source = None
        if agent is not None:
            agent.destroy()

    def step(self, input_data: Mapping[str, Any], timestamp: float,
             world_frame: int, controller: Any) -> V4ShadowObservation:
        if not isinstance(world_frame, int) or world_frame < 0:
            raise ValueError("Teacher v4 shadow requires nonnegative CARLA world frame")
        if not math.isfinite(timestamp):
            raise ValueError("Teacher v4 shadow requires finite CARLA timestamp")
        if self._last_frame is not None and world_frame <= self._last_frame:
            raise ValueError("Teacher v4 shadow requires strictly increasing world frames")
        self._last_frame = world_frame  # A failed frame is never retried silently.
        self._agent._onsite_controller = controller
        if not self._agent.initialized:
            self._agent._init(self._agent.world_map)
        self._agent._onsite_forced_motion_phase = observed_phase(self._agent._vehicle)
        self._actor_motion.observe(self._agent._world, timestamp)
        self._agent._onsite_stationary_actor_ids = self._actor_motion.stationary_actor_ids
        with self._actor_motion.view(self._agent):
            return self._step_with_motion(input_data, timestamp, world_frame, controller)

    def _step_with_motion(self, input_data: Mapping[str, Any], timestamp: float,
                          world_frame: int, controller: Any) -> V4ShadowObservation:
        limiter = update_intent(self._agent, input_data)
        vehicle = self._agent._vehicle
        position = vehicle.get_location()
        yaw = math.radians(float(vehicle.get_transform().rotation.yaw))
        target = self._agent.target_speed
        self._command_speed = _next_comfort_command(
            self._command_speed, target,
            acceleration=self._planning_config.max_acceleration_mps2,
            deceleration=self._planning_config.max_deceleration_mps2,
            brake_speed=controller._incoming.brake_speed,
        )
        local_route = _world_to_ego(
            _current_planner_route(self._agent), (position.x, position.y), yaw)
        corridor = getattr(self._agent, "_onsite_detour_borrowed_corridor", None)
        planner = self._agent._waypoint_planner
        # Junction connections must remain executable with the Student's
        # original navigation target. route_command projects their terminal
        # segment for the unchanged native selector; do not replace its input.
        if corridor is not None and int(planner.route_index) <= int(corridor[2]):
            bind_teacher_detour_navigation(self._agent, controller, local_route)
        trajectory, self._command_speed, blocker = _select_safe_execution(
            self._agent, controller, local_route, self._command_speed)
        _observe_static_execution(self._agent, timestamp, blocker, controller.speed,
                                  limiter, target)
        fields = controller.select(trajectory)
        self._agent.steer, self._agent.throttle, self._agent.brake = (
            fields[name] for name in ("steer", "throttle", "brake"))
        if self._agent.step % 20 == 0:
            print("[Teacher v4] time={:.2f} speed={:.3f} requested={:.3f} command={:.3f} "
                  "limiter={} execution_blocker={} control={}".format(
                      timestamp, controller.speed, target, self._command_speed,
                      limiter, blocker, fields), flush=True)
        trajectory = tuple(tuple(float(value) for value in point) for point in trajectory)
        return V4ShadowObservation(
            world_frame=world_frame, timestamp=float(timestamp), control=fields,
            trajectory_xy=trajectory, sample_times_seconds=SAMPLE_TIMES_SECONDS,
            coordinate_frame="carla_ego_x_forward_y_right",
            teacher_version=self._spec.version,
            controller_input=controller.record(),
            planning_diagnostics={
                "route_remaining_m": float(np.linalg.norm(local_route[-1])),
                "target_speed_mps": float(target),
                "command_speed_mps": float(self._command_speed),
                "limiter": _limiter_diagnostics(limiter),
                "execution_blocker": blocker,
                "actor_motion_source": "observed_read_only_velocity_view",
                "forced_motion": (None if getattr(self._agent, "_onsite_forced_motion_phase", None) is None
                                  else self._agent._onsite_forced_motion_phase.diagnostics()),
                "forced_motion_observation": "confirmed_active_only; no phase is not proof of braking authority",
                "forced_brake_blocker": getattr(self._agent, "_onsite_forced_brake_blocker", None),
                "forced_bypass_attempts": getattr(self._agent, "_onsite_forced_bypass_attempts", []),
                "static_entry_policy": getattr(self._agent, "_onsite_static_entry_policy", None),
                "static_recovery_brake": bool(getattr(self._agent, "_onsite_static_recovery_brake", False)),
                "execution_speed_policy": getattr(self._agent, "_onsite_execution_speed_policy", None),
                "intent_speed_policy": getattr(self._agent, "_onsite_intent_speed_policy", None),
                "intent_speed_candidates": [
                    {**candidate, "limiter": _limiter_diagnostics(candidate["limiter"])}
                    for candidate in getattr(self._agent, "_onsite_intent_speed_candidates", [])
                ],
                "interactive_vehicle_actor_ids": (getattr(self._agent, "_onsite_execution_interactive_vehicle_ids", [])
                                                  if blocker is None and np.any(trajectory) else []),
                "static_replan_count": getattr(self._agent, "_onsite_static_replan_count", 0),
                "static_replan_actor_id": getattr(self._agent, "_onsite_static_replan_actor_id", None),
                "teacher_navigation_lookahead_m": getattr(controller, "_teacher_navigation_lookahead_m", None),
            },
            static_detour_active=corridor is not None and int(planner.route_index) <= int(corridor[2]),
            static_recovery_pending=bool(
                getattr(self._agent, "_onsite_static_recovery_pending", False)),
            static_recovery_hold=getattr(self._agent, "_onsite_static_recovery_hold", None),
            forced_motion_escape=(getattr(self._agent, "_onsite_forced_motion_escape", None)
                                  if blocker is None else None),
        )
