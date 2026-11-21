"""Fixed two-second takeover windows for TakeAD-style collection.

The collection contract has six trigger families:

* predicted collision within the student's three-second plan or TTC below a
  configured threshold;
* leaving the drivable lane/road;
* crossing a red-light stop line;
* student stagnation or sustained planned-speed deficit for a hysteresis
  interval, while the shadow Teacher actually requests propulsion;
* entering a static-obstacle reserve while the Teacher must wait for a
  body-safe detour;
* the Student requests strong throttle while the Teacher's executed control
  requires strong braking.

Each event ends after exactly one configured Teacher window. A later failure
creates a new event. The state machine does not score candidates, create
Teacher/Student labels, or terminate a route; route-level abnormal
no-progress termination remains the existing evaluator blocked criterion.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np




@dataclass(frozen=True)
class TakeoverConfig:
    duration_seconds: float = 2.0
    collision_horizon_seconds: float = 3.0
    ttc_threshold_seconds: float = 1.5
    stagnation_seconds: float = 2.0
    student_progress_epsilon_mps: float = 0.1
    teacher_speed_gap_mps: float = 0.8
    control_conflict_student_throttle: float = 0.5
    control_conflict_teacher_brake: float = 0.5
    lane_margin_m: float = 0.2

    def __post_init__(self) -> None:
        values = (
            self.duration_seconds, self.collision_horizon_seconds,
            self.ttc_threshold_seconds, self.stagnation_seconds,
            self.student_progress_epsilon_mps,
            self.teacher_speed_gap_mps,
            self.control_conflict_student_throttle,
            self.control_conflict_teacher_brake,
            self.lane_margin_m,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("takeover thresholds must be finite")
        if self.duration_seconds <= 0 or self.collision_horizon_seconds <= 0:
            raise ValueError("takeover duration and collision horizon must be positive")
        if self.ttc_threshold_seconds <= 0 or self.stagnation_seconds <= 0:
            raise ValueError("TTC and stagnation thresholds must be positive")
        if self.student_progress_epsilon_mps < 0 or self.teacher_speed_gap_mps <= 0:
            raise ValueError("invalid progress thresholds")
        if not (0 < self.control_conflict_student_throttle <= 1
                and 0 < self.control_conflict_teacher_brake <= 1):
            raise ValueError("control conflict thresholds must be in (0, 1]")
        if self.lane_margin_m < 0:
            raise ValueError("lane margin must be nonnegative")


@dataclass(frozen=True)
class TriggerDecision:
    trigger_type: str
    details: Mapping[str, Any]


@dataclass(frozen=True)
class SignalStopLine:
    """A live signal and its finite, direction-bound road crossing geometry."""

    light: Any
    point_xy: tuple[float, float]
    forward_xy: tuple[float, float]
    lateral_min: float
    lateral_max: float

    def __post_init__(self) -> None:
        point = tuple(_number(v, "signal point") for v in self.point_xy)
        forward = tuple(_number(v, "signal direction") for v in self.forward_xy)
        if len(point) != 2 or len(forward) != 2:
            raise ValueError("signal geometry requires two-dimensional vectors")
        if not math.isclose(math.hypot(*forward), 1., rel_tol=0., abs_tol=1e-6):
            raise ValueError("signal direction must be a unit vector")
        low = _number(self.lateral_min, "signal lateral minimum")
        high = _number(self.lateral_max, "signal lateral maximum")
        if low >= high or not callable(getattr(self.light, "get_state", None)):
            raise ValueError("signal requires a live light and a finite positive-width line")
        object.__setattr__(self, "point_xy", point)
        object.__setattr__(self, "forward_xy", forward)
        object.__setattr__(self, "lateral_min", low)
        object.__setattr__(self, "lateral_max", high)


@dataclass(frozen=True)
class TakeoverDecision:
    control_authority: str
    event_id: Optional[int]
    active_until: Optional[float]
    trigger: Optional[TriggerDecision]


def _number(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(label))
    return result


def _xy(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, Mapping):
        return _number(value.get("x"), label + ".x"), _number(value.get("y"), label + ".y")
    return _number(value[0], label + "[0]"), _number(value[1], label + "[1]")


def _ego_pose(actor: Any) -> tuple[float, float, float]:
    transform = actor.get_transform()
    location = transform.location
    rotation = transform.rotation
    return _number(location.x, "ego.x"), _number(location.y, "ego.y"), math.radians(
        _number(rotation.yaw, "ego.yaw"))


def _world_to_ego(world_xy: tuple[float, float],
                  ego_pose: tuple[float, float, float]) -> tuple[float, float]:
    """Convert CARLA world XY into the project's x-forward/y-right frame."""
    ex, ey, yaw = ego_pose
    dx, dy = world_xy[0] - ex, world_xy[1] - ey
    return (dx * math.cos(yaw) + dy * math.sin(yaw),
            -dx * math.sin(yaw) + dy * math.cos(yaw))


def _plan_points(plan: Any) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(plan, dtype=np.float64)
    if values.shape != (6, 2) or not np.isfinite(values).all():
        raise ValueError("student plan must be a finite 6x2 array")
    # UniAD/PID stores [right, forward]; trigger geometry uses [forward, right].
    points = values[:, [1, 0]]
    times = np.arange(0.5, 3.0 + 1e-9, 0.5, dtype=np.float64)
    return points, times


_COLLISION_SAMPLE_STEP_SECONDS = 0.1
_COLLISION_MARGIN_M = 0.2
_DEFAULT_HALF_EXTENTS = (1.0, 0.9)


def _local_to_world(local_xy: Sequence[float],
                    ego_pose: tuple[float, float, float]) -> tuple[float, float]:
    """Convert a point in the ego x-forward/y-right frame to CARLA world XY."""
    ex, ey, yaw = ego_pose
    forward = (math.cos(yaw), math.sin(yaw))
    right = (-math.sin(yaw), math.cos(yaw))
    return (
        ex + float(local_xy[0]) * forward[0] + float(local_xy[1]) * right[0],
        ey + float(local_xy[0]) * forward[1] + float(local_xy[1]) * right[1],
    )


def _vehicle_curvature_limit(actor: Any) -> float:
    """Read a conservative steering bound from the actual CARLA vehicle once.

    Wheel positions are world centimetres. Axle-centre distance is invariant
    to the current world pose; steering limits are in degrees.
    """
    wheels = actor.get_physics_control().wheels
    front, rear, angles = [], [], []
    for wheel in wheels:
        angle = abs(_number(wheel.max_steer_angle, "wheel.max_steer_angle"))
        position = np.asarray([
            _number(getattr(wheel.position, axis), "wheel.position." + axis)
            for axis in ("x", "y", "z")], dtype=np.float64)
        (front if angle > 0.0 else rear).append(position)
        angles.append(angle)
    if len(front) != 2 or len(rear) != 2 or not 0.0 < max(angles) < 90.0:
        raise ValueError("takeover collision prediction requires a front-steered four-wheel vehicle")
    wheelbase = float(np.linalg.norm(np.mean(front, axis=0) - np.mean(rear, axis=0))) / 100.0
    if not math.isfinite(wheelbase) or wheelbase <= 0.0:
        raise ValueError("takeover collision prediction requires a positive measured wheelbase")
    return math.tan(math.radians(max(angles))) / wheelbase


def _student_prediction_poses(points: np.ndarray, times: np.ndarray,
                              ego_pose: tuple[float, float, float],
                              horizon: float, max_curvature: float
                              ) -> list[tuple[float, tuple[float, float], float]]:
    """Sample plan centres while bounding body rotation by travelled distance.

    The current box has the measured yaw. A nearly stationary plan cannot
    instantaneously rotate the whole vehicle to its noisy first-point tangent.
    Future centres remain the student's predictions; only the otherwise
    unobserved body yaw is constrained by the actual vehicle steering geometry.
    """
    local_times = np.concatenate((np.asarray([0.0]), times))
    local_points = np.concatenate((np.zeros((1, 2), dtype=np.float64), points), axis=0)
    count = int(math.ceil(horizon / _COLLISION_SAMPLE_STEP_SECONDS))
    result = [(0.0, ego_pose[:2], float(ego_pose[2]))]
    for step in range(1, count + 1):
        seconds = min(step * _COLLISION_SAMPLE_STEP_SECONDS, horizon)
        local = [np.interp(seconds, local_times, local_points[:, axis]) for axis in (0, 1)]
        center = _local_to_world(local, ego_pose)
        _, previous, heading = result[-1]
        dx, dy = center[0] - previous[0], center[1] - previous[1]
        distance = math.hypot(dx, dy)
        if distance > 1e-8:
            desired = math.atan2(dy, dx)
            change = math.atan2(math.sin(desired - heading), math.cos(desired - heading))
            bound = max_curvature * distance
            heading += max(-bound, min(bound, change))
        result.append((seconds, center, heading))
    return result


def _box_center(center: tuple[float, float], heading: float,
                offset: tuple[float, float]) -> tuple[float, float]:
    return _local_to_world(offset, (center[0], center[1], heading))


def _half_extents_from_mapping(value: Any) -> tuple[float, float]:
    if not isinstance(value, Mapping):
        return _DEFAULT_HALF_EXTENTS
    extent = value.get("extent")
    if not isinstance(extent, Mapping):
        return _DEFAULT_HALF_EXTENTS
    length = abs(_number(extent.get("x"), "actor.extent.x"))
    width = abs(_number(extent.get("y"), "actor.extent.y"))
    if length <= 0.0 or width <= 0.0:
        return _DEFAULT_HALF_EXTENTS
    return length, width


def _half_extents_from_actor(actor: Any) -> tuple[float, float]:
    extent = getattr(getattr(actor, "bounding_box", None), "extent", None)
    if extent is None:
        return _DEFAULT_HALF_EXTENTS
    length = abs(float(getattr(extent, "x", _DEFAULT_HALF_EXTENTS[0])))
    width = abs(float(getattr(extent, "y", _DEFAULT_HALF_EXTENTS[1])))
    if length <= 0.0 or width <= 0.0:
        return _DEFAULT_HALF_EXTENTS
    return length, width


def _actor_heading(record: Mapping[str, Any], velocity_xy: np.ndarray,
                   fallback_yaw: float) -> float:
    rotation = record.get("rotation")
    if isinstance(rotation, Mapping) and rotation.get("yaw") is not None:
        return math.radians(_number(rotation["yaw"], "actor.rotation.yaw"))
    speed = float(np.linalg.norm(velocity_xy))
    if speed > 1e-8:
        return math.atan2(float(velocity_xy[1]), float(velocity_xy[0]))
    return float(fallback_yaw)


def _actor_future_poses(world_map: Any, origin_xyz: Sequence[float],
                        velocity_xy: Sequence[float], heading: float,
                        times: Sequence[float], *, vehicle: bool
                        ) -> list[tuple[tuple[float, float], float, float]]:
    """Follow a clearly lane-aligned vehicle through a native road bend.

    A vehicle already drifting, changing lanes, entering a junction, or facing
    an ambiguous topology keeps the conservative straight-velocity forecast.
    The small added overlap margin covers lane-following uncertainty while
    every live frame rechecks actual actor motion.
    """
    origin = np.asarray(origin_xyz, dtype=np.float64)
    velocity = np.asarray(velocity_xy, dtype=np.float64)
    speed = float(np.linalg.norm(velocity))
    linear = [
        (tuple((origin[:2] + velocity * seconds).tolist()), heading, 0.0)
        for seconds in times
    ]
    if (not vehicle or world_map is None or speed < 1.0
            or not callable(getattr(world_map, "to_opendrive", None))):
        return linear
    import carla
    waypoint = world_map.get_waypoint(
        carla.Location(x=float(origin[0]), y=float(origin[1]),
                       z=float(origin[2])), project_to_road=True)
    if (waypoint is None
            or str(getattr(getattr(waypoint, "lane_type", None),
                           "name", "")).lower() != "driving"
            or waypoint.is_junction):
        return linear
    lane_yaw = math.radians(float(waypoint.transform.rotation.yaw))
    heading_delta = math.atan2(math.sin(heading - lane_yaw),
                               math.cos(heading - lane_yaw))
    velocity_yaw = math.atan2(float(velocity[1]), float(velocity[0]))
    velocity_delta = math.atan2(math.sin(velocity_yaw - lane_yaw),
                                math.cos(velocity_yaw - lane_yaw))
    lane_right = np.asarray((-math.sin(lane_yaw), math.cos(lane_yaw)))
    center = waypoint.transform.location
    lateral = float((origin[:2] - [center.x, center.y]) @ lane_right)
    if (abs(heading_delta) > math.radians(5.0)
            or abs(velocity_delta) > math.radians(5.0)
            or abs(lateral) > 0.5):
        return linear
    forecast = []
    for seconds in times:
        candidates = [waypoint] if seconds == 0 else waypoint.next(speed * seconds)
        if len(candidates) != 1:
            return linear
        future = candidates[0]
        if (future.road_id != waypoint.road_id
                or future.lane_id != waypoint.lane_id
                or future.is_junction):
            return linear
        future_yaw = math.radians(float(future.transform.rotation.yaw))
        lane_center = future.transform.location
        xy = (np.asarray((lane_center.x, lane_center.y))
              + lateral * np.asarray((-math.sin(future_yaw),
                                      math.cos(future_yaw))))
        forecast.append((tuple(xy.tolist()), future_yaw + heading_delta,
                         min(0.6, 0.2 * seconds)))
    return forecast


def _obb_overlap(first_center: tuple[float, float], first_heading: float,
                 first_extents: tuple[float, float],
                 second_center: tuple[float, float], second_heading: float,
                 second_extents: tuple[float, float], margin: float) -> bool:
    """Use the separating-axis theorem for two planar oriented vehicle boxes."""
    def axes(heading: float) -> tuple[np.ndarray, np.ndarray]:
        forward = np.asarray((math.cos(heading), math.sin(heading)), dtype=np.float64)
        right = np.asarray((math.sin(heading), -math.cos(heading)), dtype=np.float64)
        return forward, right

    first_axes = axes(first_heading)
    second_axes = axes(second_heading)
    delta = np.asarray(second_center, dtype=np.float64) - np.asarray(
        first_center, dtype=np.float64)
    for axis in (*first_axes, *second_axes):
        first_radius = (first_extents[0] * abs(float(np.dot(axis, first_axes[0])))
                        + first_extents[1] * abs(float(np.dot(axis, first_axes[1]))))
        second_radius = (second_extents[0] * abs(float(np.dot(axis, second_axes[0])))
                         + second_extents[1] * abs(float(np.dot(axis, second_axes[1]))))
        if abs(float(np.dot(delta, axis))) > first_radius + second_radius + margin:
            return False
    return True


def _same_vertical_layer(ego_actor: Any, actor_z: float,
                         actor_extent_z: Optional[float]) -> bool:
    """Exclude hidden/other-level bodies from planar collision reasoning.

    Keep the existing execution gate's half-metre vertical reserve. Older
    diagnostic inputs without height cannot establish separation and stay in
    the planar check. This never discounts a same-level physical actor.
    """
    ego_extent = getattr(ego_actor.bounding_box.extent, "z", None)
    if ego_extent is None or actor_extent_z is None:
        return True
    ego_z = float(getattr(ego_actor.get_location(), "z", 0.0))
    other_z, ego_height, other_height = float(actor_z), float(ego_extent), float(actor_extent_z)
    if (not all(map(math.isfinite, (ego_z, other_z, ego_height, other_height)))
            or min(ego_height, other_height) < 0.):
        raise ValueError("vertical body gate requires finite positions and nonnegative extents")
    return abs(other_z - ego_z) <= ego_height + other_height + .5


def _collision_trigger(
    student_plan: Any,
    ego_actor: Any,
    actor_state: Optional[Mapping[str, Any]],
    config: TakeoverConfig,
    max_curvature: float,
) -> Optional[TriggerDecision]:
    if not isinstance(actor_state, Mapping):
        return None
    actors = actor_state.get("actors")
    if not isinstance(actors, list):
        return None
    points, times = _plan_points(student_plan)
    pose = _ego_pose(ego_actor)
    ego_half_extents = _half_extents_from_actor(ego_actor)
    horizon = min(float(config.collision_horizon_seconds), float(times[-1]))
    predictions = _student_prediction_poses(points, times, pose, horizon, max_curvature)
    ego_box = ego_actor.bounding_box
    ego_offset = tuple(float(getattr(getattr(ego_box, "location", None), axis, 0.0))
                       for axis in ("x", "y"))
    ego_box_yaw = math.radians(float(getattr(getattr(ego_box, "rotation", None), "yaw", 0.0)))
    world = ego_actor.get_world()
    world_map = world.get_map() if callable(getattr(world, "get_map", None)) else None
    for actor in actors:
        if not isinstance(actor, Mapping) or actor.get("is_ego") is True:
            continue
        if actor.get("semantic_class") not in ("vehicle", "walker"):
            continue
        location = actor.get("location")
        velocity = actor.get("velocity")
        if not isinstance(location, Mapping) or not isinstance(velocity, Mapping):
            continue
        box = actor.get("bounding_box", {})
        if not _same_vertical_layer(
                ego_actor, float(location.get("z", 0.0)),
                box.get("extent", {}).get("z")):
            continue
        actor_xy = np.asarray(_xy(location, "actor.location"), dtype=np.float64)
        actor_v = np.asarray(_xy(velocity, "actor.velocity"), dtype=np.float64)
        actor_heading = _actor_heading(actor, actor_v, pose[2])
        actor_half_extents = _half_extents_from_mapping(actor.get("bounding_box"))
        offset = box.get("location", {})
        actor_box_yaw = math.radians(float(box.get("rotation", {}).get("yaw", 0.0)))
        future = _actor_future_poses(
            world_map, (actor_xy[0], actor_xy[1], float(location.get("z", 0.0))),
            actor_v, actor_heading, [item[0] for item in predictions],
            vehicle=actor.get("semantic_class") == "vehicle")
        collision_time = None
        for (seconds, student_center, student_heading), (
                actor_xy_future, actor_heading_future, uncertainty) in zip(predictions, future):
            if _obb_overlap(
                    _box_center(student_center, student_heading, ego_offset),
                    student_heading + ego_box_yaw, ego_half_extents,
                    _box_center(actor_xy_future, actor_heading_future,
                                (float(offset.get("x", 0.0)), float(offset.get("y", 0.0)))),
                    actor_heading_future + actor_box_yaw, actor_half_extents,
                    _COLLISION_MARGIN_M + uncertainty):
                collision_time = seconds
                break
        if collision_time is not None:
            details = {
                "actor_id": int(actor.get("actor_id", -1)),
                "horizon_seconds": config.collision_horizon_seconds,
            }
            if collision_time <= config.ttc_threshold_seconds:
                details["ttc_seconds"] = float(collision_time)
            else:
                details["collision_time_seconds"] = float(collision_time)
            return TriggerDecision("predicted_collision", details)
    return None

def _drivable_area_trigger(ego_actor: Any, config: TakeoverConfig) -> Optional[TriggerDecision]:
    world = ego_actor.get_world()
    carla_map = world.get_map() if callable(getattr(world, "get_map", None)) else None
    if carla_map is None or not callable(getattr(carla_map, "get_waypoint", None)):
        return None
    location = ego_actor.get_location()
    waypoint = carla_map.get_waypoint(location, project_to_road=False)
    if waypoint is None:
        # The evaluator accepts both Driving and Parking as drivable road.
        # CARLA's default query searches Driving only; a right-side emergency
        # detour would otherwise retrigger takeover throughout the Parking lane.
        import carla
        waypoint = carla_map.get_waypoint(
            location, project_to_road=False, lane_type=carla.LaneType.Parking)
    if waypoint is None:
        return TriggerDecision("out_of_drivable_area", {"reason": "carla_waypoint_none"})
    lane_width = float(getattr(waypoint, "lane_width", 0.0))
    if not math.isfinite(lane_width) or lane_width <= 0:
        return None
    center = waypoint.transform.location
    right = waypoint.transform.get_right_vector()
    lateral = (
        (_number(location.x, "ego location x") - _number(center.x, "lane center x"))
        * _number(right.x, "lane right x")
        + (_number(location.y, "ego location y") - _number(center.y, "lane center y"))
        * _number(right.y, "lane right y")
    )
    bbox = getattr(ego_actor, "bounding_box", None)
    half_width = float(getattr(getattr(bbox, "extent", None), "y", 0.0))
    if abs(lateral) > max(0.0, lane_width * 0.5 - half_width - config.lane_margin_m):
        return TriggerDecision("lane_departure", {
            "lateral_offset_m": lateral,
            "lane_width_m": lane_width,
        })
    return None


def _signal_stop_waypoints(light: Any) -> list[Any]:
    """Advance CARLA trigger-area waypoints to the last point before junction.

    CARLA's get_stop_waypoints() returns the signal trigger area. The pinned
    evaluator advances those lanes in 0.5 m steps to the junction boundary.
    Using the trigger area itself causes premature red-light interventions.
    """
    result = []
    for waypoint in light.get_stop_waypoints():
        seen = set()
        while not waypoint.is_junction:
            identity = (waypoint.road_id, waypoint.lane_id, round(waypoint.s, 6))
            if identity in seen:
                raise ValueError("traffic-light lane does not reach a junction")
            seen.add(identity)
            following = waypoint.next(0.5)
            if following and all(point.is_junction for point in following):
                break
            if len(following) != 1:
                raise ValueError("traffic-light stop lane has no unique junction approach")
            waypoint = following[0]
        result.append(waypoint)
    return result


def _red_signal_stop_lines(ego_actor: Any, bound_signal: Optional[SignalStopLine]):
    """Retain the maneuver's signal even when CARLA changes the current lane."""
    lines = []
    if bound_signal is not None:
        if not isinstance(bound_signal, SignalStopLine):
            raise ValueError("bound signal must contain validated stop-line geometry")
        lines.append(bound_signal)
    get_light = getattr(ego_actor, "get_traffic_light", None)
    light = get_light() if callable(get_light) else None
    if light is not None and (bound_signal is None or light.id != bound_signal.light.id):
        state = light.get_state()
        if str(getattr(state, "name", state)).lower().endswith("red"):
            lane = ego_actor.get_world().get_map().get_waypoint(ego_actor.get_location())
            if lane is not None:
                for waypoint in _signal_stop_waypoints(light):
                    if (lane.road_id, lane.lane_id) != (waypoint.road_id, waypoint.lane_id):
                        continue
                    location = waypoint.transform.location
                    yaw = math.radians(_number(waypoint.transform.rotation.yaw, "stop_line.yaw"))
                    half_width = .6 * _number(waypoint.lane_width, "stop_line.lane_width")
                    lines.append(SignalStopLine(
                        light, (location.x, location.y), (math.cos(yaw), math.sin(yaw)),
                        -half_width, half_width))
    result = []
    for line in lines:
        state = line.light.get_state()
        if str(getattr(state, "name", state)).lower().endswith("red"):
            result.append(line)
    return result


def signal_vehicle_points(ego_actor: Any, world_poses: Any) -> np.ndarray:
    """Body corners and the pinned evaluator's rear test segment in world XY.

    RunningRedLightTest uses actor-origin offsets -0.8 * extent.x and
    -extent.x - 1 m. Include those exact points alongside the physical box;
    clearing the nose or even the physical rear alone cannot release a signal.
    The box's own offset and rotation do not move the evaluator's actor frame.
    """
    poses = np.asarray(world_poses, dtype=np.float64)
    if (poses.ndim != 2 or poses.shape[1] != 3 or len(poses) < 1
            or not np.isfinite(poses).all()):
        raise ValueError("signal vehicle geometry requires finite world XY/yaw poses")
    box = ego_actor.bounding_box
    extent = _half_extents_from_actor(ego_actor)
    offset = getattr(box, "location", None)
    offset = np.array([_number(getattr(offset, axis, 0.), "box offset") for axis in ("x", "y")])
    box_yaw = math.radians(_number(getattr(getattr(box, "rotation", None), "yaw", 0.), "box yaw"))
    corners = np.array([[-extent[0], -extent[1]], [-extent[0], extent[1]],
                        [extent[0], extent[1]], [extent[0], -extent[1]]])
    c, sn = math.cos(box_yaw), math.sin(box_yaw)
    corners = corners @ np.array([[c, sn], [-sn, c]]) + offset
    points = np.vstack([corners, [-.8 * extent[0], 0.], [-extent[0] - 1., 0.]])
    world = []
    for x, y, yaw in poses:
        c, sn = math.cos(yaw), math.sin(yaw)
        world.append(points @ np.array([[c, sn], [-sn, c]]) + [x, y])
    return np.asarray(world)


def _swept_red_line_trigger(poses, ego_actor: Any, lines) -> Optional[TriggerDecision]:
    body = signal_vehicle_points(ego_actor, poses)
    first, second = np.triu_indices(2 * body.shape[1], 1)
    for line in lines:
        forward = np.asarray(line.forward_xy)
        if np.dot([math.cos(poses[0, 2]), math.sin(poses[0, 2])], forward) <= 0:
            continue
        right = np.array([-forward[1], forward[0]])
        local = (body - np.asarray(line.point_xy)) @ np.column_stack([forward, right])
        # Retain red until both the body and the evaluator's rear segment
        # have cleared. A stopped straddling vehicle cannot restart on red.
        if np.min(local[0, :, 0]) > 0.:
            continue
        for before, after in zip(local, local[1:]):
            if np.max(after[:, 0]) <= 0.:
                continue
            if (np.mean(after[:, 0]) <= np.mean(before[:, 0]) + 1e-9
                    and np.max(after[:, 0]) <= np.max(before[:, 0]) + 1e-9):
                continue
            # The convex sweep includes body edges, not just moving corners.
            # Intersections of all endpoint pairs bound its finite line segment.
            sweep = np.concatenate([before, after])
            a, b = sweep[first], sweep[second]
            crosses = (np.minimum(a[:, 0], b[:, 0]) <= 0.) & (np.maximum(a[:, 0], b[:, 0]) > 0.)
            a, b = a[crosses], b[crosses]
            if not len(a):
                continue
            fraction = -a[:, 0] / (b[:, 0] - a[:, 0])
            lateral = a[:, 1] + fraction * (b[:, 1] - a[:, 1])
            if lateral.min() <= line.lateral_max and lateral.max() >= line.lateral_min:
                stop_local = _world_to_ego(line.point_xy, tuple(poses[0]))
                return TriggerDecision("red_light_violation", {
                    "traffic_light_id": int(line.light.id),
                    "stop_line_forward_m": float(stop_local[0]),
                })
    return None


def red_light_sweep_trigger(world_poses: Any, ego_actor: Any, *,
                            bound_signal: Optional[SignalStopLine] = None
                            ) -> Optional[TriggerDecision]:
    """Check the same finite, full-body crossing for Teacher and Student."""
    poses = np.asarray(world_poses, dtype=np.float64)
    if (poses.ndim != 2 or poses.shape[1] != 3 or len(poses) < 2
            or not np.isfinite(poses).all()):
        raise ValueError("red-light sweep requires finite world XY/yaw poses")
    lines = _red_signal_stop_lines(ego_actor, bound_signal)
    if not lines:
        return None
    return _swept_red_line_trigger(poses, ego_actor, lines)


def _red_light_trigger(student_plan: Any, ego_actor: Any, *,
                       bound_signal: Optional[SignalStopLine] = None,
                       max_curvature: Optional[float] = None) -> Optional[TriggerDecision]:
    # Warmup may lack a plan. Only an applicable red signal requires one.
    lines = _red_signal_stop_lines(ego_actor, bound_signal)
    if not lines:
        return None
    points, times = _plan_points(student_plan)
    curvature = (_vehicle_curvature_limit(ego_actor)
                 if max_curvature is None else max_curvature)
    predictions = _student_prediction_poses(points, times, _ego_pose(ego_actor), 3., curvature)
    poses = np.asarray([(point[0], point[1], yaw) for _, point, yaw in predictions])
    return _swept_red_line_trigger(poses, ego_actor, lines)



class TakeoverStateMachine:
    """Fixed Teacher windows with a Student frame between interventions."""

    def __init__(self, config: TakeoverConfig = TakeoverConfig()) -> None:
        self.config = config
        self._active_until: Optional[float] = None
        self._event_id: Optional[int] = None
        self._next_event_id = 0
        self._student_motion = deque()
        self._speed_gap = deque()
        self._max_curvature: Optional[float] = None
        self._suppressed_trigger: Optional[Mapping[str, Any]] = None

    def _sustained_speed_gap(self, now: float, student_plan: Any,
                             teacher_plan: Any) -> Optional[float]:
        student, _ = _plan_points(student_plan)
        teacher = np.asarray(teacher_plan, dtype=np.float64)
        if teacher.shape != (6, 2) or not np.isfinite(teacher).all():
            raise ValueError("Teacher command must be a finite 6x2 trajectory")
        # Both trajectories have six half-second points. Euclidean segment
        # speed is invariant to their opposite XY axis order and matches the
        # original PID's desired-speed calculation.
        gap = float(2 * (np.linalg.norm(np.diff(teacher, axis=0), axis=1).mean()
                         - np.linalg.norm(np.diff(student, axis=0), axis=1).mean()))
        self._speed_gap.append((now, gap))
        cutoff = now - self.config.stagnation_seconds
        while len(self._speed_gap) > 1 and self._speed_gap[1][0] <= cutoff:
            self._speed_gap.popleft()
        if self._speed_gap[0][0] > cutoff + 1e-8:
            return None
        points = list(self._speed_gap)
        if len(points) > 1:
            first, second = points[:2]
            fraction = max(0.0, (cutoff - first[0]) / (second[0] - first[0]))
            points[0] = (cutoff, first[1] + fraction * (second[1] - first[1]))
        integral = sum((a[1] + b[1]) * (b[0] - a[0]) / 2
                       for a, b in zip(points, points[1:]))
        return integral / self.config.stagnation_seconds

    @property
    def active(self) -> bool:
        return self._active_until is not None

    def diagnostics(self) -> dict[str, Any]:
        """Serializable state for the per-frame shadow record.

        Observation is read-only: writing a diagnostic row must never alter
        the two-second authority window or the next trigger decision.
        """
        result = {
            "active": self.active,
            "event_id": self._event_id,
            "active_until": self._active_until,
        }
        if self._suppressed_trigger is not None:
            result["suppressed_trigger"] = dict(self._suppressed_trigger)
        return result

    def _observed_student_progress(self, now: float, actor: Any) -> Optional[float]:
        position = np.asarray(_ego_pose(actor)[:2], dtype=np.float64)
        if self._student_motion and now <= self._student_motion[-1][0]:
            raise ValueError("Student motion timestamps must increase")
        self._student_motion.append((now, position))
        cutoff = now - self.config.stagnation_seconds
        while len(self._student_motion) > 1 and self._student_motion[1][0] <= cutoff:
            self._student_motion.popleft()
        first_time, first_position = self._student_motion[0]
        if first_time > cutoff + 1e-8:
            return None
        if len(self._student_motion) > 1:
            next_time, next_position = self._student_motion[1]
            fraction = max(0.0, (cutoff - first_time) / (next_time - first_time))
            first_position = first_position + fraction * (next_position - first_position)
        return float(np.linalg.norm(position - first_position)) / self.config.stagnation_seconds

    def step(
        self,
        *,
        timestamp: float,
        ego_actor: Any,
        student_plan: Any,
        student_control: Mapping[str, float],
        teacher_control: Mapping[str, float],
        actor_state: Optional[Mapping[str, Any]],
        bound_signal: Optional[SignalStopLine] = None,
        teacher_plan: Any = None,
        static_recovery_hold: Optional[Mapping[str, Any]] = None,
        static_recovery_pending: bool = False,
        forced_motion_escape: Optional[Mapping[str, Any]] = None,
    ) -> TakeoverDecision:
        now = _number(timestamp, "takeover timestamp")
        self._suppressed_trigger = None
        if not isinstance(student_control, Mapping):
            raise ValueError("Student control must be a mapping")
        student_throttle = _number(student_control["throttle"], "Student throttle")
        student_brake = _number(student_control["brake"], "Student brake")
        if not all(0.0 <= value <= 1.0 for value in (student_throttle, student_brake)):
            raise ValueError("Student throttle and brake must be in [0, 1]")
        if not isinstance(teacher_control, Mapping):
            raise ValueError("Teacher control must be a mapping")
        if not isinstance(static_recovery_pending, bool):
            raise ValueError("static recovery pending must be boolean")
        teacher_throttle = _number(teacher_control["throttle"], "Teacher throttle")
        teacher_brake = _number(teacher_control["brake"], "Teacher brake")
        if not all(0.0 <= value <= 1.0 for value in (teacher_throttle, teacher_brake)):
            raise ValueError("Teacher throttle and brake must be in [0, 1]")
        if self._active_until is not None and now < self._active_until:
            return TakeoverDecision("teacher", self._event_id, self._active_until, None)
        # Validate the recovery hold before the fixed-window expiry path. The
        # expiry path may extend a Teacher window, so malformed producer data
        # must never be able to bypass the normal hold validation below.
        recovery_hold_values = None
        if static_recovery_hold is not None:
            if not isinstance(static_recovery_hold, Mapping):
                raise ValueError("invalid static-obstacle recovery hold")
            obstacle_id = static_recovery_hold.get("obstacle_id")
            distance = _number(static_recovery_hold.get("forward_distance_m"),
                               "static obstacle distance")
            reserve = _number(static_recovery_hold.get("recovery_reserve_m"),
                              "static obstacle recovery reserve")
            if (isinstance(obstacle_id, bool) or not isinstance(obstacle_id, int)
                    or obstacle_id < 0 or distance <= 0 or reserve <= 0
                    or distance > reserve):
                raise ValueError("invalid static-obstacle recovery hold")
            recovery_hold_values = (obstacle_id, distance, reserve)
        if self._max_curvature is None:
            self._max_curvature = _vehicle_curvature_limit(ego_actor)
        if self._active_until is not None:
            if ((recovery_hold_values is not None or static_recovery_pending)
                    and teacher_throttle > 0.0 and teacher_brake == 0.0):
                # A Student frame at the edge of a still-active validated
                # detour lets the native Student controller overwrite the
                # borrowed route before the Teacher has cleared it. Keep the
                # same event and renew one window until the Teacher is safe to
                # hand back. This does not alter either controller.
                self._active_until = now + self.config.duration_seconds
                self._student_motion.clear()
                self._speed_gap.clear()
                return TakeoverDecision("teacher", self._event_id,
                                        self._active_until, None)
            # Return one explicit Student frame only after the static recovery
            # state is no longer active, or while the Teacher is holding brake.
            self._active_until = None
            self._event_id = None
            self._student_motion.clear()
            self._speed_gap.clear()
            return TakeoverDecision("student", None, None, None)
        trigger = _collision_trigger(
            student_plan, ego_actor, actor_state, self.config, self._max_curvature)
        if trigger is None:
            trigger = _drivable_area_trigger(ego_actor, self.config)
        if trigger is None:
            trigger = _red_light_trigger(
                student_plan, ego_actor, bound_signal=bound_signal,
                max_curvature=self._max_curvature)
        if trigger is None and forced_motion_escape is not None:
            # A native full-brake rollout hits a car under a verified live
            # official override; Teacher has independently validated an escape.
            # This is an avoidance request, not a fabricated Student violation.
            escape = forced_motion_escape
            if (escape.get("source") != "verified_official_running_node"
                    or escape.get("native_execution_validated") is not True
                    or escape.get("braking_can_decelerate") is not False
                    or _number(escape["remaining_seconds"], "force remaining") <= 0
                    or _number(escape["speed_mps"], "force speed") <= 0
                    or escape.get("ego_actor_id") != ego_actor.id
                    or not str(escape.get("braking_blocker", "")).startswith("collision actor=")):
                raise ValueError("invalid forced-motion escape request")
            trigger = TriggerDecision("forced_motion_avoidance", dict(escape))
        if (trigger is None
                and student_throttle >= self.config.control_conflict_student_throttle
                and student_brake == 0.0
                and teacher_brake >= self.config.control_conflict_teacher_brake
                and teacher_throttle == 0.0):
            # A nonzero trajectory can still execute as a full native brake.
            # The same-frame actuator output is the Teacher stop decision;
            # an unexecuted displacement cannot exempt a real conflict.
            trigger = TriggerDecision("control_conflict", {
                "student_throttle": student_throttle,
                "teacher_brake": teacher_brake,
            })
        if static_recovery_pending:
            trigger = trigger or TriggerDecision("static_route_recovery", {
                "reason": "validated_static_route_reanchor_pending",
            })
        obstacle_id = None
        if recovery_hold_values is not None:
            obstacle_id, distance, reserve = recovery_hold_values
            plan, _ = _plan_points(student_plan)
            planned_speed = float(2.0 * np.linalg.norm(np.diff(plan, axis=0), axis=1).mean())
            velocity = ego_actor.get_velocity()
            actual_speed = math.hypot(
                _number(velocity.x, "ego velocity x"),
                _number(velocity.y, "ego velocity y"))
            if (max(planned_speed, actual_speed) > self.config.student_progress_epsilon_mps
                    or (teacher_throttle > 0.0 and teacher_brake == 0.0)):
                trigger = trigger or TriggerDecision("static_obstacle_recovery", {
                    "obstacle_id": obstacle_id,
                    "forward_distance_m": distance,
                    "recovery_reserve_m": reserve,
                })

        student_progress = self._observed_student_progress(now, ego_actor)
        # Use actual displacement over the Student's two-second window.
        # Small throttle/speed pulses must not erase prolonged lack of progress.
        # Only the executed controller output establishes Teacher propulsion:
        # a nonzero planned displacement may still fall inside its brake deadband.
        if (student_progress is not None
                and student_progress <= self.config.student_progress_epsilon_mps
                and teacher_throttle > 0.0 and teacher_brake == 0.0):
            trigger = trigger or TriggerDecision("stagnation", {
                "student_progress_mps": student_progress,
                "teacher_throttle": teacher_throttle,
                "teacher_brake": teacher_brake,
                "duration_seconds": self.config.stagnation_seconds,
            })
        if teacher_throttle > 0.0 and teacher_brake == 0.0 and teacher_plan is not None:
            speed_gap = self._sustained_speed_gap(now, student_plan, teacher_plan)
            if speed_gap is not None and speed_gap >= self.config.teacher_speed_gap_mps:
                trigger = trigger or TriggerDecision("progress_deficit", {
                    "teacher_minus_student_desired_speed_mps": speed_gap,
                    "duration_seconds": self.config.stagnation_seconds,
                })
        else:
            self._speed_gap.clear()

        if (trigger is not None and static_recovery_hold is not None
                and (trigger.trigger_type == "static_obstacle_recovery"
                     or (trigger.trigger_type == "predicted_collision"
                         and trigger.details.get("actor_id") == obstacle_id))
                and actual_speed <= self.config.student_progress_epsilon_mps
                and student_throttle == 0.0 and student_brake == 1.0
                and teacher_throttle == 0.0 and teacher_brake == 1.0):
            # A latent Student trajectory is not executed while its native
            # PID is already holding the stationary ego at full brake. The
            # Teacher has exactly the same longitudinal output and no recovery
            # propulsion; another window would only reset the event counter.
            # Actual Student propulsion/motion and a Teacher executable restart
            # still enter the ordinary risk and recovery gates above.
            self._suppressed_trigger = {
                "reason": "stationary_full_brake_without_recovery",
                "trigger_type": trigger.trigger_type,
                "obstacle_id": obstacle_id,
            }
            trigger = None

        if trigger is None:
            return TakeoverDecision("student", None, None, None)
        self._next_event_id += 1
        self._event_id = self._next_event_id
        self._active_until = now + self.config.duration_seconds
        # A new Student interval begins after release. Teacher-controlled time,
        # including waiting or motion, cannot count toward Student stagnation.
        self._student_motion.clear()
        self._speed_gap.clear()
        return TakeoverDecision("teacher", self._event_id, self._active_until, trigger)
