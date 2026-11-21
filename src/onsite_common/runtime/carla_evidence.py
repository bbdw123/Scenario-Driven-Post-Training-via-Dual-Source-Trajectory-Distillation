"""Live no-render CARLA event and full-route progress providers for rails."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import threading
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

CollisionSensorFactory = Callable[[Any, Any, Callable[[Any], None]], Any]

def _f(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError("{} must be finite".format(name))
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be finite".format(name)) from exc
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(name))
    return result

def _xy(value: Any, name: str) -> Tuple[float, float]:
    if isinstance(value, Mapping):
        return _f(value.get("x"), name + ".x"), _f(value.get("y"), name + ".y")
    return _f(getattr(value, "x", None), name + ".x"), _f(getattr(value, "y", None), name + ".y")

def _xyz(value: Any, name: str) -> Tuple[float, float, float]:
    if isinstance(value, Mapping):
        return (_f(value.get("x"), name + ".x"), _f(value.get("y"), name + ".y"), _f(value.get("z"), name + ".z"))
    return (_f(getattr(value, "x", None), name + ".x"), _f(getattr(value, "y", None), name + ".y"), _f(getattr(value, "z", None), name + ".z"))

def _actor_id(actor: Any) -> int:
    try:
        value = int(getattr(actor, "id", None))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("CARLA actor ID is unavailable") from exc
    if value <= 0:
        raise RuntimeError("CARLA actor ID must be positive")
    return value

def _actors(world: Any) -> List[Any]:
    getter = getattr(world, "get_actors", None)
    if not callable(getter):
        raise RuntimeError("CARLA world actor API is unavailable")
    try:
        return list(getter())
    except Exception as exc:
        raise RuntimeError("CARLA world actor enumeration failed") from exc

@dataclass(frozen=True)
class RouteProjection:
    progress_m: float
    lateral_distance_m: float
    segment_index: int

class PolylineRoute:
    """Project onto every nonzero segment of a verified route polyline."""
    def __init__(self, route_geometry: Mapping[str, Any]) -> None:
        if not isinstance(route_geometry, Mapping):
            raise ValueError("route_geometry must be a mapping")
        values = route_geometry.get("waypoint_xyz", route_geometry.get("waypoint_xy"))
        if values is None:
            raise ValueError("route geometry lacks waypoint_xyz")
        if callable(getattr(values, "tolist", None)):
            values = values.tolist()
        rows = []
        for index, value in enumerate(list(values)):
            if callable(getattr(value, "tolist", None)):
                value = value.tolist()
            if not isinstance(value, Sequence) or len(value) < 2:
                raise ValueError("route waypoint {} is invalid".format(index))
            rows.append((_f(value[0], "route x"), _f(value[1], "route y")))
        if len(rows) < 2:
            raise ValueError("route requires at least two waypoints")
        segments, cumulative = [], 0.0
        for start, end in zip(rows, rows[1:]):
            length = math.hypot(end[0] - start[0], end[1] - start[1])
            if length <= 1e-9:
                continue
            segments.append((start, end, cumulative, length))
            cumulative += length
        if not segments:
            raise ValueError("route has no nonzero segment")
        self._segments = tuple(segments)
        self.total_length_m = cumulative

    def project_xy(self, x: Any, y: Any) -> RouteProjection:
        x, y = _f(x, "ego x"), _f(y, "ego y")
        best = (float("inf"), 0.0, -1)
        for index, (start, end, cumulative, length) in enumerate(self._segments):
            dx, dy = end[0] - start[0], end[1] - start[1]
            fraction = ((x - start[0]) * dx + (y - start[1]) * dy) / (length * length)
            fraction = max(0.0, min(1.0, fraction))
            qx, qy = start[0] + fraction * dx, start[1] + fraction * dy
            distance = math.hypot(x - qx, y - qy)
            if distance < best[0]:
                best = (distance, cumulative + fraction * length, index)
        if best[2] < 0:
            raise RuntimeError("route projection failed")
        return RouteProjection(best[1], best[0], best[2])

    def project_actor(self, actor: Any) -> RouteProjection:
        getter = getattr(actor, "get_location", None)
        if not callable(getter):
            raise RuntimeError("ego location API is unavailable")
        return self.project_xy(*_xy(getter(), "ego location"))

    def project_observation(self, observation: Any) -> RouteProjection:
        state = getattr(observation, "actor_state", None)
        if not isinstance(state, Mapping):
            raise RuntimeError("observation actor_state is unavailable")
        rows = state.get("actors")
        if not isinstance(rows, Sequence):
            raise RuntimeError("observation actor rows are unavailable")
        ego = [r for r in rows if isinstance(r, Mapping) and r.get("is_ego") is True]
        if len(ego) != 1 or not isinstance(ego[0].get("location"), Mapping):
            raise RuntimeError("observation must contain exactly one ego location")
        loc = ego[0]["location"]
        return self.project_xy(loc.get("x"), loc.get("y"))

@dataclass(frozen=True)
class CarlaEvidenceConfig:
    route_departure_tolerance_m: float = 3.0
    route_completion_tolerance_m: float = 2.0
    blocked_speed_mps: float = 0.1
    blocked_duration_seconds: float = 3.0
    blocked_progress_epsilon_m: float = 0.05
    signal_lookahead_m: float = 40.0
    collision_margin_m: float = 0.0
    def __post_init__(self) -> None:
        for name in ("route_departure_tolerance_m", "route_completion_tolerance_m", "blocked_speed_mps", "blocked_duration_seconds", "blocked_progress_epsilon_m", "signal_lookahead_m"):
            if _f(getattr(self, name), name) <= 0:
                raise ValueError(name + " must be positive")
        if _f(self.collision_margin_m, "collision_margin_m") < 0:
            raise ValueError("collision_margin_m must be nonnegative")

class CarlaRouteProgressProvider:
    def __init__(self, route_geometry: Mapping[str, Any]) -> None:
        self.route = PolylineRoute(route_geometry)
    def __call__(self, observation: Any) -> float:
        return float(self.route.project_observation(observation).progress_m)
    def project_actor(self, actor: Any) -> RouteProjection:
        return self.route.project_actor(actor)

def _obb(actor: Any) -> Tuple[Any, ...]:
    transform = getattr(actor, "get_transform", None)
    box = getattr(actor, "bounding_box", None)
    if not callable(transform) or box is None or getattr(box, "extent", None) is None:
        raise RuntimeError("actor OBB API is unavailable")
    tf = transform()
    loc, rot = getattr(tf, "location", None), getattr(tf, "rotation", None)
    center = _xy(loc, "actor location")
    yaw = math.radians(_f(getattr(rot, "yaw", None), "actor yaw"))
    ext = getattr(box, "extent")
    half = (_f(getattr(ext, "x", None), "bbox extent x"), _f(getattr(ext, "y", None), "bbox extent y"))
    height = _f(getattr(ext, "z", None), "bbox extent z")
    if min(half) <= 0 or height < 0:
        raise RuntimeError("actor OBB extents are invalid")
    offset = getattr(box, "location", None)
    if offset is not None:
        ox, oy = _xy(offset, "bbox offset")
        c, s = math.cos(yaw), math.sin(yaw)
        center = (center[0] + c * ox - s * oy, center[1] + s * ox + c * oy)
    brot = getattr(box, "rotation", None)
    byaw = 0.0 if brot is None else math.radians(_f(getattr(brot, "yaw", None), "bbox yaw"))
    return center, yaw + byaw, half, height

def _overlap(a: Tuple[Any, ...], b: Tuple[Any, ...], margin: float) -> bool:
    def axes(angle):
        return ((math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle)))
    ac, ah, ae, _ = a
    bc, bh, be, _ = b
    aa, ba = axes(ah), axes(bh)
    delta = (bc[0] - ac[0], bc[1] - ac[1])
    for axis in aa + ba:
        ar = ae[0] * abs(axis[0] * aa[0][0] + axis[1] * aa[0][1]) + ae[1] * abs(axis[0] * aa[1][0] + axis[1] * aa[1][1])
        br = be[0] * abs(axis[0] * ba[0][0] + axis[1] * ba[0][1]) + be[1] * abs(axis[0] * ba[1][0] + axis[1] * ba[1][1])
        if abs(delta[0] * axis[0] + delta[1] * axis[1]) > ar + br + margin:
            return False
    return True

def _vertical_overlap(a: Any, b: Any) -> bool:
    def values(actor):
        loc, ext = actor.get_location(), getattr(getattr(actor, "bounding_box", None), "extent", None)
        if ext is None:
            raise RuntimeError("actor vertical collision geometry API is unavailable")
        return _f(getattr(loc, "z", None), "actor z"), _f(getattr(ext, "z", None), "actor half height")
    az, ah = values(a)
    bz, bh = values(b)
    return abs(az - bz) <= ah + bh + 0.5

def _state_name(value: Any) -> str:
    raw = getattr(value, "name", None)
    if raw is None:
        raw = str(value).split(".")[-1]
    result = str(raw).lower()
    if result not in ("red", "yellow", "green", "off"):
        raise RuntimeError("unsupported traffic-light state {}".format(raw))
    return result

def _map_waypoint(world: Any, location: Any) -> Any:
    world_map = getattr(world, "get_map", lambda: None)()
    getter = getattr(world_map, "get_waypoint", None)
    if not callable(getter):
        raise RuntimeError("CARLA map waypoint API is unavailable")
    try:
        return getter(location, project_to_road=False)
    except TypeError:
        return getter(location)

def _stop_lines(world: Any, ego: Any, lookahead: float):
    getter = getattr(world, "get_traffic_lights", None)
    lights = list(getter()) if callable(getter) else [a for a in _actors(world) if str(getattr(a, "type_id", "")).startswith("traffic.traffic_light")]
    if not lights:
        return []
    waypoint = _map_waypoint(world, ego.get_location())
    if waypoint is None:
        raise RuntimeError("CARLA ego lane waypoint is unavailable for signal evidence")
    lane = (getattr(waypoint, "road_id", None), getattr(waypoint, "lane_id", None))
    ego_loc = ego.get_location()
    lines = []
    for light in lights:
        get_state, get_stops = getattr(light, "get_state", None), getattr(light, "get_stop_waypoints", None)
        if not callable(get_state) or not callable(get_stops):
            raise RuntimeError("traffic-light state/stop-waypoint API is unavailable")
        state = _state_name(get_state())
        for stop in list(get_stops()):
            if (getattr(stop, "road_id", None), getattr(stop, "lane_id", None)) != lane:
                continue
            tf = getattr(stop, "transform", None)
            point, rotation = getattr(tf, "location", None), getattr(tf, "rotation", None)
            if point is None or rotation is None:
                raise RuntimeError("traffic-light stop geometry is unavailable")
            xy = _xy(point, "stop line")
            angle = math.radians(_f(getattr(rotation, "yaw", None), "stop-line yaw"))
            forward = (math.cos(angle), math.sin(angle))
            delta = (xy[0] - ego_loc.x, xy[1] - ego_loc.y)
            if math.hypot(*delta) > lookahead:
                continue
            width = _f(getattr(stop, "lane_width", None), "stop-line lane width")
            if width <= 0:
                raise RuntimeError("stop-line lane width must be positive")
            lines.append((light, state, xy, forward, -width / 2.0, width / 2.0))
    return lines

def _body_points(actor: Any):
    center, heading, ext, _ = _obb(actor)
    forward, right = (math.cos(heading), math.sin(heading)), (-math.sin(heading), math.cos(heading))
    return tuple((center[0] + sx * ext[0] * forward[0] + sy * ext[1] * right[0], center[1] + sx * ext[0] * forward[1] + sy * ext[1] * right[1]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)))

def _crossed_points(before, after, point, forward, low, high) -> bool:
    right = (-forward[1], forward[0])
    for a, b in zip(before, after):
        da = (a[0] - point[0]) * forward[0] + (a[1] - point[1]) * forward[1]
        db = (b[0] - point[0]) * forward[0] + (b[1] - point[1]) * forward[1]
        if not da <= 0 < db:
            continue
        ratio = -da / (db - da)
        x, y = a[0] + ratio * (b[0] - a[0]), a[1] + ratio * (b[1] - a[1])
        lateral = (x - point[0]) * right[0] + (y - point[1]) * right[1]
        if low <= lateral <= high:
            return True
    return False

class CarlaEvidenceProvider:
    """Live events plus full-route projection; no proxy score or CARLA tick."""
    def __init__(self, route_geometry: Mapping[str, Any], *, config: CarlaEvidenceConfig = CarlaEvidenceConfig(), collision_sensor_factory: Optional[CollisionSensorFactory] = None) -> None:
        self.config, self.progress = config, CarlaRouteProgressProvider(route_geometry)
        self.route = self.progress.route
        self._sensor_factory = collision_sensor_factory
        self._sensor = self._sensor_world = self._sensor_ego_id = None
        self._queue, self._lock = deque(), threading.Lock()
        self._sensor_error = None
        self.reset()

    def reset(self, *_args: Any, **_kwargs: Any) -> None:
        with self._lock:
            self._queue.clear()
        if self._sensor is not None:
            destroy = getattr(self._sensor, "destroy", None)
            if callable(destroy):
                destroy()
        self._sensor = self._sensor_world = self._sensor_ego_id = None
        self._previous_points = None
        self._previous_frame = self._previous_progress = None
        self._previous_light_states = {}
        self._overlaps = set()
        self._blocked_since = self._blocked_reported = None
        self._completion_reported = False

    def __call__(self, world: Any, ego: Any, frame: int) -> Sequence[Mapping[str, Any]]:
        self._ensure_sensor(world, ego)
        projection = self.progress.project_actor(ego)
        events = []
        if projection.lateral_distance_m > self.config.route_departure_tolerance_m:
            events.append({"type": "route_departure", "hard_safety_violation": True, "lateral_distance_m": projection.lateral_distance_m, "route_progress_m": projection.progress_m, "frame": int(frame)})
        if not self._completion_reported and self.route.total_length_m - projection.progress_m <= self.config.route_completion_tolerance_m and projection.lateral_distance_m <= self.config.route_departure_tolerance_m:
            events.append({"type": "route_complete", "route_complete": True, "route_progress_m": projection.progress_m, "frame": int(frame)})
            self._completion_reported = True
        overlaps = self._find_overlaps(world, ego)
        for _, other_id in sorted(overlaps - self._overlaps):
            events.append({"type": "collision", "hard_safety_violation": True, "source": "actor_overlap", "ego_actor_id": _actor_id(ego), "other_actor_id": other_id, "frame": int(frame)})
        self._overlaps = overlaps
        events.extend(self._sensor_events())
        lines = _stop_lines(world, ego, self.config.signal_lookahead_m)
        events.extend(self._red_events(_body_points(ego), lines))
        blocked = self._blocked(world, ego, projection, lines)
        if blocked is not None:
            events.append(blocked)
        self._previous_points, self._previous_frame = _body_points(ego), int(frame)
        snapshot = getattr(world, "get_snapshot", None)
        if not callable(snapshot):
            raise RuntimeError("CARLA snapshot API is unavailable")
        stamp = snapshot()
        self._previous_time = _f(getattr(getattr(stamp, "timestamp", None), "elapsed_seconds", None), "CARLA elapsed time")
        self._previous_progress = projection.progress_m
        return tuple(events)

    def _find_overlaps(self, world: Any, ego: Any):
        ego_id, ego_box, result = _actor_id(ego), _obb(ego), set()
        for actor in _actors(world):
            if _actor_id(actor) == ego_id:
                continue
            if not str(getattr(actor, "type_id", "")).startswith(("vehicle.", "walker.", "static.")):
                continue
            if _vertical_overlap(ego, actor) and _overlap(ego_box, _obb(actor), self.config.collision_margin_m):
                result.add((ego_id, _actor_id(actor)))
        return result

    def _ensure_sensor(self, world: Any, ego: Any):
        if self._sensor_factory is None:
            return
        key = _actor_id(ego)
        if self._sensor is not None and self._sensor_world is world and self._sensor_ego_id == key:
            return
        sensor = self._sensor_factory(world, ego, self._on_collision)
        if sensor is None:
            raise RuntimeError("collision sensor factory returned no sensor")
        self._sensor, self._sensor_world, self._sensor_ego_id = sensor, world, key

    def _on_collision(self, event: Any):
        frame, other = getattr(event, "frame", None), getattr(getattr(event, "other_actor", None), "id", None)
        try:
            if isinstance(frame, bool) or int(frame) < 0 or int(frame) != frame:
                raise ValueError("collision event frame is invalid")
            if isinstance(other, bool) or int(other) <= 0 or int(other) != other:
                raise ValueError("collision event other actor ID is invalid")
            row = (int(frame), int(other))
        except (TypeError, ValueError) as exc:
            with self._lock:
                self._sensor_error = RuntimeError(str(exc))
            return
        with self._lock:
            self._queue.append(row)

    def _sensor_events(self):
        with self._lock:
            error, rows = self._sensor_error, list(self._queue)
            self._sensor_error = None
            self._queue.clear()
        if error is not None:
            raise error
        return tuple({"type": "collision", "hard_safety_violation": True, "source": "collision_sensor", "sensor_frame": frame, "other_actor_id": other} for frame, other in rows)

    def _red_events(self, current_points, lines):
        if self._previous_points is None:
            self._previous_light_states = {_actor_id(light): state for light, state, *_ in lines}
            return ()
        events = []
        for light, state, point, forward, low, high in lines:
            identifier = _actor_id(light)
            if (self._previous_light_states.get(identifier) == "red" and
                    _crossed_points(self._previous_points, current_points,
                                    point, forward, low, high)):
                events.append({
                    "type": "red_light_violation",
                    "hard_safety_violation": True,
                    "traffic_light_id": identifier,
                    "frame": self._previous_frame,
                })
            self._previous_light_states[identifier] = state
        return tuple(events)

    def _blocked(self, world: Any, ego: Any, projection: RouteProjection, lines):
        snapshot, velocity = getattr(world, "get_snapshot", None), getattr(ego, "get_velocity", None)
        if not callable(snapshot) or not callable(velocity):
            raise RuntimeError("blocked criterion requires snapshot and velocity APIs")
        stamp = snapshot()
        now = _f(getattr(getattr(stamp, "timestamp", None), "elapsed_seconds", None), "CARLA elapsed time")
        vx, vy, _ = _xyz(velocity(), "ego velocity")
        speed = math.hypot(vx, vy)
        delta = 0.0 if self._previous_progress is None else projection.progress_m - self._previous_progress
        legal_wait = any(state == "red" and (point[0] - ego.get_location().x) * forward[0] + (point[1] - ego.get_location().y) * forward[1] >= -1.0 for _, state, point, forward, _, _ in lines)
        stalled = speed <= self.config.blocked_speed_mps and abs(delta) <= self.config.blocked_progress_epsilon_m
        if stalled and not legal_wait:
            if self._blocked_since is None:
                self._blocked_since = now
            if self._blocked_reported is None and now - self._blocked_since >= self.config.blocked_duration_seconds:
                self._blocked_reported = now
                return {"type": "blocked", "blocked_seconds": now - self._blocked_since, "speed_mps": speed, "route_progress_m": projection.progress_m}
        else:
            self._blocked_since = self._blocked_reported = None
        return None

__all__ = ["CarlaEvidenceConfig", "CarlaEvidenceProvider", "CarlaRouteProgressProvider", "PolylineRoute", "RouteProjection"]
