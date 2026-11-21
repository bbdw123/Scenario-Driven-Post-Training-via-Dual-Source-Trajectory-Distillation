"""Read-only, model-neutral CARLA world facts for a canonical 20 Hz frame.

Missing optional CARLA streams remain unavailable with a reason. This
observer never advances the world, applies control, or fabricates road/lane or
traffic-light association.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ...data_contract.raw.map_assets import (
    require_official_map_name, require_official_opendrive_pin, require_route_map_asset,
    canonical_map_asset, store_opendrive)
from ...data_contract.raw.map_provenance import data_project_root

import numpy as np


@dataclass(frozen=True)
class WorldObservation:
    world_frame: int
    carla_elapsed_seconds: float
    actor_state: Optional[Mapping[str, Any]]
    traffic_control: Optional[Mapping[str, Any]]
    traffic_static: Optional[Sequence[Mapping[str, Any]]]
    route_geometry: Optional[Mapping[str, np.ndarray]]
    map_reference: Optional[Mapping[str, Any]]
    unavailable: Mapping[str, str]


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("{} must be a nonnegative integer".format(label))
    return int(value)


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError("{} must be finite numeric".format(label))
    return float(value)


def _xyz(value: Any, label: str) -> dict[str, float]:
    return {axis: _number(getattr(value, axis, None), label + "." + axis)
            for axis in ("x", "y", "z")}


def _rotation(value: Any, label: str) -> dict[str, float]:
    return {axis: _number(getattr(value, axis, None), label + "." + axis)
            for axis in ("roll", "pitch", "yaw")}


def _pose(transform: Any, label: str) -> tuple[dict[str, float], dict[str, float]]:
    if transform is None:
        raise ValueError("{} transform unavailable".format(label))
    return _xyz(getattr(transform, "location", None), label + ".location"), _rotation(
        getattr(transform, "rotation", None), label + ".rotation")


def _actor_record(actor: Any, ego_id: int, world_frame: int, carla_map: Any) -> dict[str, Any]:
    actor_id = _integer(getattr(actor, "id", None), "actor ID")
    type_id = getattr(actor, "type_id", None)
    if not isinstance(type_id, str) or not type_id:
        raise ValueError("actor {} missing type_id".format(actor_id))
    semantic = "vehicle" if type_id.startswith("vehicle.") else "walker"
    location, rotation = _pose(actor.get_transform(), "actor {}".format(actor_id))
    velocity = _xyz(actor.get_velocity(), "actor {} velocity".format(actor_id))
    box = getattr(actor, "bounding_box", None)
    if box is None:
        raise ValueError("actor {} bounding box unavailable".format(actor_id))
    extent = _xyz(getattr(box, "extent", None), "actor {} bbox extent".format(actor_id))
    if any(value <= 0 for value in extent.values()):
        raise ValueError("actor {} bbox extents must be positive".format(actor_id))
    record = {
        "world_frame": world_frame, "actor_id": actor_id,
        "type_id": type_id, "semantic_class": semantic, "is_ego": actor_id == ego_id,
        "location": location, "rotation": rotation, "velocity": velocity,
        "bounding_box": {
            "location": _xyz(getattr(box, "location", None), "actor {} bbox center".format(actor_id)),
            "rotation": _rotation(getattr(box, "rotation", None), "actor {} bbox rotation".format(actor_id)),
            "extent": extent,
        },
    }
    for method, key in (("get_acceleration", "acceleration"),
                        ("get_angular_velocity", "angular_velocity")):
        getter = getattr(actor, method, None)
        if callable(getter):
            record[key] = _xyz(getter(), "actor {} {}".format(actor_id, key))
        else:
            record[key + "_available"] = False
            record[key + "_unavailable_reason"] = "CARLA actor lacks " + method
    if carla_map is None or not callable(getattr(carla_map, "get_waypoint", None)):
        record["lane_association_available"] = False
        record["lane_association_unavailable_reason"] = "CARLA map waypoint API unavailable"
    else:
        waypoint = carla_map.get_waypoint(actor.get_location(), project_to_road=False)
        if waypoint is None:
            record["lane_association_available"] = False
            record["lane_association_unavailable_reason"] = "actor is not on an identified lane"
        else:
            lane = getattr(waypoint, "lane_id", None)
            if isinstance(lane, bool) or not isinstance(lane, Integral):
                raise ValueError("actor {} lane_id must be integral".format(actor_id))
            record.update({
                "lane_association_available": True,
                "road_id": _integer(getattr(waypoint, "road_id", None), "actor road_id"),
                "lane_id": int(lane),
                "section_id": _integer(getattr(waypoint, "section_id", None), "actor section_id"),
            })
            junction_id = getattr(waypoint, "junction_id", None)
            if junction_id is None or junction_id == -1:
                record["junction_id_available"] = False
                record["junction_id_unavailable_reason"] = (
                    "CARLA waypoint reports no junction" if junction_id == -1
                    else "CARLA waypoint lacks junction_id")
            else:
                record["junction_id"] = _integer(junction_id, "actor junction_id")
    return record


def _actor_state(actors: Sequence[Any], ego_id: int, frame: int, carla_map: Any) -> Mapping[str, Any]:
    records = []
    for actor in actors:
        type_id = getattr(actor, "type_id", "")
        if getattr(actor, "id", None) == ego_id or (
                isinstance(type_id, str) and type_id.startswith(("vehicle.", "walker."))):
            records.append(_actor_record(actor, ego_id, frame, carla_map))
    records.sort(key=lambda record: record["actor_id"])
    ids = [record["actor_id"] for record in records]
    if not records or ego_id not in ids or len(ids) != len(set(ids)):
        raise ValueError("actor stream requires one unique ego and unique actor IDs")
    return {"world_frame": frame, "actors": records}


def _traffic_static(actors: Sequence[Any]) -> list[dict[str, Any]]:
    """Capture immutable traffic-light geometry once per episode."""
    records = []
    for actor in actors:
        type_id = getattr(actor, "type_id", "")
        if not isinstance(type_id, str) or not type_id.startswith("traffic.traffic_light"):
            continue
        light_id = _integer(getattr(actor, "id", None), "traffic light ID")
        location, rotation = _pose(actor.get_transform(), "light {}".format(light_id))
        trigger = getattr(actor, "trigger_volume", None)
        if trigger is None:
            raise ValueError("traffic light {} trigger volume unavailable".format(light_id))
        records.append({
            "traffic_light_id": light_id,
            "location": location,
            "rotation": rotation,
            "trigger_volume": {
                "location": _xyz(getattr(trigger, "location", None), "light trigger location"),
                "rotation": _rotation(getattr(trigger, "rotation", None), "light trigger rotation"),
                "extent": _xyz(getattr(trigger, "extent", None), "light trigger extent"),
            },
        })
    records.sort(key=lambda light: light["traffic_light_id"])
    ids = [light["traffic_light_id"] for light in records]
    if len(ids) != len(set(ids)):
        raise ValueError("traffic light IDs must be unique")
    return records


def _traffic_state(actors: Sequence[Any], ego: Any, frame: int,
                   static_lights: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Capture dynamic state and expose the legacy full mapping in memory."""
    affecting = None
    getter = getattr(ego, "get_traffic_light", None)
    if callable(getter):
        affecting = getter()
    affecting_id = None if affecting is None else _integer(
        getattr(affecting, "id", None), "ego affecting light ID")
    light_actors = {}
    for actor in actors:
        type_id = getattr(actor, "type_id", "")
        if isinstance(type_id, str) and type_id.startswith("traffic.traffic_light"):
            light_id = _integer(getattr(actor, "id", None), "traffic light ID")
            if light_id in light_actors:
                raise ValueError("traffic light IDs must be unique")
            light_actors[light_id] = actor
    static_ids = [int(light["traffic_light_id"]) for light in static_lights]
    if set(light_actors) != set(static_ids):
        raise ValueError("traffic light actor set changed during the episode")
    lights = []
    for static in static_lights:
        light_id = int(static["traffic_light_id"])
        actor = light_actors[light_id]
        state = actor.get_state() if callable(
            getattr(actor, "get_state", None)) else getattr(actor, "state", None)
        name = getattr(state, "name", None)
        if name is None and state is not None:
            name = str(state).split(".")[-1]
        if not isinstance(name, str) or not name:
            raise ValueError("traffic light {} state unavailable".format(light_id))
        record = dict(static)
        record.update({
            "state": name.lower(),
            "affects_ego_available": affecting_id == light_id,
            "affects_ego": True if affecting_id == light_id else None,
            "affects_ego_unavailable_reason": None if affecting_id == light_id
                                            else "CARLA did not identify this light as affecting ego",
        })
        lights.append(record)
    if affecting_id is not None and affecting_id not in light_actors:
        raise ValueError("ego affecting light not found in world actor snapshot")
    return {"world_frame": frame, "lights": lights}


def _route_geometry(route_plan: Sequence[Any], carla_map: Any) -> Mapping[str, np.ndarray]:
    if not isinstance(route_plan, (list, tuple)) or len(route_plan) < 2:
        raise ValueError("route plan requires at least two official waypoints")
    positions, yaws, road_ids, lane_ids, commands = [], [], [], [], []
    for index, item in enumerate(route_plan):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("route item {} requires (waypoint/transform, command)".format(index))
        point, command = item
        if hasattr(point, "location") and hasattr(point, "rotation"):
            transform = point
        else:
            transform = getattr(point, "transform", None)
        xyz, rotation = _pose(transform, "route {}".format(index))
        waypoint = point if hasattr(point, "road_id") and hasattr(point, "lane_id") else None
        if waypoint is None and carla_map is not None and callable(getattr(carla_map, "get_waypoint", None)):
            waypoint = carla_map.get_waypoint(transform.location, project_to_road=False)
        if waypoint is None:
            raise ValueError("route {} road/lane association unavailable".format(index))
        numeric_command = getattr(command, "value", command)
        positions.append([xyz[axis] for axis in ("x", "y", "z")])
        yaws.append(rotation["yaw"])
        road_ids.append(_integer(getattr(waypoint, "road_id", None), "route road_id"))
        lane = getattr(waypoint, "lane_id", None)
        if isinstance(lane, bool) or not isinstance(lane, Integral):
            raise ValueError("route lane_id must be integral")
        lane_ids.append(int(lane))
        commands.append(_integer(numeric_command, "route command"))
    return {
        "waypoint_xyz": np.asarray(positions, dtype=np.float64),
        "waypoint_yaw": np.asarray(yaws, dtype=np.float64),
        "road_id": np.asarray(road_ids, dtype=np.int64),
        "lane_id": np.asarray(lane_ids, dtype=np.int64),
        "command": np.asarray(commands, dtype=np.int64),
    }


def _map_reference(carla_map: Any, carla_version: Optional[str],
                   map_asset_root: Optional[Path], route_id: Optional[str] = None) -> Mapping[str, Any]:
    name = getattr(carla_map, "name", None)
    opendrive = carla_map.to_opendrive() if callable(getattr(carla_map, "to_opendrive", None)) else None
    if not isinstance(name, str) or not name or not isinstance(opendrive, str) or not opendrive:
        raise ValueError("CARLA map name/OpenDRIVE source unavailable")
    if carla_version is not None and (not isinstance(carla_version, str) or not carla_version):
        raise ValueError("CARLA version must be an explicit nonempty string")
    encoded = opendrive.encode("utf-8")
    reference = {
        "map_name": name,
        "opendrive_sha256": hashlib.sha256(encoded).hexdigest(),
        "opendrive_bytes": len(encoded),
        "carla_version": carla_version,
        "carla_version_available": carla_version is not None,
    }
    if map_asset_root is not None:
        try:
            project_root = data_project_root(map_asset_root)
            if project_root is None:
                project_root = Path(__file__).resolve().parents[4]
            if route_id is not None:
                require_route_map_asset(project_root, name, require_official_map_name(name), route_id)
            elif canonical_map_asset(name).startswith("/Game/Carla/"):
                raise ValueError("native CARLA map requires its exact official B route pin")
            require_official_opendrive_pin(project_root, name, reference["opendrive_sha256"])
            reference.update(store_opendrive(map_asset_root, opendrive))
        except ValueError as exc:
            raise RuntimeError("OpenDRIVE map asset integrity failure") from exc
    return reference


class CarlaWorldObserver:
    """Read CARLA world facts; route/map are cached once per episode."""

    def __init__(self, world: Any, ego_actor: Any, *,
                 route_plan: Optional[Sequence[Any]] = None,
                 carla_version: Optional[str] = None,
                 map_asset_root: Optional[Path] = None,
                 route_id: Optional[str] = None) -> None:
        self.world = world
        self.ego_actor = ego_actor
        self.ego_id = _integer(getattr(ego_actor, "id", None), "ego actor ID")
        self._carla_map = world.get_map() if callable(getattr(world, "get_map", None)) else None
        self._route_geometry = None
        self._map_reference = None
        self._traffic_static: Optional[list[dict[str, Any]]] = None
        self._episode_unavailable = {}
        if route_plan is None:
            self._episode_unavailable["route_geometry"] = "official route plan not supplied"
        else:
            try:
                self._route_geometry = _route_geometry(route_plan, self._carla_map)
            except ValueError as exc:
                self._episode_unavailable["route_geometry"] = str(exc)
        if self._carla_map is None:
            self._episode_unavailable["map_reference"] = "CARLA world map API unavailable"
        else:
            require_official_map_name(getattr(self._carla_map, "name", None))
            try:
                self._map_reference = _map_reference(
                    self._carla_map, carla_version, map_asset_root, route_id)
            except ValueError as exc:
                self._episode_unavailable["map_reference"] = str(exc)

    def observe(self, *, world_frame: int, carla_elapsed_seconds: float) -> WorldObservation:
        frame = _integer(world_frame, "observed world frame")
        elapsed = _number(carla_elapsed_seconds, "observed CARLA elapsed seconds")
        if not callable(getattr(self.world, "get_snapshot", None)):
            raise ValueError("CARLA world snapshot API unavailable")
        snapshot = self.world.get_snapshot()
        snap_frame = _integer(getattr(snapshot, "frame", None), "CARLA snapshot frame")
        snap_time = _number(getattr(getattr(snapshot, "timestamp", None),
                                    "elapsed_seconds", None), "CARLA snapshot time")
        if snap_frame != frame or abs(snap_time - elapsed) > 1e-5:
            raise ValueError("CARLA world snapshot differs from canonical frame/time")
        unavailable = dict(self._episode_unavailable)
        actors = self.world.get_actors() if callable(getattr(self.world, "get_actors", None)) else None
        if actors is None:
            actor_state = traffic = None
            unavailable["actor_state"] = "CARLA world actor API unavailable"
            unavailable["traffic_control"] = "CARLA world actor API unavailable"
        else:
            actors = list(actors)
            try:
                actor_state = _actor_state(actors, self.ego_id, frame, self._carla_map)
            except ValueError as exc:
                actor_state = None
                unavailable["actor_state"] = str(exc)
            try:
                if self._traffic_static is None:
                    self._traffic_static = _traffic_static(actors)
                traffic = _traffic_state(
                    actors, self.ego_actor, frame, self._traffic_static)
            except ValueError as exc:
                traffic = None
                unavailable["traffic_control"] = str(exc)
        return WorldObservation(
            frame, elapsed, actor_state, traffic, self._traffic_static,
            self._route_geometry, self._map_reference, unavailable)
