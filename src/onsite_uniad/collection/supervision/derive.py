"""Recover official collector candidate boxes from immutable 20 Hz observations.

The pinned official prepare_B2D.py still owns visibility, filtering, box
coordinates and trajectory labels. This module supplies its recorded primitive
inputs at frames where the live collector did not write an annotation. The
level-box association follows the pinned collector and is verified against
its retained even-frame annotations before any odd frame can be admitted.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import numpy as np


STATIC_VEHICLE_LABELS = frozenset(("Car", "Bicycle", "Bus", "Motorcycle", "Train", "Truck"))
STATIC_VEHICLE_MARKERS = ("Car", "Truck", "Bus", "Motorcycle", "Bicycle")


def _xy_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)[:2] -
                                np.asarray(b, dtype=np.float64)[:2]))


def _actor_center(actor: Mapping[str, Any]) -> list:
    bbox = actor.get("bbox")
    if bbox is None:
        raise ValueError("official candidate lacks recorded actor bounding box")
    import carla
    pitch, roll, yaw = actor["rotation_pitch_roll_yaw"]
    pose = carla.Transform(
        carla.Location(*actor["location"]),
        carla.Rotation(pitch=pitch, roll=roll, yaw=yaw),
    )
    center = pose.transform(carla.Location(*bbox["center_local"]))
    return [center.x, center.y, center.z]


def _forward_speed(actor: Mapping[str, Any]) -> float:
    pitch, _, yaw = actor["rotation_pitch_roll_yaw"]
    pitch, yaw = np.deg2rad(pitch), np.deg2rad(yaw)
    orientation = np.array([
        np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch),
    ])
    # The pinned collector and SPEED sensor both project velocity forward.
    return float(np.dot(np.array(actor["velocity"]), orientation))


def _candidate(actor: Mapping[str, Any], ego: Mapping[str, Any], category: str,
               box: Mapping[str, Any] = None) -> Dict[str, Any]:
    bbox = actor.get("bbox") if box is None else box
    if bbox is None:
        raise ValueError("candidate {} has no bbox".format(actor["actor_id"]))
    is_level_box = box is not None
    result = {
        "class": category, "id": str(actor["actor_id"]),
        "type_id": actor["type_id"],
        "location": list(bbox["center_local"] if is_level_box else actor["location"]),
        "rotation": list(bbox["rotation_pitch_roll_yaw"] if is_level_box
                         else actor["rotation_pitch_roll_yaw"]),
        "center": list(bbox["center_local"] if is_level_box else _actor_center(actor)),
        "extent": list(bbox["extent"]),
        "distance": _xy_distance(actor["location"], ego["location"]),
    }
    if category == "ego_vehicle":
        result["world2ego"] = actor["world_inverse"]
        result["speed"] = _forward_speed(actor)
    elif category == "vehicle":
        result.update(world2vehicle=actor["world_inverse"], speed=_forward_speed(actor),
                      num_points=-1)
    elif category == "walker":
        result.update(world2ped=actor["world_inverse"], speed=_forward_speed(actor),
                      num_points=-1)
    elif category == "traffic_sign":
        result["world2sign"] = actor["world_inverse"]
    return result


class LevelBoxCatalog:
    """Index immutable static level geometry once per episode."""

    def __init__(self, environment: Sequence[Mapping[str, Any]]):
        self.boxes = {}
        self.centers = {}
        for category, labels in (
            ("TrafficLight", frozenset(("TrafficLight",))),
            ("TrafficSigns", frozenset(("TrafficSigns",))),
            ("vehicle_static", STATIC_VEHICLE_LABELS),
        ):
            boxes = [entry["bbox_world"] for entry in environment
                     if entry["semantic_type"] in labels]
            self.boxes[category] = boxes
            self.centers[category] = np.asarray(
                [box["center_local"] for box in boxes], dtype=np.float64).reshape((-1, 3))

    def nearby(self, category: str, ego_location: Sequence[float]) -> list:
        center = self.centers[category]
        distances = np.linalg.norm(center[:, :2] - np.asarray(ego_location)[:2], axis=1)
        return [self.boxes[category][int(i)] for i in np.flatnonzero(distances < 120.0)]


class LevelBoxMatcher:
    """Associate CARLA actors with the exact stored static level boxes."""

    def __init__(self, catalog: LevelBoxCatalog, ego_location: Sequence[float]):
        self.available = {category: catalog.nearby(category, ego_location)
                          for category in catalog.boxes}

    def take(self, category: str, actor: Mapping[str, Any]):
        pool = self.available[category]
        if not pool:
            return None
        distances = [_xy_distance(actor["location"], box["center_local"]) for box in pool]
        index = int(np.argmin(distances))
        if distances[index] > 20.0:
            return None
        return pool.pop(index)


def _sign_group(actor: Mapping[str, Any]) -> int:
    kind = str(actor["type_id"])
    for index, pattern in enumerate(("traffic.speed_limit", "traffic.stop", "traffic.yield",
                                     "warning", "dirtdebris", "cone")):
        if pattern in kind:
            return index
    return -1


def official_candidate_boxes(actors: Sequence[Mapping[str, Any]],
                             environment: LevelBoxCatalog,
                             ego_actor_id: int) -> list:
    """Build only fields consumed by the pinned official numeric GT converter."""
    ego = next((actor for actor in actors if int(actor["actor_id"]) == ego_actor_id), None)
    if ego is None:
        raise ValueError("recorded ego actor is absent")
    matcher = LevelBoxMatcher(environment, ego["location"])
    boxes = [_candidate(ego, ego, "ego_vehicle")]
    vehicles = [actor for actor in actors if "vehicle" in actor["type_id"]
                and _xy_distance(actor["location"], ego["location"]) < 100.0]
    for actor in vehicles:
        if int(actor["actor_id"]) != ego_actor_id:
            boxes.append(_candidate(actor, ego, "vehicle"))
    for actor in actors:
        mesh_path = actor["attributes"].get("mesh_path", "")
        if not actor["type_id"].startswith("static.prop.mesh") or not any(
                marker in mesh_path.split("/Game/Carla/")[-1]
                for marker in STATIC_VEHICLE_MARKERS):
            continue
        if _xy_distance(actor["location"], ego["location"]) >= 100.0:
            continue
        level = matcher.take("vehicle_static", actor)
        if level is None:
            continue
        candidate = _candidate(actor, ego, "vehicle")
        candidate["extent"] = list(level["extent"])
        candidate["type_id"] = mesh_path
        boxes.append(candidate)
    for actor in actors:
        if actor["type_id"].startswith("walker.") and _xy_distance(
                actor["location"], ego["location"]) < 100.0:
            boxes.append(_candidate(actor, ego, "walker"))
    for actor in actors:
        if "traffic_light" not in actor["type_id"] or _xy_distance(
                actor["location"], ego["location"]) > 100.0:
            continue
        level = matcher.take("TrafficLight", actor)
        if level is not None:
            boxes.append(_candidate(actor, ego, "traffic_light", level))
    for group in range(6):
        for actor in actors:
            if _sign_group(actor) != group or _xy_distance(
                    actor["location"], ego["location"]) > 100.0:
                continue
            if actor.get("trigger_volume") is None:
                boxes.append(_candidate(actor, ego, "traffic_sign"))
            else:
                level = matcher.take("TrafficSigns", actor)
                if level is not None:
                    boxes.append(_candidate(actor, ego, "traffic_sign", level))
    return boxes


def official_target_annotation(*, frame_id: int, timestamp: float,
                               annotation_index: int, ego_actor_id: int,
                               actors: Sequence[Mapping[str, Any]],
                               catalog: LevelBoxCatalog,
                               calibration: Mapping[str, Any],
                               command_near: int,
                               applied_control: Mapping[str, float]) -> Dict[str, Any]:
    """Supply the upstream converter with exact target inputs at one raw frame.

    The old capture omitted odd-frame IMU and waypoint XY. Those fields are
    explicitly unavailable here; the pinned converter only copies them into
    metadata, while its detection/motion target equations consume the exact
    actor poses, boxes, speed, calibration and Depth supplied below. Promotion
    requires a full even-frame target parity audit, not this claim alone.
    """
    ego = next((actor for actor in actors if int(actor["actor_id"]) == ego_actor_id), None)
    if ego is None:
        raise ValueError("ego actor missing at frame {}".format(frame_id))
    if int(calibration["frame_id"]) != int(frame_id):
        raise ValueError("calibration/actor frame mismatch")
    sensors = {name: {key: camera[key] for key in ("cam2ego", "world2cam", "intrinsic")}
               for name, camera in calibration["cameras"].items()}
    sensors["LIDAR_TOP"] = {key: calibration[key] for key in ("lidar2ego", "world2lidar")}
    yaw = float(ego["rotation_pitch_roll_yaw"][2])
    unavailable = float("nan")
    return {
        "frame_id": int(frame_id), "timestamp": float(timestamp),
        "annotation_index": int(annotation_index),
        "x": float(ego["location"][0]), "y": float(ego["location"][1]),
        "theta": float((np.pi / 2 + np.deg2rad(yaw)) % (2 * np.pi)),
        "speed": _forward_speed(ego),
        "acceleration": [unavailable] * 3,
        "angular_velocity": [unavailable] * 3,
        "x_command_near": unavailable, "y_command_near": unavailable,
        "command_near": int(command_near),
        "x_command_far": unavailable, "y_command_far": unavailable,
        "command_far": unavailable,
        "applied_control": {key: float(applied_control[key])
                            for key in ("throttle", "steer", "brake")},
        "bounding_boxes": official_candidate_boxes(actors, catalog, ego_actor_id),
        "sensors": sensors,
        "depth_paths": {camera: "depth_sensor_frames/{}/{:08d}.png".format(camera, frame_id)
                        for camera in calibration["cameras"]},
        "unavailable_annotation_metadata": (
            "raw_imu_acceleration", "raw_imu_angular_velocity", "near_waypoint_xy"),
    }


def verified_online_commands(annotations_by_step: Mapping[int, Mapping[str, Any]],
                             ego_xy_by_step: Mapping[int, Sequence[float]],
                             route_first_xy: Sequence[float],
                             *, pop_radius: float = 4.0) -> Dict[int, Dict[str, Any]]:
    """Recover Student commands only where saved planner state proves them.

    Even frames use the exact online tick. An intermediate frame inherits the
    command only when unchanged bracketing route state or a single irreversible
    route-node advance proves the same output on both sides. For the terminal
    frame, a geometric no-pop bound is required. Unknown commands stay absent.
    """
    if not annotations_by_step:
        raise ValueError("online command snapshots are required")
    if not 0 < pop_radius < 20:
        raise ValueError("invalid online route planner pop radius")
    ordered = sorted(annotations_by_step)
    result = {}
    for step in ordered:
        ann = annotations_by_step[step]
        value = int(ann["command_near"])
        native = (4 if value < 0 else value) - 1
        if not 0 <= native < 6:
            raise ValueError("online command out of range at step {}".format(step))
        context = ann["affects_ego_route_context"]
        if not context["official_window_xy"] or int(context["remaining_nodes"]) < 2:
            raise ValueError("online route state incomplete at step {}".format(step))
        result[step] = {"command": native, "source": "recorded_online_tick"}
    for position, step in enumerate(ordered):
        next_step = ordered[position + 1] if position + 1 < len(ordered) else None
        if next_step is not None:
            if next_step != step + 2 or step + 1 not in ego_xy_by_step:
                continue
            before = annotations_by_step[step]["affects_ego_route_context"]
            after = annotations_by_step[next_step]["affects_ego_route_context"]
            old_nodes, new_nodes = before["official_window_xy"], after["official_window_xy"]
            stable = (int(before["remaining_nodes"]) == int(after["remaining_nodes"])
                      and old_nodes == new_nodes)
            one_advance = (int(before["remaining_nodes"]) == int(after["remaining_nodes"]) + 1
                           and old_nodes[1:] == new_nodes[:len(old_nodes) - 1])
            if result[step]["command"] == result[next_step]["command"] and (stable or one_advance):
                result[step + 1] = {
                    "command": result[step]["command"],
                    "source": "stable_online_route_state" if stable else "single_route_node_advance",
                }
            continue
        terminal = step + 1
        if terminal not in ego_xy_by_step:
            continue
        first = ordered[0]
        initial_ego = np.asarray(ego_xy_by_step[first], dtype=np.float64)[:2]
        route_first = np.asarray(route_first_xy, dtype=np.float64)[:2]
        if np.linalg.norm(initial_ego - route_first) > 0.1:
            continue
        first_node = np.asarray(annotations_by_step[first]["affects_ego_route_context"]
                                ["official_window_xy"][0], dtype=np.float64)
        shift = first_node - route_first
        if abs(float(shift[1])) > 0.1:
            continue
        context = annotations_by_step[step]["affects_ego_route_context"]
        nodes = context["official_window_xy"][1:]
        if not nodes:
            continue
        terminal_ego = np.asarray(ego_xy_by_step[terminal], dtype=np.float64)[:2] + shift
        distances = [np.linalg.norm(terminal_ego - np.asarray(node, dtype=np.float64)[:2])
                     for node in nodes]
        if min(distances) > pop_radius + 1.0:
            result[terminal] = {"command": result[step]["command"],
                                "source": "terminal_no_pop_margin"}
    return result
