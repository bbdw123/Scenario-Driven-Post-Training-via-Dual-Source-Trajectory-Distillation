"""Teacher-only bounded-curvature connections for backward junction splices."""
from __future__ import annotations

import math
from itertools import product
from typing import Any
import numpy as np
from scipy.optimize import least_squares


def _advance(pose: np.ndarray, turn: int, distance: float) -> np.ndarray:
    x, y, yaw = pose
    if turn == 0:
        return np.array([x + distance * np.cos(yaw), y + distance * np.sin(yaw), yaw])
    end = yaw + turn * distance
    return np.array([x + (np.sin(end) - np.sin(yaw)) / turn,
                     y + (np.cos(yaw) - np.cos(end)) / turn, end])


def curvature_connections(start, end, radius: float):
    """Solve the six forward arc/straight families, in a normalized ego frame."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    if (start.shape != (3,) or end.shape != (3,)
            or not np.isfinite(start).all() or not np.isfinite(end).all()
            or not math.isfinite(radius) or radius <= 0):
        raise ValueError("curvature connection requires finite poses and positive radius")

    c, s = np.cos(start[2]), np.sin(start[2])
    rotation = np.array([[c, -s], [s, c]])
    goal = np.r_[(end[:2] - start[:2]) @ rotation / radius, end[2] - start[2]]

    def residual(lengths, turns):
        pose = np.zeros(3)
        for turn, length in zip(turns, lengths):
            pose = _advance(pose, turn, length)
        angle = pose[2] - goal[2]
        return [pose[0] - goal[0], pose[1] - goal[1],
                np.arctan2(np.sin(angle), np.cos(angle))]

    families = ((1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
                (1, -1, 1), (-1, 1, -1))
    starts = ((.5, 1., .5), (2., 2., 2.), (4., 3., 4.),
              (5.5, 5., .5), (.5, 5., 5.5))
    for turns in families:
        solutions = []
        for guess in starts:
            solution = least_squares(
                residual, guess, args=(turns,),
                bounds=([0.] * 3, [2 * np.pi if k else 25. for k in turns]),
                max_nfev=60, ftol=1e-8, xtol=1e-8, gtol=1e-8)
            if (np.linalg.norm(solution.fun) > 1e-5
                    or any(np.linalg.norm(solution.x - other) < 1e-3
                           for other in solutions)):
                continue
            solutions.append(solution.x)
            pose = np.zeros(3)
            points = [pose]
            for turn, length in zip(turns, solution.x):
                count = max(2, int(np.ceil(length * radius / .2)))
                points.extend(_advance(pose, turn, length * j / count)
                              for j in range(1, count + 1))
                pose = points[-1]
            points = np.asarray(points)
            points[:, :2] = points[:, :2] * radius @ rotation.T + start[:2]
            points[:, 2] += start[2]
            yield float(solution.x.sum() * radius), points


def _passes_reference(poses: np.ndarray, reference) -> bool:
    """Require each reference plane to be reached in its original order."""
    index = 0
    for point in poses:
        while index < len(reference) - 1:
            transform, _ = reference[index]
            forward = transform.get_forward_vector()
            along = ((point[0] - transform.location.x) * forward.x
                     + (point[1] - transform.location.y) * forward.y)
            if along <= 0:
                break
            index += 1
    return index == len(reference) - 1


def _body_on_road(poses, world_map, box, height: float) -> bool:
    import carla
    # Include body interior as well as edges; a road junction is not convex.
    footprint = np.array(list(product(
        np.linspace(-box.extent.x, box.extent.x, 5),
        np.linspace(-box.extent.y, box.extent.y, 3))))
    yaw = math.radians(float(box.rotation.yaw))
    c, s = math.cos(yaw), math.sin(yaw)
    footprint = footprint @ np.array([[c, s], [-s, c]])
    footprint += [box.location.x, box.location.y]
    for x, y, yaw in poses:
        c, s = math.cos(yaw), math.sin(yaw)
        body = footprint @ np.array([[c, s], [-s, c]]) + [x, y]
        for point in body:
            if world_map.get_waypoint(
                    carla.Location(x=float(point[0]), y=float(point[1]), z=height),
                    project_to_road=False,
                    lane_type=carla.LaneType.Driving | carla.LaneType.Parking) is None:
                return False
    return True


def connect_junction_reference(route, world_map: Any, config: Any, box: Any):
    """Return the input unchanged, or a private feasible path in the same order.

    No evaluator, route XML, Student input or controller is modified. A curve
    is a static road-geometry proposal; live native-controller forecasts still
    enforce vehicle/pedestrian collision, stop-line and road constraints.
    """
    import carla
    planned = list(route)
    waypoints = [world_map.get_waypoint(p.location) for p, _ in planned]
    beta = np.arctan(config.rear_wheel_base
                     / (config.front_wheel_base + config.rear_wheel_base)
                     * np.tan(config.steering_gain))
    minimum_radius = float(config.rear_wheel_base / np.sin(beta))
    index, changed = 0, False
    while index < len(planned) - 1:
        left, right = waypoints[index:index + 2]
        first, second = (planned[i][0].location for i in (index, index + 1))
        direction = left.transform.get_forward_vector()
        along = ((second.x - first.x) * direction.x
                 + (second.y - first.y) * direction.y)
        if (along >= -.1 or not left.is_junction or not right.is_junction
                or left.junction_id != right.junction_id):
            index += 1
            continue
        end = index + 1
        while (end < len(planned) - 1 and waypoints[end].is_junction
               and waypoints[end].junction_id == right.junction_id):
            end += 1
        if waypoints[end].is_junction:
            raise ValueError("Teacher junction splice has no downstream exit")
        start = index
        backward_distance = 0.
        while start > 0:
            previous = waypoints[start - 1]
            step = planned[start][0].location.distance(planned[start - 1][0].location)
            if (not previous.is_junction or previous.junction_id != left.junction_id
                    or backward_distance + step > 2 * box.extent.x):
                break
            start -= 1
            backward_distance += step
        candidates = []
        goal = waypoints[end].transform
        for begin in range(start, index + 1):
            entry = waypoints[begin].transform
            a = [entry.location.x, entry.location.y, math.radians(entry.rotation.yaw)]
            b = [goal.location.x, goal.location.y, math.radians(goal.rotation.yaw)]
            for radius in minimum_radius * np.array([1.1, 1.35, 1.6]):
                for length, poses in curvature_connections(a, b, float(radius)):
                    if _passes_reference(poses, planned[begin:end + 1]):
                        candidates.append((length, begin, poses))
        candidates.sort(key=lambda item: (item[0], item[1]))
        selected = next((item for item in candidates
                         if _body_on_road(item[2], world_map, box, goal.location.z)), None)
        if selected is None:
            raise ValueError("Teacher junction splice has no road-safe ordered connection")
        length, begin, poses = selected
        connection = [(carla.Transform(
            carla.Location(x=float(p[0]), y=float(p[1]), z=float(goal.location.z)),
            carla.Rotation(yaw=math.degrees(float(p[2])))), planned[begin][1])
            for p in poses]
        connection[0] = (waypoints[begin].transform, connection[0][1])
        connection[-1] = (waypoints[end].transform, connection[-1][1])
        print("[Teacher v4] ordered junction curve: occurrence {}..{}, "
              "length {:.2f} m, {} samples".format(begin, end, length, len(connection)), flush=True)
        planned[begin:end + 1] = connection
        waypoints[begin:end + 1] = [world_map.get_waypoint(p.location) for p, _ in connection]
        index = begin + len(connection) - 1
        changed = True
    return planned if changed else route
