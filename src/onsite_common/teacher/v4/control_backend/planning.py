"""Privileged route/speed planning, with model-owned trajectory execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple
import copy
import math
import numpy as np

from .forced_motion import forecast_model

_EXECUTION_SPEED_CANDIDATES = 8



@dataclass(frozen=True)
class _RouteSignal:
    """One directed crossing occurrence, including repeated visits to a light."""

    index: int
    progress: float
    line: Any
    waypoint: Any


def initialize_route_signals(planner: Any, world: Any) -> None:
    """Replace Garage's query-boundary distances with native stop-line geometry.

    The five-metre API discovers candidate lights only. Its downstream query
    boundary is not a stopping point. Cache route occurrences, never light state.
    """
    import math
    from src.onsite_common.teacher.v4.takeover import SignalStopLine, _signal_stop_waypoints

    base = np.asarray(planner.original_route_points, dtype=np.float64)
    if (base.ndim != 2 or base.shape[1] < 2 or len(base) < 2
            or len(planner.route_waypoints) != len(base) or not np.isfinite(base).all()):
        raise ValueError("signal route requires finite aligned points")
    segments = np.diff(base[:, :2], axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("signal route requires nondegenerate points")
    progress = np.r_[0., np.cumsum(lengths)]
    candidates = {}
    for waypoint in planner.route_waypoints:
        for light in world.get_traffic_lights_from_waypoint(waypoint, 5.):
            candidates[light.id] = light
    records = []
    for light in candidates.values():
        for stop in _signal_stop_waypoints(light):
            matching = np.array([
                (wp.road_id, wp.lane_id) == (stop.road_id, stop.lane_id)
                for wp in planner.route_waypoints], dtype=bool)
            yaw = math.radians(float(stop.transform.rotation.yaw))
            forward = np.array([math.cos(yaw), math.sin(yaw)])
            right = np.array([-forward[1], forward[0]])
            point = np.array([stop.transform.location.x, stop.transform.location.y])
            half_width = float(stop.lane_width) / 2.
            if not np.isfinite(point).all() or not np.isfinite(half_width) or half_width <= 0:
                raise ValueError("signal stop line must have finite positive geometry")
            along = (base[:, :2] - point) @ forward
            # Each forward crossing is a separate route occurrence. Topology
            # and finite lateral extent reject nearby parallel/crossing roads.
            crossing = np.flatnonzero(
                (matching[:-1] | matching[1:]) & (along[:-1] <= 0.)
                & (along[1:] > 0.) & (segments @ forward > 0.))
            for index in crossing:
                fraction = -along[index] / (along[index + 1] - along[index])
                position = base[index, :2] + fraction * segments[index]
                if abs(float((position - point) @ right)) > half_width:
                    continue
                # Route association uses the lane itself; the finite signal
                # test uses the pinned evaluator's 0.6 * lane-width extent.
                signal_half_width = .6 * float(stop.lane_width)
                line = SignalStopLine(light, tuple(point), tuple(forward),
                                      -signal_half_width, signal_half_width)
                records.append(_RouteSignal(
                    int(index + (fraction > .5)),
                    float(progress[index] + fraction * lengths[index]), line, stop))
    records.sort(key=lambda item: (item.progress, item.line.light.id))
    planner._onsite_route_signals = tuple(records)
    planner._onsite_signal_route_progress = progress
    planner.distances_to_next_traffic_lights = np.full(len(base), np.inf)
    planner.next_traffic_lights = [None] * len(base)
    if records:
        positions = np.array([record.progress for record in records])
        following = np.searchsorted(positions, progress, side="left")
        for index, signal_index in enumerate(following):
            if signal_index < len(records):
                record = records[signal_index]
                planner.distances_to_next_traffic_lights[index] = record.progress - progress[index]
                planner.next_traffic_lights[index] = record.line.light



def initialize_route_info(planner: Any, world: Any, world_map: Any) -> None:
    """Build all route metadata after Garage's final lane-geometry adjustment."""
    planner.prevent_too_early_lane_changes()
    planner.rotation_angles = planner.compute_rotation_angles(planner.route_points)
    initialize_route_signals(planner, world)
    planner.compute_distances_to_stop_signs(world, world_map)
    planner.compute_speed_limits(world_map)


def current_route_signal(agent: Any):
    """Select shared route stop-line geometry and its current arc distance.

    Front entry alone cannot release a red light: the competition criterion
    tests a segment behind the actor origin. Route occurrences remain distinct
    so clearing one visit cannot suppress the same light after a later loop.
    """
    import math
    from src.onsite_common.teacher.v4.takeover import signal_vehicle_points

    planner = agent._waypoint_planner
    if not planner._onsite_route_signals:
        return float("inf"), None
    index = int(planner.route_index)
    base = np.asarray(planner.original_route_points, dtype=np.float64)
    arc = planner._onsite_signal_route_progress
    ego = agent._vehicle
    transform = ego.get_transform()
    yaw = math.radians(float(transform.rotation.yaw))
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    origin = np.array([transform.location.x, transform.location.y])
    body = signal_vehicle_points(ego, np.array([[origin[0], origin[1], yaw]]))[0]
    reach = float(np.max(np.linalg.norm(body - origin, axis=1)))
    back = int(math.ceil(reach * planner.points_per_meter)) + 1
    start = max(0, index - back)
    end = min(len(base) - 1, index + planner.ego_vehicles_route_point_search_distance)
    delta = np.diff(base[start:end + 1, :2], axis=0)
    squared = np.sum(delta * delta, axis=1)
    fraction = np.clip(np.sum((origin - base[start:end, :2]) * delta, axis=1) / squared, 0., 1.)
    projected = base[start:end, :2] + fraction[:, None] * delta
    nearest = int(np.argmin(np.linalg.norm(projected - origin, axis=1)))
    progress = arc[start + nearest] + fraction[nearest] * math.sqrt(squared[nearest])
    # The route index identifies this visit; restrict clearance handling to
    # physically nearby arc positions so a future loop is not skipped merely
    # because its stop line shares the same world coordinates.
    local_reach = reach + float(np.max(np.sqrt(squared)))
    selected, distance = None, float("inf")
    for record in planner._onsite_route_signals:
        remaining = record.progress - progress
        if remaining < -local_reach:
            continue
        line = record.line
        bound = getattr(agent, "_onsite_detour_signal", None)
        if (bound is not None and bound[1] == record.index
                and bound[0].light.id == line.light.id
                and np.allclose(bound[0].point_xy, line.point_xy, rtol=0., atol=1e-6)):
            line = bound[0]
        forward = np.asarray(line.forward_xy)
        right = np.array([-forward[1], forward[0]])
        local = (body - np.asarray(line.point_xy)) @ np.column_stack([forward, right])
        cleared = (remaining <= local_reach
                   and float(rotation[:, 0] @ forward) > 0.
                   and float(np.min(local[:, 0])) > 0.
                   and float(np.max(local[:, 1])) >= line.lateral_min
                   and float(np.min(local[:, 1])) <= line.lateral_max)
        if cleared:
            continue
        selected, distance = line, max(0., float(remaining))
        break
    # Keep existing context and detour consumers on the same current signal.
    planner.next_traffic_lights[index] = None if selected is None else selected.light
    planner.distances_to_next_traffic_lights[index] = distance
    return distance, selected

def _physical_vehicles(agent: Any, vehicles: Sequence[Any]) -> Tuple[Any, ...]:
    """Use the same vertical body gate as execution and Student takeover."""
    from ..takeover import _same_vertical_layer

    return tuple(actor for actor in vehicles if _same_vertical_layer(
        agent._vehicle, getattr(actor.get_location(), "z", 0.0),
        getattr(actor.bounding_box.extent, "z", None)))


def update_intent(agent: Any, input_data):
    """Use Garage's route/hazard planner without its actuator controllers."""
    tick = agent.tick_autopilot(input_data)
    route, waypoints, _, _, _, stop_distance, stop, limit = (
        agent._waypoint_planner.run_step(tick["gps"]))
    light_distance, signal = current_route_signal(agent)
    light = None if signal is None else signal.light
    target = min(float(limit) * agent.config.ratio_target_speed_limit, agent._onsite_controller.maximum_speed_mps)
    if any(wp.is_junction for wp in waypoints[:agent.config.max_lookahead_to_check_for_junction]):
        target = min(target, agent.config.max_speed_in_junction)
    actors = agent._world.get_actors()
    vehicles = _physical_vehicles(agent, tuple(actors.filter("*vehicle*")))
    obstacle_target, keep_driving, reduced = agent._manage_route_obstacle_scenarios(
        target, tick["speed"], waypoints, vehicles, route)
    # A verified adaptation replaces route_points rather than changing the
    # array returned by run_step. Hazard forecasts must see that current path.
    planner = agent._waypoint_planner
    route = planner.route_points[planner.route_index:]
    agent.remaining_route = route[agent.config.tf_first_checkpoint_distance:][::agent.config.points_per_meter]
    agent.remaining_route_original = planner.original_route_points[
        planner.route_index:][agent.config.tf_first_checkpoint_distance:][::agent.config.points_per_meter]
    light_distance, signal = current_route_signal(agent)
    light = None if signal is None else signal.light
    agent._onsite_intent_speed_policy = "garage_nominal"
    agent._onsite_intent_speed_candidates = []
    if keep_driving:
        brake, target = False, obstacle_target
    else:
        # Preserve the verified detour follower input adaptation. This intent
        # predicate grants no executable clearance: all world actors still
        # enter the candidate-bound reaction/body/road/signal gate below.
        garage_vehicles = []
        for actor in vehicles:
            if _cooperative_vehicle_times(agent, actor, agent._vehicle, [0.0, .5, 3.0]) is None:
                garage_vehicles.append(actor)
        brake, target, reduced = _detour_hazard_request(
            agent, route, light_distance, light, stop_distance, stop,
            garage_vehicles, actors, target, reduced)
    agent.junction = agent.world_map.get_waypoint(agent._vehicle.get_location()).is_junction
    agent.target_speed = 0.0 if brake else min(float(target), float(obstacle_target), agent._onsite_controller.maximum_speed_mps)
    if not np.isfinite(agent.target_speed) or agent.target_speed < 0:
        raise ValueError("invalid Teacher requested speed")
    return reduced


def _detour_hazard_request(agent: Any, route: np.ndarray, light_distance: float,
                           light: Any, stop_distance: float, stop: Any,
                           vehicles: Sequence[Any], actors: Any, target: float,
                           reduced: Any):
    """A rejected fast bypass is not evidence that every slower bypass fails.

    Retest vehicle hazards only inside the active body-verified static detour.
    Each lower cap runs all Garage actor, pedestrian, signal and stop checks;
    the independent native execution gate still validates the selected command.
    """
    lifecycle = ("cleared_stop_sign", "waiting_ticks_at_stop_sign")
    outputs = lifecycle + (
        "stop_sign_close", "walker_close", "walker_close_id", "vehicle_hazard",
        "vehicle_affecting_id", "walker_hazard", "walker_affecting_id",
        "traffic_light_hazard", "stop_sign_hazard", "close_traffic_lights",
        "close_stop_signs")

    def copy_rows(value):
        return [row[:] if isinstance(row, list) else row for row in value]

    def snapshot():
        return {name: (hasattr(agent, name), getattr(agent, name, None),
                       copy_rows(getattr(agent, name))
                       if isinstance(getattr(agent, name, None), list) else None)
                for name in outputs}

    def restore(state, names=outputs):
        for name in names:
            exists, original, rows = state[name]
            if exists:
                if rows is not None:
                    original[:] = copy_rows(rows)
                setattr(agent, name, original)
            elif hasattr(agent, name):
                delattr(agent, name)

    baseline, nominal = snapshot(), None

    def request(cap, *, trial=False):
        if trial:
            restore(baseline, lifecycle)
        try:
            return agent.get_brake_and_target_speed(
                False, route, light_distance, light, stop_distance, stop,
                vehicles, actors, cap, None if reduced is None else list(reduced))
        finally:
            if trial:
                restore(nominal, lifecycle)

    try:
        result = request(target)
        nominal = snapshot()
        brake, requested, limiter = result
        corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
        actor_id = limiter[2] if limiter is not None else None
        if (not brake or corridor is None
                or not corridor[1] <= agent._waypoint_planner.route_index <= corridor[2]
                or getattr(agent, "_onsite_static_recovery_hold", None) is None
                or getattr(agent, "_onsite_static_recovery_brake", False)):
            return result
        vehicle_ids = {actor.id for actor in vehicles if actor.id != agent._vehicle.id
                       and actor.type_id.startswith("vehicle.")}
        if actor_id not in vehicle_ids:
            return result
        controller = agent._onsite_controller
        floor = float(controller._incoming.brake_speed)
        restart = floor + agent._onsite_planning_config.max_acceleration_mps2 * .05
        caps = [float(target) * (1. - index / _EXECUTION_SPEED_CANDIDATES)
                for index in range(1, _EXECUTION_SPEED_CANDIDATES)]
        caps.append(min(float(target), restart))
        attempts = []
        for cap in caps:
            if cap <= floor:
                continue
            candidate = request(cap, trial=True)
            candidate_brake, candidate_speed, candidate_limiter = candidate
            attempts.append({"cap_mps": cap, "target_speed_mps": float(candidate_speed),
                             "brake": bool(candidate_brake), "limiter": candidate_limiter})
            if not candidate_brake and candidate_speed > floor:
                agent._onsite_intent_speed_policy = "verified_static_detour_candidates"
                agent._onsite_intent_speed_candidates = attempts
                return False, min(float(candidate_speed), cap), candidate_limiter
        # Restore the nominal request's hazard flags as well as its return value.
        # An exhausted search must not leave the last low-cap trial's flags live.
        restore(nominal)
        agent._onsite_intent_speed_policy = "verified_static_detour_rejected"
        agent._onsite_intent_speed_candidates = attempts
        return result
    except BaseException:
        restore(nominal if nominal is not None else baseline)
        raise


def route_endpoint_index(dense_route: np.ndarray, official_route: np.ndarray,
                         start_index: int) -> int:
    """Locate the final route occurrence before Garage's appended preview.

    A spatially nearest endpoint can be an earlier visit on a loop. The
    official ordered polyline length identifies the intended occurrence;
    geometry then limits selection to samples at that endpoint.
    """
    dense = np.asarray(dense_route, dtype=np.float64)
    official = np.asarray(official_route, dtype=np.float64)
    if (dense.ndim != 2 or official.ndim != 2 or dense.shape[1] != 3
            or official.shape[1] != 3 or len(official) < 2
            or not np.isfinite(dense).all() or not np.isfinite(official).all()
            or not 0 <= start_index < len(dense) - 1):
        raise ValueError("invalid Teacher endpoint route")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    expected = arc[start_index] + float(np.sum(
        np.linalg.norm(np.diff(official, axis=0), axis=1)))
    candidates = np.flatnonzero(
        (np.arange(len(dense)) > start_index)
        & (np.linalg.norm(dense - official[-1], axis=1) <= .2))
    if not len(candidates):
        raise ValueError("Teacher cannot locate official route endpoint")
    return int(candidates[np.argmin(np.abs(arc[candidates] - expected))])


def route_trajectory(route_xy, speed: float, *, dt: float = .5):
    """Six arclength samples from the current ego to the private planned route."""
    route = np.asarray(route_xy, dtype=np.float64)
    if (route.ndim != 2 or route.shape[1] != 2 or len(route) < 2
            or not np.isfinite(route).all() or not np.isfinite(speed) or speed < 0):
        raise ValueError("invalid Teacher route/speed")
    # The closest projection can lie inside a segment. Remove points behind it
    # instead of prepending ego to an arbitrary route point behind the vehicle.
    segments = np.diff(route, axis=0)
    length2 = np.sum(segments * segments, axis=1)
    valid = length2 > 1e-12
    if not valid.any():
        raise ValueError("Teacher route contains no segment")
    fraction = np.zeros(len(segments))
    fraction[valid] = np.clip(-np.sum(route[:-1][valid] * segments[valid], axis=1)
                             / length2[valid], 0, 1)
    projections = route[:-1] + fraction[:, None] * segments
    distance2 = np.sum(projections * projections, axis=1)
    distance2[~valid] = np.inf
    # The caller supplies the remaining route at its ordered progress index.
    # Follow its first approach to ego, stopping once distance increases. A
    # global nearest search can jump hundreds of metres to a later visit.
    indices = np.flatnonzero(valid)
    distances = distance2[indices]
    leaving = np.flatnonzero(np.diff(distances) > 1e-10)
    end = int(leaving[0] + 1) if len(leaving) else len(indices)
    index = int(indices[np.argmin(distances[:end])])
    path = np.vstack([np.zeros((1, 2)), projections[index], route[index + 1:]])
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]
    path = path[keep]
    if len(path) < 2:
        raise ValueError("Teacher route ends at ego without forward segment")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    sample = np.arange(1, 7) * dt * speed
    clamped = bool(sample[-1] > arc[-1])
    if clamped:
        # Slow down toward the finite route end. Repeated terminal points have
        # no tangent and cause the native PID to switch to its navigation aim.
        sample = np.arange(1, 7) * (arc[-1] / 6.)
    points = np.column_stack([np.interp(sample, arc, path[:, i]) for i in (0, 1)])
    return np.asarray(points, dtype=np.float32), clamped


def _cooperative_vehicle_times(agent: Any, actor: Any, ego: Any,
                               times: List[float], *, ego_positions=None,
                               ego_headings=None, base_future=None,
                               cached_waypoints=None) -> Optional[List[float]]:
    """Candidate-bound response of a four-wheel B卷 traffic vehicle.

    The intent-only detour adapter retains its lane/station and reaction-gap
    contract. Executable forecasts first require the full ego body to enter
    the other actor's front channel; a verified static merge may then reuse
    the same rear-follower gate before that channel is reached. Bicycles are
    never passed here: their observed motion remains the mandatory
    non-yielding forecast in the independent OBB gate.
    """
    from .motion import _is_competition_yielding_vehicle
    # Eligibility is semantic for this competition, not dependent on whether
    # a scenario happened to register the actor through a traffic manager.
    if not _is_competition_yielding_vehicle(actor):
        return None
    configured = getattr(getattr(agent, "config", None), "brake_acceleration", None)
    if configured is None:
        raise ValueError("interactive traffic requires configured brake_acceleration")
    deceleration = abs(float(configured))
    if not math.isfinite(deceleration) or deceleration <= 0.:
        raise ValueError("interactive traffic requires finite positive braking capacity")
    deceleration = min(6., deceleration)
    if ego_positions is not None:
        response = _front_channel_response(
            actor, ego, times, ego_positions, ego_headings, base_future, deceleration)
        if response is not None:
            return response
        # A static detour can enter an adjacent lane from behind the traffic
        # vehicle before the ego body reaches that vehicle's front channel.
        # Reuse the verified rear-follower lane/station/reaction gate for that
        # case; returning None here would incorrectly restore the actor's
        # straight-through forecast and deadlock the early merge.
        return _cooperative_vehicle_times(
            agent, actor, ego, times, cached_waypoints=cached_waypoints)
    static_entry = (getattr(agent, "_onsite_static_recovery_hold", None) is not None
                    and not getattr(agent, "_onsite_static_recovery_brake", False))
    # In the normal intent-speed pass, the competition contract says that
    # every eligible four-wheel vehicle yields. Keep it out of Garage's
    # generic hazard limiter; the later native candidate forecast still
    # checks its full OBB, road and signal gates before execution.
    # A borrowed corridor without an authorized preemptive/static context
    # keeps the historical rejection boundary until that corridor is proved.
    if (ego_positions is None
            and getattr(agent, "_onsite_preemptive_actor_id", None) is None
            and not static_entry
            and getattr(agent, "_onsite_detour_borrowed_corridor", None) is None):
        return list(times)
    if getattr(agent, "_onsite_preemptive_actor_id", None) is None and not static_entry:
        return None
    box = actor.bounding_box
    if float(box.extent.x) < 1.5:
        return None
    planner = agent._waypoint_planner
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if corridor is None or not corridor[1] <= planner.route_index <= corridor[2]:
        return None
    original = planner.route_waypoints[planner.route_index]
    borrowed = (original.get_left_lane() if corridor[0] == "left"
                else original.get_right_lane())
    if cached_waypoints is None:
        waypoint = agent.world_map.get_waypoint(
            actor.get_location(), project_to_road=True)
        ego_waypoint = agent.world_map.get_waypoint(
            ego.get_transform().location, project_to_road=True)
    else:
        waypoint, ego_waypoint = cached_waypoints
    eligible_lanes = {(borrowed.road_id, borrowed.lane_id)} if borrowed is not None else set()
    if static_entry:
        # Traffic Manager followers in the lane being vacated can also brake
        # for ego. Keep the full reaction/gap/body checks; front or scripted
        # traffic never receives this interactive prediction.
        eligible_lanes.add((original.road_id, original.lane_id))
    if (borrowed is None or waypoint is None or waypoint.is_junction
            or (waypoint.road_id, waypoint.lane_id) not in eligible_lanes):
        return None
    transform = ego.get_transform()
    if cached_waypoints is None:
        ego_waypoint = agent.world_map.get_waypoint(
            transform.location, project_to_road=True)
    # A merging body's yaw is not the direction of the Traffic Manager lane.
    # Verify each actual heading against its own native lane tangent instead.
    if (ego_waypoint is None or ego_waypoint.road_id != original.road_id
            or borrowed.road_id != original.road_id
            or original.lane_id * borrowed.lane_id <= 0
            or ego_waypoint.lane_id not in (original.lane_id, borrowed.lane_id)):
        return None
    heading = math.radians(float(waypoint.transform.rotation.yaw))
    ego_heading = math.radians(float(ego_waypoint.transform.rotation.yaw))
    actor_heading = math.radians(float(actor.get_transform().rotation.yaw))
    if (math.cos(math.radians(float(transform.rotation.yaw)) - ego_heading) <= 0.0
            or math.cos(actor_heading - heading) < .98):
        return None
    forward = np.asarray((math.cos(heading), math.sin(heading)))
    ego_forward = np.asarray((math.cos(ego_heading), math.sin(ego_heading)))
    ego_xy = np.asarray((transform.location.x, transform.location.y))
    other_location = actor.get_location()
    other_xy = np.asarray((other_location.x, other_location.y))
    # OpenDRIVE positive lanes travel toward decreasing s; negative lanes
    # travel toward increasing s. Native stations preserve rear/front on curves.
    direction = -1.0 if borrowed.lane_id > 0 else 1.0
    distance = direction * float(ego_waypoint.s - waypoint.s)
    velocity = actor.get_velocity()
    speed = float(np.asarray((velocity.x, velocity.y)) @ forward)
    ego_velocity = ego.get_velocity()
    ego_speed = float(np.asarray((ego_velocity.x, ego_velocity.y)) @ ego_forward)
    if speed < 1.0 or distance <= 0.0 or distance > 30.0:
        return None
    closing = max(0.0, speed - ego_speed)
    body_gap = float(ego.bounding_box.extent.x + box.extent.x)
    # The reference-road station can overstate actual space on a tight curve.
    # Retain the smaller physical center distance for the unchanged reaction gate.
    reaction_distance = min(distance, float(np.linalg.norm(ego_xy - other_xy)))
    if reaction_distance <= body_gap + 1.0 + closing * .5:
        return None
    return _vehicle_response_times(times, speed, max(0., min(speed, ego_speed)),
                                   0., deceleration)


def _vehicle_response_times(times, speed, following_speed, entered_at, deceleration):
    """Keep original motion until entry plus reaction, then brake to the leader."""
    closing = speed - following_speed
    start = entered_at + .5
    braking_duration = closing / deceleration
    result = []
    for seconds in times:
        after_reaction = max(0., seconds - start)
        braking = min(after_reaction, braking_duration)
        reduction = (.5 * deceleration * braking ** 2
                     + closing * max(0., after_reaction - braking_duration))
        result.append(seconds - reduction / speed)
    return result


def _front_channel_response(actor, ego, times, positions, headings, future, deceleration):
    """Find first full-body channel entry on the actor's ordered base path.

    Segment projections use the measured box offset, yaw and extents. The
    smaller arc/physical gap also rejects misleading space on tight bends.
    Braking is a conditional forecast, never a claim about actual TM controls.
    """
    from ..takeover import _box_center, _obb_overlap

    velocity = actor.get_velocity()
    moving = np.array([velocity.x, velocity.y], dtype=np.float64)
    speed = float(np.linalg.norm(moving))
    actor_yaw = math.radians(actor.get_transform().rotation.yaw)
    if (speed < 1. or float(moving @ [math.cos(actor_yaw), math.sin(actor_yaw)]) < .98 * speed
            or future is None or len(times) < 2):
        return None
    positions = np.asarray(positions, dtype=np.float64)
    headings = np.asarray(headings, dtype=np.float64)
    if (positions.shape != (len(times), 2) or headings.shape != (len(times),)
            or len(future) != len(times)
            or not np.isfinite(positions).all() or not np.isfinite(headings).all()
            or times[0] != 0. or np.any(np.diff(times) <= 0.)):
        raise ValueError("interactive traffic requires the complete matching ego forecast")
    box, other = ego.bounding_box, actor.bounding_box
    ego_centers = np.array([_box_center(p, h, (box.location.x, box.location.y))
                            for p, h in zip(positions, headings)])
    centers = np.array([_box_center(p, h, (other.location.x, other.location.y))
                        for p, h, _uncertainty in future])
    segment = np.diff(centers, axis=0)
    lengths = np.linalg.norm(segment, axis=1)
    if np.any(lengths < 1e-8):
        return None
    tangent = segment / lengths[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    angles = np.arctan2(tangent[:, 1], tangent[:, 0])
    arc = np.r_[0., np.cumsum(lengths)]
    segment_centers = (centers[:-1] + centers[1:]) / 2.
    body_angles = np.array([row[1] for row in future]) + math.radians(other.rotation.yaw)
    widths = np.maximum(
        other.extent.x * np.abs(np.sin(body_angles[:-1] - angles))
        + other.extent.y * np.abs(np.cos(body_angles[:-1] - angles)),
        other.extent.x * np.abs(np.sin(body_angles[1:] - angles))
        + other.extent.y * np.abs(np.cos(body_angles[1:] - angles)))
    uncertainties = np.array([row[2] for row in future])
    # Motion remains original during the reaction period. For a moving leader,
    # use its lowest projected speed over the actual remaining candidate;
    # a turning, slowing or stopping ego never implies a constant fast leader.
    ego_velocity = np.diff(ego_centers, axis=0) / np.diff(times)[:, None]
    ego_rotation = math.radians(box.rotation.yaw)
    other_rotation = math.radians(other.rotation.yaw)
    for index, (center, heading) in enumerate(zip(ego_centers, headings)):
        forward = np.array([math.cos(heading + ego_rotation), math.sin(heading + ego_rotation)])
        right = np.array([-forward[1], forward[0]])
        longitudinal = box.extent.x * np.abs(tangent @ forward) + box.extent.y * np.abs(tangent @ right)
        lateral = box.extent.x * np.abs(normal @ forward) + box.extent.y * np.abs(normal @ right)
        delta = center - segment_centers
        nearby = np.flatnonzero(
            (np.abs(np.sum(delta * tangent, axis=1)) <= lengths / 2. + longitudinal + .2)
            & (np.abs(np.sum(delta * normal, axis=1)) <= widths + lateral + .2))
        gaps = []
        for part in nearby:
            if not _obb_overlap(tuple(center), heading + ego_rotation,
                                (box.extent.x, box.extent.y),
                                tuple(segment_centers[part]), float(angles[part]),
                                (float(lengths[part] / 2.), float(widths[part])), .2):
                continue
            occupied = arc[part] + float((center - centers[part]) @ tangent[part]) - longitudinal[part]
            other_angle = future[index][1] + other_rotation
            body_forward = np.array([math.cos(other_angle), math.sin(other_angle)])
            body_right = np.array([-body_forward[1], body_forward[0]])
            support = (other.extent.x * abs(float(tangent[part] @ body_forward))
                       + other.extent.y * abs(float(tangent[part] @ body_right)))
            gap = occupied - arc[index] - support
            physical_gap = float(np.linalg.norm(center - centers[index])) - longitudinal[part] - support
            gaps.append((min(gap, physical_gap), part))
        if not gaps:
            continue
        gap, part = min(gaps)
        # First occupancy gives priority; insufficient space cannot become a
        # later assumed yield just because a different sample looks easier.
        following = max(0., min(speed, float(np.min(
            ego_velocity[min(index, len(ego_velocity)-1):] @ tangent[part]))))
        closing = speed - following
        if closing <= 1e-8:
            return None
        uncertainty = float(uncertainties[index]) + min(.6, .2 * times[-1])
        required = closing * .5 + closing ** 2 / (2. * deceleration) + .2 + uncertainty
        if gap <= required:
            return None
        return _vehicle_response_times(times, speed, following, times[index], deceleration)
    return None


def _actor_base_execution_future(agent, actor, times):
    """Return one immutable actor forecast for the current world frame."""
    from ..takeover import _actor_future_poses

    location = actor.get_location()
    velocity = actor.get_velocity()
    yaw = math.radians(actor.get_transform().rotation.yaw)
    cache = getattr(agent, "_onsite_actor_forecast_cache", None)
    key = (actor.id, tuple(times), location.x, location.y, location.z,
           velocity.x, velocity.y, yaw)
    base = cache.get(key) if cache is not None else None
    if base is None:
        base = _actor_future_poses(
            agent.world_map, (location.x, location.y, location.z),
            (velocity.x, velocity.y), yaw, times,
            vehicle=actor.type_id.startswith("vehicle."))
        if cache is not None:
            cache[key] = base
    return base


def _actor_execution_future(agent, actor, times, positions, headings, *,
                            response_actor_ids=None, base_future=None):
    """Derive candidate interaction from a cached actor motion forecast."""
    from ..takeover import _actor_future_poses

    location = actor.get_location()
    velocity = actor.get_velocity()
    yaw = math.radians(actor.get_transform().rotation.yaw)
    base = (_actor_base_execution_future(agent, actor, times)
            if base_future is None else base_future)
    waypoint_cache = getattr(agent, "_onsite_execution_waypoint_cache", None)
    cached_waypoints = None
    if waypoint_cache is not None:
        from .motion import _is_competition_yielding_vehicle
        if _is_competition_yielding_vehicle(actor):
            cached_waypoints = waypoint_cache.get(actor.id)
            if cached_waypoints is None:
                cached_waypoints = (
                    agent.world_map.get_waypoint(
                        actor.get_location(), project_to_road=True),
                    agent.world_map.get_waypoint(
                        agent._vehicle.get_transform().location,
                        project_to_road=True),
                )
                waypoint_cache[actor.id] = cached_waypoints
    response = _cooperative_vehicle_times(
        agent, actor, agent._vehicle, times, ego_positions=positions,
        ego_headings=headings, base_future=base,
        cached_waypoints=cached_waypoints)
    if response is None:
        return base
    if response_actor_ids is not None:
        response_actor_ids.append(int(actor.id))
    future = _actor_future_poses(
        agent.world_map, (location.x, location.y, location.z),
        (velocity.x, velocity.y), yaw, response,
        vehicle=actor.type_id.startswith("vehicle."))
    # Preserve the original real-time uncertainty even as path progress slows.
    return [(xy, angle, max(original[2], uncertainty) + min(.6, .2 * seconds))
            for (xy, angle, uncertainty), original, seconds in zip(future, base, times)]


_VERTICAL_CONVERGENCE_HORIZON_SECONDS = 3.0
_VERTICAL_CONVERGENCE_MAX_GAP_M = 8.0
_VERTICAL_CONVERGENCE_MIN_SPEED_MPS = 0.2


def _vertical_layer_may_converge(ego: Any, actor: Any) -> bool:
    """Keep a ramping cross-road actor in the forecast before contact.

    The native same-level gate is correct for an overpass with a stable height,
    but a CARLA actor entering a junction can be below the ego plane while its
    road rises toward the same conflict zone.  A current-only height check then
    drops the actor from the forecast until it is too late to brake.  Include
    only actors whose measured vertical motion is actually closing the gap and
    reaches the ego plane within the native collision horizon; stable separated
    overpasses remain excluded.  The unchanged 2-D OBB/road checks remain the
    final authority after this conservative prefilter.
    """
    from src.onsite_common.teacher.v4.takeover import _same_vertical_layer

    location = actor.get_location()
    extent = actor.bounding_box.extent
    if _same_vertical_layer(ego, location.z, extent.z):
        return True
    ego_z = float(ego.get_location().z)
    actor_z = float(location.z)
    vertical_speed = float(actor.get_velocity().z)
    gap = actor_z - ego_z
    if not all(math.isfinite(value) for value in (ego_z, actor_z, vertical_speed, gap)):
        return False
    if abs(gap) > _VERTICAL_CONVERGENCE_MAX_GAP_M:
        return False
    if abs(vertical_speed) < _VERTICAL_CONVERGENCE_MIN_SPEED_MPS:
        return False
    time_to_ego_plane = -gap / vertical_speed
    return -0.25 <= time_to_ego_plane <= _VERTICAL_CONVERGENCE_HORIZON_SECONDS


def _execution_actor_snapshot(agent, times):
    """Cache only actor metadata/base paths, never candidate clearance.

    _select_safe_execution starts a new cache for each real planning frame.
    Every candidate retains its own response and OBB/road/signal checks.
    """
    from src.onsite_common.teacher.v4.takeover import _same_vertical_layer
    cache = getattr(agent, "_onsite_execution_actor_snapshot", None)
    key = tuple(times)
    if cache is not None and key in cache:
        return cache[key]
    ego = agent._vehicle
    actors = []
    for actor in agent._world.get_actors():
        if actor.id == ego.id or not actor.type_id.startswith(("vehicle.", "walker.")):
            continue
        location = actor.get_location()
        other_box = actor.bounding_box
        if not _vertical_layer_may_converge(ego, actor):
            continue
        actors.append((actor, _actor_base_execution_future(agent, actor, times),
                       (other_box.location.x, other_box.location.y),
                       math.radians(other_box.rotation.yaw),
                       (other_box.extent.x, other_box.extent.y)))
    if cache is not None:
        cache[key] = tuple(actors)
    return tuple(actors)


def _world_execution_poses(agent: Any, poses):
    """Convert one native forecast with the actual current actor pose."""
    poses = np.asarray(poses, dtype=np.float64)
    if (poses.ndim != 2 or poses.shape[1] != 3 or len(poses) < 2
            or not np.isfinite(poses).all()):
        raise ValueError("execution safety requires finite poses sampled at 10 Hz")
    transform = agent._vehicle.get_transform()
    yaw = math.radians(transform.rotation.yaw)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    origin = np.array([transform.location.x, transform.location.y])
    return poses[:, :2] @ rotation.T + origin, poses[:, 2] + yaw, transform






def _crossing_traffic(agent: Any):
    """Current same-level actors moving across the ego heading."""
    from src.onsite_common.teacher.v4.takeover import _same_vertical_layer
    ego = agent._vehicle
    yaw = math.radians(ego.get_transform().rotation.yaw)
    right = np.array([-math.sin(yaw), math.cos(yaw)])
    for actor in agent._world.get_actors():
        if actor.id == ego.id or not actor.type_id.startswith(("vehicle.", "walker.")):
            continue
        velocity = actor.get_velocity()
        moving = np.array([velocity.x, velocity.y], dtype=np.float64)
        speed = float(np.linalg.norm(moving))
        if speed < .3 or abs(float(moving @ right)) < speed / math.sqrt(2.):
            continue
        if _same_vertical_layer(ego, actor.get_location().z, actor.bounding_box.extent.z):
            yield actor


def has_crossing_traffic(agent: Any) -> bool:
    return next(_crossing_traffic(agent), None) is not None


def crossing_stop_blocker(agent: Any, poses):
    """Retain a safe stopping body before entering observed crossing traffic.

    This supplements the ordinary all-actor execution gate. A same-direction
    follower is not crossing traffic; its unchanged nominal collision forecast
    remains mandatory. No actor is exempted from that existing gate.
    """
    from src.onsite_common.teacher.v4.takeover import (
        _obb_overlap, _box_center)
    positions, headings, transform = _world_execution_poses(agent, poses)
    ego = agent._vehicle
    box = ego.bounding_box
    times = [index * .1 for index in range(len(positions))]
    for actor in _crossing_traffic(agent):
        other = actor.bounding_box
        future = _actor_execution_future(agent, actor, times, positions, headings)
        for index, ((position, heading), (other_position, angle, uncertainty)) in enumerate(
                zip(zip(positions, headings), future)):
            # Use the existing lane-forecast uncertainty bound for a longer
            # crossing horizon as well; observed script motion may change lanes.
            margin = .2 + max(uncertainty, min(.6, .2 * times[index]))
            if _obb_overlap(
                    _box_center(position, heading, (box.location.x, box.location.y)),
                    heading + math.radians(box.rotation.yaw),
                    (box.extent.x, box.extent.y),
                    _box_center(other_position, angle, (other.location.x, other.location.y)),
                    angle + math.radians(other.rotation.yaw),
                    (other.extent.x, other.extent.y), margin):
                return "crossing_stop actor={} forecast_seconds={:.2f}".format(
                    actor.id, index * .1)
    return None


def execution_blocker(agent: Any, poses):
    """Check the native-controller forecast against physical bodies and road.

    Lane-aligned vehicles follow unambiguous native bends; other actors use
    constant velocity. Garage signal and interaction planning still runs first.
    """
    import carla
    from src.onsite_common.teacher.v4.takeover import (
        _obb_overlap, _box_center, red_light_sweep_trigger)
    agent._onsite_execution_interactive_vehicle_ids = []
    response_ids = []
    ego = agent._vehicle
    positions, headings, transform = _world_execution_poses(agent, poses)
    box = ego.bounding_box
    times = [index * .1 for index in range(len(poses))]
    actors = []
    for actor, base_future, offset, box_rotation, extents in _execution_actor_snapshot(agent, times):
        future = _actor_execution_future(
            agent, actor, times, positions, headings,
            response_actor_ids=response_ids, base_future=base_future)
        actors.append((actor.id, future, offset, box_rotation, extents))
    ego_offset = (box.location.x, box.location.y)
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    borrowed_side = (corridor[0] if corridor is not None
                     and corridor[1] <= agent._waypoint_planner.route_index <= corridor[2]
                     else None)
    for index, (position, heading) in enumerate(zip(positions, headings)):
        center = _box_center(position, heading, ego_offset)
        box_yaw = heading + math.radians(box.rotation.yaw)
        for actor_id, future, offset, box_rotation, extents in actors:
            other, other_yaw, uncertainty = future[index]
            if _obb_overlap(center, box_yaw, (box.extent.x, box.extent.y),
                            _box_center(other, other_yaw, offset),
                            other_yaw + box_rotation, extents, .2 + uncertainty):
                return "collision actor={} forecast_seconds={:.2f}".format(actor_id, index * .1)
        # Match the official OffRoadTest predicate on the predicted vehicle
        # position.  Body collision remains a separate OBB safety check.
        point = carla.Location(
            x=float(center[0]), y=float(center[1]),
            z=float(transform.location.z))
        road_cache = getattr(agent, "_onsite_execution_road_cache", None)
        road_key = (point.x, point.y, point.z, borrowed_side)
        if road_cache is None or road_key not in road_cache:
            drivable = _native_drivable_area(
                agent.world_map, point, carla, borrowed_side=borrowed_side)
            if road_cache is not None:
                road_cache[road_key] = drivable
        else:
            drivable = road_cache[road_key]
        if not drivable:
            return "offroad forecast_seconds={:.2f}".format(index * .1)
    # Reuse the finite native stop-line crossing check with actual predicted
    # execution, not the desired route polyline.
    _, bound_signal = current_route_signal(agent)
    if red_light_sweep_trigger(np.column_stack((positions, headings)), ego,
                               bound_signal=bound_signal) is not None:
        return "red_light"
    agent._onsite_execution_interactive_vehicle_ids = response_ids
    return None


def _native_drivable_area(carla_map: Any, point: Any, carla: Any,
                           *, borrowed_side: Any = None) -> bool:
    """Match the official center predicate, resolving a verified internal seam.

    CARLA may project a center to the nearer of two Driving lanes, then return
    None at their shared broken line even when the other lane contains it.
    Only an active body-validated detour may use that adjacent lane, within a
    0.1 m band of the internal line. Exterior road edges remain fail-closed.
    """
    if (carla_map.get_waypoint(point, project_to_road=False) is not None
            or carla_map.get_waypoint(
                point, project_to_road=False,
                lane_type=carla.LaneType.Parking) is not None):
        return True
    if borrowed_side not in ("left", "right"):
        return False
    nearest = carla_map.get_waypoint(point, project_to_road=True)
    if nearest is None:
        return False
    pairs = ((nearest, nearest.get_right_lane()),
             (nearest.get_left_lane(), nearest)) if borrowed_side == "right" else (
             (nearest, nearest.get_left_lane()),
             (nearest.get_right_lane(), nearest))
    for original, borrowed in pairs:
        if (original is None or borrowed is None
                or original.road_id != borrowed.road_id
                or original.lane_id * borrowed.lane_id <= 0
                or str(getattr(original.lane_type, "name", "")).lower() != "driving"
                or str(getattr(borrowed.lane_type, "name", "")).lower() != "driving"):
            continue
        for lane in (original, borrowed):
            center = lane.transform.location
            yaw = math.radians(float(lane.transform.rotation.yaw))
            lateral = (-(point.x - center.x) * math.sin(yaw)
                       + (point.y - center.y) * math.cos(yaw))
            half_width = float(lane.lane_width) / 2.0
            if (abs(abs(lateral) - half_width) <= 0.1
                    and abs(lateral) <= half_width + 1e-3
                    and abs(point.z - center.z) <= 2.0):
                return True
    return False


def forecast_ego_boxes(agent, transform, current_speed, num_frames, target_speed, route_points):
    """Predict privileged hazard boxes with the actual native controller."""
    import math
    import carla
    controller = agent._onsite_controller
    yaw = math.radians(transform.rotation.yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    origin = np.array([transform.location.x, transform.location.y])
    local_route = (np.asarray(route_points)[:, :2] - origin) @ rotation
    corridor = getattr(agent, "_onsite_detour_borrowed_corridor", None)
    if corridor is not None and int(agent._waypoint_planner.route_index) <= int(corridor[2]):
        # Match the Teacher's actual private route target, while keeping both
        # the incoming Student frame and its PID history untouched.
        controller = copy.deepcopy(controller)
        bind_teacher_detour_navigation(agent, controller, local_route)
    poses = controller.forecast(
        local_route, min(float(target_speed), controller.maximum_speed_mps),
        forecast_model(agent), steps=num_frames, sample_every=1)[1:]
    box = agent._vehicle.bounding_box
    slow = current_speed < agent.config.extent_ego_bbs_speed_threshold
    factor_x = (agent.config.slow_speed_extent_factor_ego if slow
                else agent.config.high_speed_extent_factor_ego_x)
    factor_y = (agent.config.slow_speed_extent_factor_ego if slow
                else agent.config.high_speed_extent_factor_ego_y)
    boxes = []
    for pose in poses:
        position = origin + rotation @ pose[:2]
        heading = yaw + pose[2]
        c, s = math.cos(heading), math.sin(heading)
        center = carla.Location(
            x=float(position[0] + c * box.location.x - s * box.location.y),
            y=float(position[1] + s * box.location.x + c * box.location.y),
            z=float(transform.location.z + box.location.z))
        predicted = carla.BoundingBox(center, carla.Vector3D(
            x=box.extent.x * factor_x, y=box.extent.y * factor_y, z=box.extent.z))
        predicted.rotation = carla.Rotation(
            pitch=transform.rotation.pitch + box.rotation.pitch,
            yaw=math.degrees(heading) + box.rotation.yaw,
            roll=transform.rotation.roll + box.rotation.roll)
        boxes.append(predicted)
    return boxes


def bind_teacher_detour_navigation(agent: Any, controller: Any,
                                   local_route: np.ndarray) -> None:
    """Use a near path target only during a verified static entry.

    The native PID's aim distance is unchanged. Matching its spatial horizon
    prevents a distant return segment from flattening a low-speed lane change.
    Both hazard and executable forecasts retain this exact target policy.
    """
    if (getattr(agent, "_onsite_static_recovery_hold", None) is not None
            or getattr(agent, "_onsite_static_detour_actor_ids", None)):
        controller.use_teacher_navigation_target(local_route)
    else:
        controller.use_teacher_navigation_target(local_route)
