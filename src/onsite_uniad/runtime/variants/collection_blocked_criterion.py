"""Accelerated blocked criterion with no scenario-timeout suspension.

Official ScenarioTimeout disables ActorBlockedTest for the duration of a
scenario (up to 240 game seconds in HighwayExit). That defeats the explicitly
selected collection blocked bound. The original evaluator
continues to import the unmodified official ActorBlockedTest.
"""

import os
import py_trees

from srunner.scenariomanager.scenarioatomics.atomic_criteria import (
    ActorBlockedTest, CarlaDataProvider, GameTime)


def _signal_is_red_or_yellow(signal):
    """Return whether a CARLA signal currently forbids entering the junction."""
    try:
        state = signal.get_state()
        name = str(getattr(state, "name", state)).lower()
        return name in ("red", "yellow")
    except (AttributeError, RuntimeError, TypeError):
        return False


def _nearby_signal_wait(actor, max_distance=20.0):
    """Find a red/yellow signal on the ego's current lane before its trigger.

    CARLA only makes ``actor.is_at_traffic_light()`` true after the vehicle
    enters the light trigger volume. At a normal stop line the vehicle can be
    8--15 m before that volume. Use the supported lane-scoped CARLA query and
    the signal's stop waypoints, so an adjacent approach signal cannot pause
    the blocked timer. Missing APIs or ambiguous lane association fail closed.
    """
    try:
        world = actor.get_world()
        carla_map = world.get_map()
        ego_location = actor.get_location()
        ego_waypoint = carla_map.get_waypoint(ego_location)
        if ego_waypoint is None:
            return False
        signals = world.get_traffic_lights_from_waypoint(
            ego_waypoint, float(max_distance))
        actor_tf = actor.get_transform()
        actor_loc = actor_tf.location
        import math
        yaw = float(actor_tf.rotation.yaw) * math.pi / 180.0
        fx, fy = math.cos(yaw), math.sin(yaw)
        for signal in signals:
            if not _signal_is_red_or_yellow(signal):
                continue
            stop_waypoints = signal.get_stop_waypoints()
            for stop in stop_waypoints:
                if (getattr(stop, "road_id", None), getattr(stop, "lane_id", None)) != (
                        getattr(ego_waypoint, "road_id", None),
                        getattr(ego_waypoint, "lane_id", None)):
                    continue
                point = stop.transform.location
                dx = float(point.x) - float(actor_loc.x)
                dy = float(point.y) - float(actor_loc.y)
                distance = (dx * dx + dy * dy) ** 0.5
                if distance > max_distance:
                    continue
                longitudinal = dx * fx + dy * fy
                if longitudinal >= -1.0:
                    return True
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    return False


def _legal_signal_wait(actor):
    """Return true only for a signal that can stop the actor's current lane.

    CARLA's direct ``is_at_traffic_light`` flag is not lane-scoped: a trigger
    volume for a neighbouring approach can be active while the ego is blocked
    by an unrelated vehicle.  Accept that fast path only after the signal's
    stop waypoint is verified against the ego waypoint and longitudinal
    position.  Before the trigger volume, use the same lane-scoped query with
    a bounded 20 m stop-line look-ahead.  Missing or ambiguous state fails
    closed and leaves the normal 60 s blocked rule active.
    """
    try:
        signal = actor.get_traffic_light() if actor.is_at_traffic_light() else None
        if signal is not None and _signal_is_red_or_yellow(signal):
            # Reuse the lane and stop-line validation instead of trusting the
            # unscoped trigger-volume flag.  This also handles a stale CARLA
            # trigger that belongs to another approach.
            world = actor.get_world()
            carla_map = world.get_map()
            ego_waypoint = carla_map.get_waypoint(actor.get_location())
            if ego_waypoint is not None:
                stop_waypoints = signal.get_stop_waypoints()
                for stop in stop_waypoints:
                    if (getattr(stop, "road_id", None), getattr(stop, "lane_id", None)) != (
                            getattr(ego_waypoint, "road_id", None),
                            getattr(ego_waypoint, "lane_id", None)):
                        continue
                    # The direct trigger is already active; lane identity is
                    # the decisive check.  Distance is intentionally omitted
                    # because CARLA may report the trigger after the line.
                    return True
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return _nearby_signal_wait(actor)


class CollectionActorBlockedTest(ActorBlockedTest):
    """Apply the bound while pausing it for a lawful signal stop."""

    def update(self):
        blackboard = py_trees.blackboard.Blackboard()
        # ScenarioTimeout's switch is consumed only by ActorBlockedTest.
        # A route-specific accelerated rule must not silently become 240 s.
        if blackboard.get("AC_SwitchActorBlockedTest") is not None:
            blackboard.set("AC_SwitchActorBlockedTest", None, overwrite=True)
        self._active = True
        if os.environ.get("ONSITE_COLLECT_SENSOR") != "1":
            return super().update()
        if _legal_signal_wait(self.actor):
            # ActorBlockedTest measures from _time_last_valid_state even when
            # the vehicle is stationary. Reset that origin on every legal
            # signal frame, then let the pinned implementation do the normal
            # speed/event bookkeeping.
            self._time_last_valid_state = GameTime.get_time()
        return super().update()
