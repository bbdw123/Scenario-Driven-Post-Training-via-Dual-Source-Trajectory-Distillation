"""Teacher execution through the unchanged native UniAD PID.

Common coordinates are forward/right. The native controller consumes right/
forward. Its incoming PID history comes from the actual Student call. Junction connections
keep the original Student navigation target. A verified borrowed-lane detour may
use its safe route as the Teacher target; the Student target remains unchanged.
"""
from __future__ import annotations

from collections import deque
from numbers import Real
from typing import Any, Mapping

import numpy as np


def execute_native(controller: Any, plan: np.ndarray, speed: float,
                   target: np.ndarray):
    """Mirror the official agent's post-PID priority and limits exactly."""
    plan = np.asarray(plan, dtype=np.float32)
    target = np.asarray(target, dtype=np.float64)
    if (plan.shape != (6, 2) or target.shape != (2,)
            or not np.isfinite(plan).all() or not np.isfinite(target).all()
            or not np.isfinite(speed)):
        raise ValueError("invalid native controller trajectory/state")
    # The official speedometer reports signed forward velocity, including
    # small negative values while stopped. Preserve that exact PID input.
    # The original controller divides by desired speed for a stopped plan.
    # NumPy's inf/nan behavior is intentional; the brake-speed condition wins.
    with np.errstate(divide="ignore", invalid="ignore"):
        steer, throttle, brake, metadata = controller.control_pid(
            plan, np.asarray(speed), target)
    if brake < 0.05:
        brake = 0.0
    if throttle > brake:
        brake = 0.0
    if speed > 5.0:
        throttle = 0.0
    control = dict(steer=float(np.clip(float(steer), -1, 1)),
                   throttle=float(np.clip(float(throttle), 0, .75)),
                   brake=float(np.clip(float(brake), 0, 1)))
    return control, metadata


def _snapshot_native_pid(controller: Any):
    """Copy the pinned native PID's complete scalar/deque state independently.

    Control still calls the original class and control_pid method. Unknown state
    shapes are errors; this is an exact state copy, never another controller.
    """
    fields = {"turn_controller", "speed_controller", "max_throttle", "brake_speed",
              "brake_ratio", "clip_delta", "aim_dist", "angle_thresh", "dist_thresh"}
    pid_fields = {"_K_P", "_K_I", "_K_D", "_window", "_max", "_min"}
    if type(controller).__name__ != "PIDController" or set(vars(controller)) != fields:
        raise TypeError("native PID snapshot requires the complete pinned controller state")
    clone = type(controller).__new__(type(controller))
    for name, value in vars(controller).items():
        if name not in ("turn_controller", "speed_controller"):
            if not isinstance(value, Real):
                raise TypeError("native PID snapshot requires scalar controller parameters")
            setattr(clone, name, value)
            continue
        if type(value).__name__ != "PID" or set(vars(value)) != pid_fields:
            raise TypeError("native PID snapshot requires the complete pinned scalar PID state")
        window = value._window
        if not isinstance(window, deque) or not all(isinstance(error, Real) for error in window):
            raise TypeError("native PID snapshot requires a scalar deque history")
        branch = type(value).__new__(type(value))
        for key, parameter in vars(value).items():
            if key == "_window":
                parameter = deque(window, maxlen=window.maxlen)
            elif not isinstance(parameter, Real):
                raise TypeError("native PID snapshot requires scalar PID parameters")
            setattr(branch, key, parameter)
        setattr(clone, name, branch)
    return clone


class UniADControllerFrame:
    """One incoming PID state; isolated previews and a single selected result."""

    maximum_speed_mps = 5.0

    def __init__(self, controller: Any, speed: float, target_xy):
        self._incoming = _snapshot_native_pid(controller)
        self.speed = float(speed)
        self.target = np.asarray(target_xy, dtype=np.float64).copy()
        self._selected = None
        if self.target.shape != (2,) or not np.isfinite(self.target).all():
            raise ValueError("controller requires exact current navigation target")

    def _teacher_target(self, local_route):
        from src.onsite_common.teacher.v4.control_backend.planning import route_trajectory
        route = np.asarray(local_route, dtype=np.float64)
        if route.ndim != 2 or route.shape[1] != 2 or len(route) < 2 or not np.isfinite(route).all():
            raise ValueError("Teacher route navigation requires a finite local route")
        # Teacher navigation must describe the immediate verified detour. A
        # fixed 15 m target can already lie on its return and cause the native
        # PID to suppress a needed turn. Use the original PID's own aim distance;
        # its gains, aim selector and Student navigation remain unchanged.
        distance = float(self._incoming.aim_dist)
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Teacher navigation requires positive native aim distance")
        trajectory, _ = route_trajectory(route, distance / 3.)
        return np.asarray(trajectory[-1, ::-1], dtype=np.float64).copy()


    def use_teacher_navigation_target(self, local_route):
        """Aim the unchanged PID along the Teacher's validated private route.

        The Student has already run with its original target. Only the Teacher
        preview and selected control use this route point; incoming PID errors
        are preserved and the exact target is recorded for label replay.
        """
        if self._selected is not None:
            raise RuntimeError("Teacher navigation target cannot change after selection")
        self.target = self._teacher_target(local_route)
        self._teacher_navigation = True

    def preview(self, trajectory_xy):
        pid = _snapshot_native_pid(self._incoming)
        return execute_native(pid, np.asarray(trajectory_xy)[:, ::-1],
                              self.speed, self.target)

    def select(self, trajectory_xy):
        pid = _snapshot_native_pid(self._incoming)
        control, _ = execute_native(pid, np.asarray(trajectory_xy)[:, ::-1],
                                    self.speed, self.target)
        self._selected = pid
        return control

    def commit(self):
        if self._selected is None:
            raise RuntimeError("Teacher controller has no selected trajectory")
        return self._selected

    def record(self) -> Mapping[str, Any]:
        return {
            "speed_mps": self.speed,
            "navigation_target_right_forward": self.target.tolist(),
            "turn_errors": list(self._incoming.turn_controller._window),
            "speed_errors": list(self._incoming.speed_controller._window),
        }

    def route_command(self, trajectory_xy):
        """Keep the near path while satisfying the native aim/tangent selector.

        Aim is one of points 0..4; point 5 only affects the terminal tangent and
        pair-midpoint choice. Adjust that final segment independently instead
        of rotating the whole detour to satisfy a distant tangent condition.
        Segment lengths preserve the original PID's requested speed.
        """
        plan = np.asarray(trajectory_xy, dtype=np.float32)
        _, metadata = self.preview(plan)
        forward_bound = 1.0 - 1e-6
        if (metadata["desired_speed"] < self._incoming.brake_speed
                or (abs(metadata["angle"]) <= forward_bound
                    and abs(metadata["angle"] - metadata["angle_final"]) < 1e-7)):
            return plan
        nav = float(metadata["angle_target"])
        bound = min(forward_bound, max(0., abs(nav) - 1e-6))
        width = self._incoming.angle_thresh - 1e-6

        def bearing(point):
            return (np.pi / 2 - np.arctan2(point[0], point[1])) / (np.pi / 2)

        def terminal(command):
            if self.target[1] < self._incoming.dist_thresh:
                segment = command[-1] - command[-2]
                angle = np.clip(bearing(segment), nav - width, nav + width)
                heading = angle * np.pi / 2
                command[-1] = command[-2] + np.linalg.norm(segment) * np.array(
                    [np.cos(heading), np.sin(heading)])
            return np.asarray(command, dtype=np.float32)

        def reachable_angles(angle):
            # Native bearings have period four (one unit is 90 degrees).
            # A left-rear point is near the negative boundary geometrically,
            # even though the native atan2 expression returns a value near 3.
            # Search the equivalent turns before choosing by geometric error.
            return sorted({float(np.clip(angle + turn, -bound, bound))
                           for turn in (-4., 0., 4.)})

        candidates = []
        for point in plan[:-1]:
            angle = bearing(point)
            for projected in reachable_angles(angle):
                delta = (projected - angle) * np.pi / 2
                c, s = np.cos(delta), np.sin(delta)
                candidates.append(terminal(plan @ np.array([[c, s], [-s, c]])))
        # Rays use the same forward aim interval and independent terminal
        # selector constraint as the rotated near-path candidates.
        distance = np.cumsum(np.linalg.norm(
            np.diff(np.vstack([np.zeros((1, 2)), plan]), axis=0), axis=1))
        for projected in reachable_angles(metadata["angle"]):
            angle = projected * np.pi / 2
            candidates.append(terminal(distance[:, None] * [np.cos(angle), np.sin(angle)]))
        ranked = [(float(np.sum((command[:-1] - plan[:-1]) ** 2) * 5
                         + np.sum((command[-1] - plan[-1]) ** 2)), command)
                  for command in candidates]
        # Stable sorting preserves the exhaustive min's first-on-tie rule.
        # The first feasible candidate is the same winner; preview clones PID
        # state, so omitted previews cannot affect the selected control.
        for _, command in sorted(ranked, key=lambda candidate: candidate[0]):
            _, result = self.preview(command)
            if (abs(result["angle"]) <= 1.
                    and abs(result["angle"] - result["angle_final"]) < 2e-6):
                return command
        raise ValueError("Teacher command has no native-selector-consistent projection")


    def forecast(self, route_xy, target_speed, model, *, steps=60, sample_every=2,
                 replan_every=1, stop_after_steps=None,
                 initial_command_speed=None, acceleration=None, deceleration=None):
        """Predict native PID execution with an explicit replanning cadence.

        The default preserves the 20 Hz native forecast. Safety callers may hold
        a validated command for a small number of native ticks to avoid repeating
        the expensive candidate projection at every forecast substep.

        The original target stays fixed in world coordinates. A Teacher private route
        updates its verified route target each forecast tick, as live control does.
        An optional command-speed ramp starts with the exact current command;
        its cap is distinct from that command. The same cloned PID consumes the
        whole ramp and braking tail. Live collection rechecks each new frame.
        """
        from src.onsite_common.teacher.v4.control_backend.planning import route_trajectory
        route = np.asarray(route_xy, dtype=np.float64)
        if (route.ndim != 2 or route.shape[1] != 2 or len(route) < 2
                or not np.isfinite(route).all() or not np.isfinite(target_speed)
                or target_speed < 0):
            raise ValueError("invalid forecast route/speed")
        if abs(float(model.time_step) - .05) > 1e-9:
            raise ValueError("controller forecast requires 20 Hz dynamics")
        if (not isinstance(steps, int) or not isinstance(sample_every, int)
                or steps < 1 or sample_every < 1 or steps % sample_every):
            raise ValueError("forecast requires whole native time steps")
        if (isinstance(replan_every, bool) or not isinstance(replan_every, int)
                or replan_every < 1):
            raise ValueError("forecast replanning cadence must be a positive integer")
        if stop_after_steps is not None and (
                isinstance(stop_after_steps, bool)
                or not isinstance(stop_after_steps, int)
                or not 0 <= stop_after_steps < steps):
            raise ValueError("forecast stop tick must precede the final tick")
        ramp = any(value is not None for value in (initial_command_speed, acceleration, deceleration))
        if ramp and (
                initial_command_speed is None or acceleration is None or deceleration is None
                or not np.isfinite(initial_command_speed)
                or not np.isfinite(acceleration) or not np.isfinite(deceleration)
                or initial_command_speed < 0 or acceleration <= 0 or deceleration <= 0):
            raise ValueError("forecast ramp requires finite nonnegative start and positive acceleration/deceleration")
        nav = self.target[::-1].copy()
        pid = _snapshot_native_pid(self._incoming)
        location, heading, speed = np.zeros(3), 0., np.array([self.speed])
        result = [[0., 0., 0.]]
        command = None
        # Exact last-value reuse stays inside this one simulated forecast.
        # Geometry metadata precedes both native PID history updates; only
        # these pure values may be reused. Actual PID still runs every tick.
        pose_key = proposal_key = projected_key = None
        static_pid_key = tuple(
            (name, np.asarray(value).dtype.str, np.asarray(value).tobytes())
            for name, value in sorted(vars(pid).items())
            if name not in ("turn_controller", "speed_controller"))
        for tick in range(steps):
            yaw = float(np.asarray(heading).reshape(-1)[0])
            current_pose_key = (location[:2].tobytes(), np.float64(yaw).tobytes())
            if current_pose_key != pose_key:
                c, s = np.cos(yaw), np.sin(yaw)
                rotation = np.array([[c, -s], [s, c]])
                local_route = (route - location[:2]) @ rotation
                local_target = (self._teacher_target(local_route)[::-1]
                                if getattr(self, "_teacher_navigation", False)
                                else (nav - location[:2]) @ rotation)
                pose_key = current_pose_key
            current_speed = float(np.asarray(speed).reshape(-1)[0])
            if stop_after_steps is not None and tick >= stop_after_steps:
                command = np.zeros((6, 2), dtype=np.float32)
            elif command is None or tick % replan_every == 0:
                command_speed = target_speed
                if ramp:
                    if initial_command_speed <= target_speed:
                        command_speed = min(target_speed, initial_command_speed
                                            + acceleration * model.time_step * tick)
                    else:
                        command_speed = max(target_speed, initial_command_speed
                                            - deceleration * model.time_step * tick)
                current_proposal_key = (pose_key, np.float64(command_speed).tobytes())
                if current_proposal_key != proposal_key:
                    proposal, _ = route_trajectory(local_route, command_speed)
                    proposal_key = current_proposal_key
                current_projected_key = (
                    proposal_key, np.float64(current_speed).tobytes(),
                    local_target.tobytes(), static_pid_key)
                if current_projected_key != projected_key:
                    predicted = UniADControllerFrame(pid, current_speed, local_target[::-1])
                    projected_command = predicted.route_command(proposal)
                    projected_key = current_projected_key
                command = projected_command
            control, _ = execute_native(pid, command[:, ::-1], current_speed,
                                        local_target[::-1])
            location, heading, speed = model.forecast_ego_vehicle(
                location, heading, speed,
                np.array([control["steer"], control["throttle"], control["brake"]]))
            if (tick + 1) % sample_every == 0:
                result.append([float(location[0]), float(location[1]),
                               float(np.asarray(heading).reshape(-1)[0])])
        result = np.asarray(result)
        if result.shape != (steps // sample_every + 1, 3) or not np.isfinite(result).all():
            raise ValueError("invalid native execution forecast")
        return result
