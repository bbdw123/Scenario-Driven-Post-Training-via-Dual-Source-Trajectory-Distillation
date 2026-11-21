"""Observe official propulsion without changing it; adapt Teacher rollouts only.

The observation becomes available after an actual behavior tick. No route ID,
initial timestamp, velocity coincidence or training-source inference is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import inspect
import math
from pathlib import Path
import sys
from typing import Any, Optional
import weakref

import numpy as np

_OFFICIAL_SOURCE = ("third_party/official/competition/"
                    "onsite-train-test-integration/scenario_runner/"
                    "srunner/scenarios/safety_common.py")
_OFFICIAL_SHA = "a1c9ad7fcddd47bd12dd87f3164936247c4bcf5fbafafaf0eb2be55a44e5cd76"
_RECORDS = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class ForcedMotionPhase:
    speed_mps: float
    minimum_throttle: float
    remaining_seconds: float
    start_game_time: float
    observed_game_time: float
    observed_world_frame: int
    ego_actor_id: int
    world_id: int

    def diagnostics(self):
        return {**self.__dict__, "source": "verified_official_running_node",
                "braking_can_decelerate": False}


def _status(value):
    return str(getattr(value, "name", value)).upper().split(".")[-1]


def _observe_update(node, result, timer):
    if _status(result) != "RUNNING":
        _RECORDS.pop(node, None)
        return
    ego = node._ego_vehicle
    now = float(timer.get_time())
    start = float(node._start_time)
    speed, throttle = float(node._speed), float(node._throttle)
    remaining = float(node._duration) - (now - start)
    if (not all(math.isfinite(value) for value in
                (now, start, speed, throttle, remaining))
            or now < start or speed < 0 or not 0 <= throttle <= 1
            or remaining <= 0):
        raise ValueError("invalid RUNNING official propulsion observation")
    _RECORDS[node] = (ForcedMotionPhase(
        speed, throttle, remaining, start, now, int(timer.get_frame()),
        int(ego.id), int(ego.get_world().id)), timer)


def _wrap_update(cls):
    """Transparent Teacher observation; original return and exception survive."""
    original = cls.update
    if getattr(original, "_onsite_read_only_force_observer", False):
        return
    timer = original.__globals__["GameTime"]

    @functools.wraps(original)
    def update(node, *args, **kwargs):
        try:
            result = original(node, *args, **kwargs)
        except BaseException:
            _RECORDS.pop(node, None)
            raise
        try:
            _observe_update(node, result, timer)
        except Exception as exc:
            # An observer cannot change the official behavior's outcome.
            # Its error is surfaced to Teacher before any prediction is used.
            _RECORDS[node] = (exc, timer)
        return result

    update._onsite_read_only_force_observer = True
    cls.update = update


def install_observer(root: Path) -> int:
    """Observe already-loaded verified classes, including existing instances."""
    source = (root / _OFFICIAL_SOURCE).resolve()
    classes = set()
    for module in tuple(sys.modules.values()):
        if module is None or not getattr(module, "__file__", None):
            continue
        if Path(module.__file__).resolve() != source:
            continue
        cls = getattr(module, "ForceEgoForwardSpeed", None)
        if cls is not None and inspect.isclass(cls):
            classes.add(cls)
    if classes and hashlib.sha256(source.read_bytes()).hexdigest() != _OFFICIAL_SHA:
        raise ValueError("Teacher official propulsion observer source SHA mismatch")
    for cls in classes:
        _wrap_update(cls)
    return len(classes)


def observed_phase(ego: Any) -> Optional[ForcedMotionPhase]:
    """Require live identity, current lifecycle and a fresh real node update."""
    matches = []
    for node, (record, timer) in list(_RECORDS.items()):
        actor = getattr(node, "_ego_vehicle", None)
        if actor is None or int(actor.id) != int(ego.id):
            continue
        if not actor.is_alive or not ego.is_alive or _status(node.status) != "RUNNING":
            continue
        if int(actor.get_world().id) != int(ego.get_world().id):
            continue
        if isinstance(record, Exception):
            raise RuntimeError("Teacher propulsion observation failed") from record
        now, frame = float(timer.get_time()), int(timer.get_frame())
        age = now - record.observed_game_time
        if (not math.isfinite(now) or not 0 <= age <= .100001
                or not 0 <= frame - record.observed_world_frame <= 2
                or float(node._start_time) != record.start_game_time
                or int(ego.get_world().id) != record.world_id):
            raise RuntimeError("Teacher RUNNING propulsion observation is stale")
        remaining = record.remaining_seconds - age
        if remaining > 1e-9:
            matches.append(ForcedMotionPhase(
                record.speed_mps, record.minimum_throttle, remaining,
                record.start_game_time, record.observed_game_time,
                record.observed_world_frame, record.ego_actor_id, record.world_id))
    if len(matches) > 1:
        raise RuntimeError("Teacher has conflicting live propulsion nodes")
    return matches[0] if matches else None


class _ForcedMotionModel:
    """One fresh native-steering rollout with the observed longitudinal override."""

    def __init__(self, model: Any, phase: ForcedMotionPhase):
        self._model, self._phase = model, phase
        self.time_step = model.time_step
        self._tick = 0

    def forecast_ego_vehicle(self, location, heading, speed, action):
        active = self._tick * self.time_step < self._phase.remaining_seconds - 1e-9
        self._tick += 1
        if not active:
            return self._model.forecast_ego_vehicle(location, heading, speed, action)
        effective = np.asarray(action, dtype=np.float64).copy()
        effective[1] = max(effective[1], self._phase.minimum_throttle)
        effective[2] = 0.
        speed = np.full_like(np.asarray(speed, dtype=np.float64), self._phase.speed_mps)
        position, angle, _ = self._model.forecast_ego_vehicle(
            location, heading, speed, effective)
        return position, angle, speed


def forecast_model(agent: Any):
    phase = getattr(agent, "_onsite_forced_motion_phase", None)
    return agent.ego_model if phase is None else _ForcedMotionModel(agent.ego_model, phase)
