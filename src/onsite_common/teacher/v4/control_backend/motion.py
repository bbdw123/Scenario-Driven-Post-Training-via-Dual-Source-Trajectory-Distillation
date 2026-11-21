"""Read-only velocity view for actors moved by scripted CARLA trajectories.

Some scenario behaviors advance an actor's transform each tick while CARLA's
physics velocity remains zero. The Teacher must forecast the motion it actually
observes, without changing the actor or the official scenario.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import functools
import hashlib
import inspect
import math
from pathlib import Path
import sys
import weakref
from typing import Any, Dict, FrozenSet, Iterator, Tuple


_BACKGROUND_SOURCE = ("third_party/official/competition/"
                      "onsite-train-test-integration/scenario_runner/"
                      "srunner/scenarios/background_activity.py")
_BACKGROUND_SHA = "5ac96830302592a28b56059a6041ee69f75a78c5ba8091b9f733a7f6eecb4769"
_AUTOPILOT_SOURCE = ("third_party/official/competition/"
                     "onsite-train-test-integration/scenario_runner/"
                     "srunner/scenariomanager/scenarioatomics/atomic_behaviors.py")
_AUTOPILOT_SHA = "6bf63668e89186c9c9647aeb254cf0cbf0adf69aa934b6d3173de3ed2aeb1a97"
_BACKGROUND_MANAGERS = weakref.WeakKeyDictionary()
_TRAFFIC_OBSERVER_ERRORS = weakref.WeakKeyDictionary()
# Successful official ChangeAutoPilot nodes also own ordinary background cars
# that were not spawned by BackgroundBehavior. Keep only source-observed IDs.
_AUTOPILOT_ACTORS: Dict[int, set] = {}


@dataclass
class _ManagedTraffic:
    world_id: int
    actor_ids: set
    excluded_ids: set


def _observe_background(manager: Any, actor: Any) -> None:
    record = _BACKGROUND_MANAGERS.get(manager)
    if record is None or record.world_id != int(manager._world.id):
        record = _ManagedTraffic(int(manager._world.id), set(), set())
        _BACKGROUND_MANAGERS[manager] = record
    record.actor_ids.add(int(actor.id))


def _exclude_managed_actor(actor: Any) -> None:
    for manager, record in list(_BACKGROUND_MANAGERS.items()):
        if (actor.id in record.actor_ids
                and int(actor.get_world().id) == record.world_id):
            record.excluded_ids.add(int(actor.id))


def _observe_autopilot(node: Any) -> None:
    actor = node._actor
    world_id = int(actor.get_world().id)
    # A BackgroundBehavior actor that was explicitly handed to scenario code
    # remains excluded even if a later node re-enables autopilot.
    for record in list(_BACKGROUND_MANAGERS.values()):
        if (record.world_id == world_id and actor.id in record.actor_ids
                and actor.id in record.excluded_ids):
            return
    _AUTOPILOT_ACTORS.setdefault(world_id, set()).add(int(actor.id))


def _exclude_autopilot_actor(actor: Any) -> None:
    world_id = int(actor.get_world().id)
    _AUTOPILOT_ACTORS.get(world_id, set()).discard(int(actor.id))


def _traffic_observer_failed(observer: Any, error: Exception) -> None:
    # Preserve the official outcome and surface our failure before Teacher can
    # use the affected world's actor forecast. No silent provenance fallback.
    world = getattr(observer, "_world", None)
    actor = getattr(observer, "_actor", None)
    try:
        world_id = int(world.id if world is not None else actor.get_world().id)
    except Exception:
        world_id = None
    _TRAFFIC_OBSERVER_ERRORS[observer] = (world_id, error)


def _wrap_background(cls: Any) -> None:
    original = cls._initialise_actor
    if getattr(original, "_onsite_read_only_traffic_observer", False):
        return

    @functools.wraps(original)
    def initialise(manager, actor, *args, **kwargs):
        result = original(manager, actor, *args, **kwargs)
        try:
            _observe_background(manager, actor)
        except Exception as exc:
            _traffic_observer_failed(manager, exc)
        return result

    initialise._onsite_read_only_traffic_observer = True
    cls._initialise_actor = initialise


def _wrap_autopilot(cls: Any) -> None:
    original = cls.update
    if getattr(original, "_onsite_read_only_traffic_observer", False):
        return

    @functools.wraps(original)
    def update(node, *args, **kwargs):
        result = original(node, *args, **kwargs)
        status = str(getattr(result, "name", result)).upper().split(".")[-1]
        if status == "SUCCESS":
            try:
                parameters = node._parameters or {}
                ignore = float(parameters.get("ignore_vehicles_percentage", 0.))
                if (node._activate and math.isfinite(ignore)
                        and ignore <= 0.):
                    _observe_autopilot(node)
                else:
                    _exclude_managed_actor(node._actor)
                    _exclude_autopilot_actor(node._actor)
            except Exception as exc:
                _traffic_observer_failed(node, exc)
        return result

    update._onsite_read_only_traffic_observer = True
    cls.update = update


def install_traffic_observer(root: Path) -> int:
    """Observe verified loaded official classes before their first spawn.

    Background spawn entry points enable normal TM collision avoidance. Role
    names alone cannot establish that contract for scenario/ActorFlow traffic.
    """
    verified = {}
    for relative, expected, name, wrap in (
            (_BACKGROUND_SOURCE, _BACKGROUND_SHA, "BackgroundBehavior", _wrap_background),
            (_AUTOPILOT_SOURCE, _AUTOPILOT_SHA, "ChangeAutoPilot", _wrap_autopilot)):
        source = (root / relative).resolve()
        classes = set()
        for module in tuple(sys.modules.values()):
            if module is None or not getattr(module, "__file__", None):
                continue
            if Path(module.__file__).resolve() == source:
                cls = getattr(module, name, None)
                if inspect.isclass(cls):
                    classes.add(cls)
        if classes and hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Teacher traffic observer source SHA mismatch: " + relative)
        verified[name] = (classes, wrap)
    # RouteScenario imports both official source modules before agent.setup.
    # A live canonical runtime cannot silently lose this behavior contract;
    # isolated offline adapters without that runtime remain usable. Validate
    # the complete install before mutating either class, including SHA checks.
    if sys.modules.get("srunner.scenarios.background_activity") is not None:
        missing = [name for name, (classes, _wrap) in verified.items() if not classes]
        if missing:
            raise ValueError("Teacher traffic observer missing verified runtime classes: "
                             + ", ".join(missing))
    installed = {name: len(classes) for name, (classes, _wrap) in verified.items()}
    for classes, wrap in verified.values():
        for cls in classes:
            wrap(cls)
    count = sum(installed.values())
    print("[Teacher v4] traffic observers={} background_source_sha={} autopilot_source_sha={}".format(
        installed, _BACKGROUND_SHA, _AUTOPILOT_SHA), flush=True)
    return count


def _is_non_yielding_bicycle(actor: Any) -> bool:
    """Identify the competition's non-yielding two-wheel traffic."""
    type_id = str(getattr(actor, "type_id", "")).lower()
    attributes = getattr(actor, "attributes", {})
    wheels = str(attributes.get("number_of_wheels", "")).strip()
    if wheels:
        try:
            return int(wheels) <= 3
        except ValueError:
            pass
    return any(token in type_id for token in (
        "bicycle", "bike", "scooter", "motorcycle", "harley",
        "vespa", "kawasaki", "yamaha", "diamondback", "century",
    ))


def _is_competition_yielding_vehicle(actor: Any) -> bool:
    """Use the B卷 traffic rule: four-wheel vehicles yield; bicycles do not.

    This intentionally does not require ``role_name=background`` or a
    successful source-manager callback. The official scenarios include
    four-wheel actors created by scenario logic, and they have the same
    yielding behavior. Hero/player actors remain excluded by role.
    """
    type_id = str(getattr(actor, "type_id", ""))
    if not type_id.startswith("vehicle.") or _is_non_yielding_bicycle(actor):
        return False
    role = str(getattr(actor, "attributes", {}).get("role_name", "")).lower()
    if role in {"hero", "ego", "player", "agent"}:
        return False
    control_getter = getattr(actor, "get_control", None)
    control = control_getter() if callable(control_getter) else None
    return not bool(getattr(control, "hand_brake", False))


def _is_ordinary_background_vehicle(actor: Any) -> bool:
    """Backward-compatible name for the competition yielding-vehicle rule."""
    return _is_competition_yielding_vehicle(actor)


def _managed_vehicle_ids(world: Any) -> FrozenSet[int]:
    result = set()
    world_id = getattr(world, "id", None)
    for observer, (error_world_id, error) in list(_TRAFFIC_OBSERVER_ERRORS.items()):
        if error_world_id is None or error_world_id == world_id:
            raise RuntimeError("Teacher traffic source observation failed") from error
    excluded = set()
    source_owned = set()
    for manager, record in list(_BACKGROUND_MANAGERS.items()):
        if (record.world_id != world_id
                or int(manager._world.id) != record.world_id):
            continue
        # Ending-lane actors remain members after autopilot=False, but the
        # original manager records their zero-speed ownership transition.
        live_ids = set()
        for actor in manager._all_actors:
            if not actor.is_alive or int(actor.get_world().id) != int(world_id):
                continue
            live_ids.add(int(actor.id))
            source_owned.add(int(actor.id))
            excluded.update(record.excluded_ids)
            if (actor.id not in record.actor_ids or actor.id in record.excluded_ids
                    or manager._actors_speed_perc.get(actor) == 0):
                continue
            if _is_ordinary_background_vehicle(actor):
                result.add(int(actor.id))
        record.actor_ids.intersection_update(live_ids)
        record.excluded_ids.intersection_update(live_ids)

    # Some official scenarios use ChangeAutoPilot directly rather than the
    # BackgroundBehavior spawn helper. Keep the source records for diagnostics,
    # but eligibility follows the competition rule below so scenario-created
    # four-wheel traffic is handled exactly like ordinary traffic.
    observed = set(_AUTOPILOT_ACTORS.get(world_id, ()))
    live_observed = set()
    for actor in world.get_actors():
        if actor.id not in observed:
            continue
        if not getattr(actor, "is_alive", True):
            continue
        if int(actor.get_world().id) != int(world_id):
            continue
        live_observed.add(int(actor.id))
        source_owned.add(int(actor.id))
        if actor.id not in excluded and _is_ordinary_background_vehicle(actor):
            result.add(int(actor.id))
    if world_id in _AUTOPILOT_ACTORS:
        _AUTOPILOT_ACTORS[world_id].intersection_update(live_observed)
    # The B卷 contract is semantic, not an implementation-detail ownership
    # contract: all live four-wheel vehicles may yield, while bicycles and
    # other two-wheel actors keep their observed continuous motion.
    for actor in world.get_actors():
        actor_world = getattr(actor, "get_world", None)
        actor_world_id = getattr(actor_world(), "id", world_id) if callable(actor_world) else world_id
        if (getattr(actor, "is_alive", True)
                and actor.id not in source_owned
                and actor.id not in excluded
                and actor_world_id == world_id
                and _is_competition_yielding_vehicle(actor)):
            result.add(int(actor.id))
    return frozenset(result)


@dataclass(frozen=True)
class _Velocity:
    x: float
    y: float
    z: float

    def length(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)


@dataclass(frozen=True)
class _StationaryHistory:
    since: float
    position: Tuple[float, float, float]
    has_moved: bool


class _ActorView:
    def __init__(self, actor: Any, velocity: _Velocity) -> None:
        self._actor = actor
        self._velocity = velocity

    def get_velocity(self) -> _Velocity:
        return self._velocity

    def __getattr__(self, name: str) -> Any:
        return getattr(self._actor, name)


class _ActorListView:
    def __init__(self, actors: Any, velocities: Dict[int, _Velocity]) -> None:
        self._actors = actors
        self._velocities = velocities

    def _wrap(self, actor: Any) -> Any:
        if actor is None:
            return None
        velocity = self._velocities.get(actor.id)
        return actor if velocity is None else _ActorView(actor, velocity)

    def filter(self, pattern: str) -> "_ActorListView":
        return _ActorListView(self._actors.filter(pattern), self._velocities)

    def find(self, actor_id: int) -> Any:
        return self._wrap(self._actors.find(actor_id))

    def __iter__(self) -> Iterator[Any]:
        return (self._wrap(actor) for actor in self._actors)

    def __len__(self) -> int:
        return len(self._actors)

    def __getitem__(self, index: int) -> Any:
        return self._wrap(self._actors[index])


class _WorldView:
    def __init__(self, world: Any, velocities: Dict[int, _Velocity],
                 cooperative_vehicle_ids: FrozenSet[int]) -> None:
        self.cooperative_vehicle_ids = cooperative_vehicle_ids
        self._world = world
        self._velocities = velocities

    def get_actors(self) -> _ActorListView:
        return _ActorListView(self._world.get_actors(), self._velocities)

    def get_actor(self, actor_id: int) -> Any:
        actor = self._world.get_actor(actor_id)
        if actor is None:
            return None
        velocity = self._velocities.get(actor.id)
        return actor if velocity is None else _ActorView(actor, velocity)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._world, name)


class ActorMotionView:
    """Use bounded position differences only when native velocity is stale."""

    def __init__(self) -> None:
        self._world_id = None
        self._scripted_actor_ids = set()
        self._cooperative_vehicle_ids: FrozenSet[int] = frozenset()
        self._previous: Dict[int, Tuple[float, Tuple[float, float, float]]] = {}
        self._velocities: Dict[int, _Velocity] = {}
        self._stationary: Dict[int, _StationaryHistory] = {}
        self._yield_stopped_since: Dict[int, float] = {}
        self._stationary_actor_ids: FrozenSet[int] = frozenset()

    @property
    def stationary_actor_ids(self) -> FrozenSet[int]:
        """Non-ego four-wheelers observed immobile for two continuous seconds."""
        return self._stationary_actor_ids

    def observe(self, world: Any, timestamp: float) -> None:
        if not math.isfinite(timestamp):
            raise ValueError("actor motion timestamp must be finite")
        world_id = getattr(world, "id", id(world))
        if self._world_id != world_id:
            self._previous.clear()
            self._stationary.clear()
            self._yield_stopped_since.clear()
            self._scripted_actor_ids.clear()
            self._world_id = world_id
        previous = self._previous
        old_stationary = self._stationary
        old_yield_stopped_since = self._yield_stopped_since
        current: Dict[int, Tuple[float, Tuple[float, float, float]]] = {}
        velocities: Dict[int, _Velocity] = {}
        stationary: Dict[int, _StationaryHistory] = {}
        yield_stopped_since: Dict[int, float] = {}
        stationary_ids = set()
        for actor in world.get_actors():
            if not actor.type_id.startswith(("vehicle.", "walker.")):
                continue
            location = actor.get_location()
            position = (float(location.x), float(location.y), float(location.z))
            if not all(map(math.isfinite, position)):
                raise ValueError("actor motion position must be finite")
            current[actor.id] = (timestamp, position)
            old = previous.get(actor.id)
            native = actor.get_velocity()
            native_speed = math.sqrt(sum(float(getattr(native, axis)) ** 2
                                         for axis in ("x", "y", "z")))
            if not math.isfinite(native_speed):
                raise ValueError("actor motion native velocity must be finite")
            history = old_stationary.get(actor.id)
            if history is None:
                history = _StationaryHistory(timestamp, position, False)
            scripted_position_update = False
            if old is not None:
                dt = timestamp - old[0]
                delta = tuple(position[i] - old[1][i] for i in range(3))
                distance = math.sqrt(sum(value * value for value in delta))
                if 0.02 <= dt <= 0.2:
                    speed = distance / dt
                    # Scripted movement is real motion; a scenario activation
                    # teleport starts a new dwell instead of implying speed.
                    if native_speed < 0.2 and 0.3 <= speed <= 15.0:
                        velocities[actor.id] = _Velocity(*(value / dt for value in delta))
                        self._scripted_actor_ids.add(actor.id)
                        scripted_position_update = True
                    if speed > 15.0:
                        self._scripted_actor_ids.add(actor.id)
                        scripted_position_update = True
                        history = _StationaryHistory(
                            timestamp, position, history.has_moved)
                    elif (native_speed >= 0.2 or speed >= 0.3 or
                          math.dist(position, history.position) > 0.1):
                        history = _StationaryHistory(
                            history.since, history.position, True)
                else:
                    history = _StationaryHistory(
                        timestamp, position, history.has_moved)
            if native_speed >= 0.2:
                history = _StationaryHistory(
                    history.since, history.position, True)
            if actor.type_id.startswith("vehicle."):
                stationary[actor.id] = history
                control = actor.get_control()
                hand_brake = bool(getattr(control, "hand_brake", False))
                # A four-wheel vehicle may first move through the junction and
                # then stop while yielding. Its native brake command is not a
                # reason to discard the observed stop: this is exactly how a
                # cooperative car exposes the gap that the ego can use. A
                # hand-braked vehicle remains a separate explicit static
                # obstacle. Two-wheel actors never enter this branch.
                cooperative = _is_competition_yielding_vehicle(actor)
                sample_is_contiguous = (
                    old is not None and 0.02 <= timestamp - old[0] <= 0.2
                )
                if cooperative and native_speed < 0.2 and not hand_brake:
                    if scripted_position_update or not sample_is_contiguous:
                        since = timestamp
                    else:
                        since = old_yield_stopped_since.get(actor.id, timestamp)
                    yield_stopped_since[actor.id] = since
                    if timestamp - since >= 2.0:
                        stationary_ids.add(actor.id)
        self._scripted_actor_ids.intersection_update(current)
        # Scripted position updates replace stale native velocity, but they do
        # not change the competition rule: a four-wheel vehicle may yield.
        # Only the semantic bicycle filter removes an actor from cooperation.
        self._cooperative_vehicle_ids = _managed_vehicle_ids(world)
        self._previous = current
        self._velocities = velocities
        self._stationary = stationary
        self._yield_stopped_since = yield_stopped_since
        self._stationary_actor_ids = frozenset(stationary_ids)

    @contextmanager
    def view(self, agent: Any) -> Iterator[None]:
        world = agent._world
        agent._world = _WorldView(world, self._velocities, self._cooperative_vehicle_ids)
        try:
            yield
        finally:
            agent._world = world
