"""Strict no-render CARLA backend for World-on-Rails.

The backend attaches to one already-running CARLA RPC endpoint. It does not
start or stop CARLA, schedule workers, run a model forward, or replace the
native controller. A worker owns one backend/world; map changes happen only
between resets and are validated against the pinned official OpenDRIVE.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from .map_startup import verify_loaded_map
from .world_model import BackendTick, EpisodeReset, MapAssetIdentity, WorldBackend
from ..collection.observations.world_observer import CarlaWorldObserver, WorldObservation
from ..data_contract.raw.map_assets import require_official_map_name

RoutePlanProvider = Callable[[str], Sequence[Any]]
EventProvider = Callable[[Any, Any, int], Sequence[Mapping[str, Any]]]
ProgressProvider = Callable[[WorldObservation], Optional[float]]
TrafficRestore = Callable[[Any, EpisodeReset], Mapping[str, Any]]
# Official replay owns RouteScenario/ScenarioManager lifecycle.  The callback
# must recreate the route from its start to the requested raw frame and return
# an auditable source-to-live actor mapping; raw-ID teleport remains only the
# explicit non-production legacy path.
RouteReplayReset = Callable[[Any, EpisodeReset], Mapping[str, Any]]
RouteReplayTick = Callable[[Any, Any, Any], Any]


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be finite".format(name)) from exc
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(name))
    return result


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError("{} must be an integer".format(name))
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be an integer".format(name)) from exc
    if result != value:
        raise ValueError("{} must be an integer".format(name))
    return result


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("{} must be a mapping".format(name))
    return value


def _actor_family(type_id: Any) -> str:
    value = str(type_id or "")
    if value.startswith("vehicle."):
        return "vehicle"
    if value.startswith("walker."):
        return "walker"
    return value.split(".", 1)[0]


def _component(value: Mapping[str, Any], axis: str, name: str) -> float:
    if axis not in value:
        raise ValueError("{} missing {}".format(name, axis))
    return _finite(value[axis], "{}.{}".format(name, axis))


def _make(api: Any, name: str, **values: Any) -> Any:
    cls = getattr(api, name, None)
    if cls is None:
        raise RuntimeError("CARLA API lacks {}".format(name))
    try:
        return cls(**values)
    except TypeError:
        try:
            result = cls()
        except TypeError as exc:
            raise RuntimeError("CARLA {} constructor is unavailable".format(name)) from exc
        for key, value in values.items():
            if not hasattr(result, key):
                raise RuntimeError("CARLA {} lacks {}".format(name, key))
            setattr(result, key, value)
        return result


def _location(api: Any, value: Any, name: str) -> Any:
    value = _mapping(value, name)
    return _make(api, "Location", x=_component(value, "x", name),
                 y=_component(value, "y", name), z=_component(value, "z", name))


def _rotation(api: Any, value: Any, name: str) -> Any:
    value = _mapping(value, name)
    return _make(api, "Rotation", roll=_component(value, "roll", name),
                 pitch=_component(value, "pitch", name), yaw=_component(value, "yaw", name))


def _vector(api: Any, value: Any, name: str) -> Any:
    value = _mapping(value, name)
    return _make(api, "Vector3D", x=_component(value, "x", name),
                 y=_component(value, "y", name), z=_component(value, "z", name))


def _snapshot(world: Any) -> Tuple[int, float]:
    getter = getattr(world, "get_snapshot", None)
    if not callable(getter):
        raise RuntimeError("CARLA world snapshot API unavailable")
    snapshot = getter()
    frame = _integer(getattr(snapshot, "frame", None), "CARLA snapshot frame")
    timestamp = getattr(snapshot, "timestamp", None)
    elapsed = _finite(getattr(timestamp, "elapsed_seconds", None),
                      "CARLA snapshot elapsed_seconds")
    return frame, elapsed


def _event_rows(value: Any) -> Tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise RuntimeError("CARLA event provider must return a sequence")
    rows = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise RuntimeError("CARLA event {} is not a mapping".format(index))
        rows.append(deepcopy(dict(item)))
    return tuple(rows)


@dataclass(frozen=True)
class CarlaWorldBackendConfig:
    """All backend dependencies are explicit; no path or route is guessed."""

    root: Path
    worker_id: str
    rpc_port: int
    host: str = "127.0.0.1"
    timeout_seconds: float = 30.0
    fixed_delta_seconds: float = 0.05
    traffic_manager_port: Optional[int] = None
    traffic_manager_seed: Optional[int] = None
    map_asset_root: Optional[Path] = None
    carla_version: Optional[str] = "0.9.15"
    # A World-on-Rails endpoint must prove that its CARLA process was started
    # with -no-rendering. The tuple is emitted by the shared lifecycle script;
    # the backend never guesses a run directory or trusts an environment flag.
    runtime_tuple_path: Optional[Path] = None
    require_no_rendering: bool = True
    route_plan_provider: Optional[RoutePlanProvider] = None
    event_provider: Optional[EventProvider] = None
    route_progress_provider: Optional[ProgressProvider] = None
    traffic_restore: Optional[TrafficRestore] = None
    route_replay_reset: Optional[RouteReplayReset] = None
    # Production World-on-Rails must use the official RouteScenario/
    # ScenarioManager lifecycle.  Unit tests and legacy diagnostic adapters
    # may explicitly opt out; they then cannot claim official replay parity.
    require_official_route_replay: bool = True
    route_replay_tick: Optional[RouteReplayTick] = None
    route_pin_by_map: Mapping[Tuple[str, str], str] = field(default_factory=dict)
    carla_api: Any = None
    # A production World-on-Rails endpoint must be replayable. Tests and
    # diagnostic adapters may explicitly opt out, but the default must not
    # silently run with an unseeded Traffic Manager.
    require_reproducible_traffic: bool = True
    # Closed-loop training needs both event and route-progress evidence. A
    # missing provider is an invalid production backend, not a zero reward.
    strict_observation_providers: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).resolve())
        if not isinstance(self.require_no_rendering, bool):
            raise ValueError("require_no_rendering must be a boolean")
        if not isinstance(self.require_official_route_replay, bool):
            raise ValueError("require_official_route_replay must be a boolean")
        if self.require_official_route_replay and (
                self.route_replay_reset is None or self.route_replay_tick is None):
            raise ValueError("official route replay callback reset/tick are required for production backend")
        if self.runtime_tuple_path is not None:
            tuple_path = Path(self.runtime_tuple_path).resolve()
            try:
                tuple_path.relative_to(self.root)
            except ValueError as exc:
                raise ValueError("no-rendering runtime tuple must be inside backend root") from exc
            object.__setattr__(self, "runtime_tuple_path", tuple_path)
        if self.require_no_rendering and self.runtime_tuple_path is None:
            raise ValueError("no-rendering runtime tuple is required for this backend")
        if self.traffic_restore is not None and self.traffic_manager_port is None:
            raise ValueError("traffic restore requires an explicit Traffic Manager endpoint")
        if not isinstance(self.worker_id, str) or not self.worker_id.strip():
            raise ValueError("worker_id must be nonempty")
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("CARLA host must be nonempty")
        if isinstance(self.rpc_port, bool) or not isinstance(self.rpc_port, int) or not 1 <= self.rpc_port <= 65535:
            raise ValueError("rpc_port must be a valid integer TCP port")
        if self.traffic_manager_port is not None and (
                isinstance(self.traffic_manager_port, bool)
                or not isinstance(self.traffic_manager_port, int)
                or not 1 <= self.traffic_manager_port <= 65535):
            raise ValueError("traffic_manager_port must be a valid integer TCP port")
        if self.traffic_manager_seed is not None and (
                isinstance(self.traffic_manager_seed, bool)
                or not isinstance(self.traffic_manager_seed, int)
                or self.traffic_manager_seed < 0):
            raise ValueError("traffic_manager_seed must be a non-negative integer")
        if self.timeout_seconds <= 0 or not math.isfinite(float(self.timeout_seconds)):
            raise ValueError("timeout_seconds must be finite and positive")
        if self.fixed_delta_seconds <= 0 or not math.isfinite(float(self.fixed_delta_seconds)):
            raise ValueError("fixed_delta_seconds must be finite and positive")
        if self.require_reproducible_traffic and (
                self.traffic_manager_port is None or self.traffic_manager_seed is None
                or (self.traffic_restore is None and self.route_replay_reset is None)):
            raise ValueError("reproducible traffic requires explicit TM port, seed and replay/restore callback")
        if self.strict_observation_providers and (
                self.event_provider is None or self.route_progress_provider is None):
            raise ValueError("strict CARLA backend requires event and route-progress providers")
        if self.traffic_manager_seed is not None:
            _integer(self.traffic_manager_seed, "traffic_manager_seed")
        if self.map_asset_root is not None:
            object.__setattr__(self, "map_asset_root", Path(self.map_asset_root).resolve())
        for key, route_id in self.route_pin_by_map.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("route_pin_by_map keys must be (asset, OpenDRIVE SHA-256)")
            MapAssetIdentity(str(key[0]), str(key[1]))
            if not isinstance(route_id, str) or not route_id.strip():
                raise ValueError("route_pin_by_map values must be route IDs")


class CarlaWorldBackend(WorldBackend):
    """One isolated, synchronous CARLA endpoint with strict reset semantics."""

    def __init__(self, config: CarlaWorldBackendConfig, *, client: Any = None) -> None:
        self.config = config
        self.worker_id = config.worker_id
        self._capabilities: Dict[str, Any] = {}
        self._validate_runtime_tuple()
        self._api = config.carla_api
        if self._api is None:
            try:
                self._api = importlib.import_module("carla")
            except ImportError as exc:
                raise RuntimeError("CARLA Python API is unavailable") from exc
        if client is None:
            client_class = getattr(self._api, "Client", None)
            if client_class is None:
                raise RuntimeError("CARLA Python API lacks Client")
            client = client_class(config.host, int(config.rpc_port))
        self._client = client
        setter = getattr(client, "set_timeout", None)
        getter = getattr(client, "get_world", None)
        if not callable(setter) or not callable(getter):
            raise RuntimeError("CARLA client set_timeout/get_world API unavailable")
        setter(float(config.timeout_seconds))
        self._world = getter()
        self._loaded_identity: Optional[MapAssetIdentity] = None
        self._reset: Optional[EpisodeReset] = None
        self._ego: Any = None
        self._observer: Optional[CarlaWorldObserver] = None
        self._last_frame: Optional[int] = None
        self._last_time: Optional[float] = None
        self._traffic_manager: Any = None
        self._closed = False

    def _validate_runtime_tuple(self) -> None:
        if not self.config.require_no_rendering:
            self._capabilities["no_rendering"] = {
                "required": False, "tuple_verified": False,
                "world_setting_verified": False,
            }
            return
        path = self.config.runtime_tuple_path
        if path is None or not path.is_file():
            raise RuntimeError("no-rendering runtime tuple is missing: {}".format(path))
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("cannot read no-rendering runtime tuple: {}".format(path)) from exc
        if not isinstance(payload, Mapping):
            raise RuntimeError("no-rendering runtime tuple is not a JSON object")
        if payload.get("schema_version") != "headless_runtime_tuple_v1":
            raise RuntimeError("runtime tuple schema is not headless_runtime_tuple_v1")
        if payload.get("root") != str(self.config.root):
            raise RuntimeError("runtime tuple root does not match backend root")
        if payload.get("rpc_port") != self.config.rpc_port:
            raise RuntimeError("runtime tuple RPC port does not match backend")
        flags = payload.get("headless_flags")
        if not isinstance(flags, Sequence) or isinstance(flags, (str, bytes)):
            raise RuntimeError("runtime tuple headless_flags are unavailable")
        if "-no-rendering" not in flags or payload.get("no_rendering_requested") is not True:
            raise RuntimeError("runtime tuple does not prove -no-rendering")
        self._capabilities["no_rendering"] = {
            "required": True, "tuple_verified": True,
            "flag": "-no-rendering",
            "runtime_tuple": str(path),
            "runtime_tuple_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "world_setting_verified": False,
        }

    @property
    def world(self) -> Any:
        if self._closed:
            raise RuntimeError("CARLA backend is closed")
        return self._world

    def _route_pin(self, identity: MapAssetIdentity) -> Optional[str]:
        route_id = self.config.route_pin_by_map.get(identity.key)
        if identity.asset.startswith("/Game/Carla/") and route_id is None:
            raise RuntimeError("native CARLA map requires an explicit route pin")
        return route_id

    def _configure_world(self) -> None:
        get_settings = getattr(self.world, "get_settings", None)
        apply_settings = getattr(self.world, "apply_settings", None)
        if not callable(get_settings) or not callable(apply_settings):
            raise RuntimeError("CARLA synchronous settings API unavailable")
        settings = get_settings()
        if not hasattr(settings, "synchronous_mode") or not hasattr(settings, "fixed_delta_seconds"):
            raise RuntimeError("CARLA world settings lack synchronous fields")
        if self.config.require_no_rendering:
            if not hasattr(settings, "no_rendering_mode"):
                raise RuntimeError("CARLA world settings lack no_rendering_mode")
            # CARLA 0.9.15 does not reliably apply the launch-time
            # -no-rendering token.  The client-side world setting is the
            # authoritative boundary, so set it before the first tick and
            # verify the value returned by CARLA after apply_settings().
            settings.no_rendering_mode = True
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = float(self.config.fixed_delta_seconds)
        apply_settings(settings)
        observed = get_settings()
        if self.config.require_no_rendering:
            if getattr(observed, "no_rendering_mode", None) is not True:
                raise RuntimeError("CARLA world rejected no_rendering_mode")
            self._capabilities["no_rendering"]["world_setting_verified"] = True
        if not bool(getattr(observed, "synchronous_mode", False)):
            raise RuntimeError("CARLA world rejected synchronous_mode")
        delta = getattr(observed, "fixed_delta_seconds", None)
        if delta is None or abs(float(delta) - self.config.fixed_delta_seconds) > 1e-8:
            raise RuntimeError("CARLA world rejected fixed_delta_seconds")
        self._capabilities["synchronous_tick"] = True
        if self.config.traffic_manager_port is None:
            self._capabilities["traffic_manager"] = {
                "available": False, "reason": "traffic manager endpoint was not configured"}
            if self.config.require_reproducible_traffic:
                raise RuntimeError("reproducible traffic requires a Traffic Manager endpoint")
            return
        tm_getter = getattr(self._client, "get_trafficmanager", None)
        if not callable(tm_getter):
            raise RuntimeError("CARLA Traffic Manager API unavailable")
        manager = tm_getter(int(self.config.traffic_manager_port))
        setter = getattr(manager, "set_synchronous_mode", None)
        if manager is None or not callable(setter):
            raise RuntimeError("CARLA Traffic Manager synchronous API unavailable")
        setter(True)
        if self.config.traffic_manager_seed is not None:
            seed_setter = getattr(manager, "set_random_device_seed", None)
            if not callable(seed_setter):
                raise RuntimeError("CARLA Traffic Manager seed API unavailable")
            seed_setter(int(self.config.traffic_manager_seed))
        self._traffic_manager = manager
        self._capabilities["traffic_manager"] = {
            "available": True, "synchronous": True,
            "seed_applied": self.config.traffic_manager_seed is not None,
            "state_restore": self.config.traffic_restore is not None,
            "reproducible": bool(self.config.require_reproducible_traffic),
        }

    def load_map(self, identity: MapAssetIdentity) -> None:
        if self._closed:
            raise RuntimeError("CARLA backend is closed")
        if not isinstance(identity, MapAssetIdentity):
            raise TypeError("load_map requires MapAssetIdentity")
        town = require_official_map_name(identity.asset)
        route_pin = self._route_pin(identity)
        current = self.world.get_map() if callable(getattr(self.world, "get_map", None)) else None
        current_name = getattr(current, "name", None)
        expected_name = identity.asset[len("/Game/"):]
        same_asset = current_name in (identity.asset, expected_name)
        if not same_asset:
            load_world = getattr(self._client, "load_world", None)
            if not callable(load_world):
                raise RuntimeError("CARLA client load_world API unavailable for map switch")
            self._world = load_world(identity.asset, reset_settings=False)
        report = verify_loaded_map(self.world, self.config.root, identity.asset, town,
                                   route_id=route_pin,
                                   expected_sha256=identity.opendrive_sha256)
        if report["opendrive_sha256"].lower() != identity.opendrive_sha256.lower():
            raise RuntimeError("CARLA map identity differs from requested OpenDRIVE SHA-256")
        self._loaded_identity = identity
        self._reset = None
        self._ego = None
        self._observer = None
        self._last_frame = None
        self._last_time = None
        self._configure_world()

    def _actors(self) -> Dict[int, Any]:
        getter = getattr(self.world, "get_actors", None)
        if not callable(getter):
            raise RuntimeError("CARLA world actor API unavailable")
        actors: Dict[int, Any] = {}
        for actor in list(getter()):
            identifier = _integer(getattr(actor, "id", None), "CARLA actor id")
            if identifier in actors:
                raise RuntimeError("duplicate CARLA actor ID {}".format(identifier))
            actors[identifier] = actor
        return actors

    @staticmethod
    def _dynamic_actors(actors: Mapping[int, Any]) -> Dict[int, Any]:
        """Return the vehicle/walker population captured by the observer."""
        return {identifier: actor for identifier, actor in actors.items()
                if str(getattr(actor, "type_id", "")).startswith(("vehicle.", "walker."))}

    def _restore_actor(
        self,
        actor: Any,
        record: Mapping[str, Any],
        *,
        allow_semantic_type: bool = False,
    ) -> None:
        identifier = _integer(record.get("actor_id"), "reset actor_id")
        expected_type = record.get("type_id")
        observed_type = getattr(actor, "type_id", None)
        if not isinstance(expected_type, str) or not expected_type:
            raise ValueError("reset actor {} lacks type_id".format(identifier))
        type_matches = observed_type == expected_type
        if not type_matches and allow_semantic_type:
            type_matches = _actor_family(observed_type) == _actor_family(expected_type)
        if not type_matches:
            raise RuntimeError("reset actor {} type mismatch: expected={} observed={}".format(
                identifier, expected_type, observed_type))
        set_transform = getattr(actor, "set_transform", None)
        velocity_name = "set_velocity" if callable(getattr(actor, "set_velocity", None)) else "set_target_velocity"
        angular_name = ("set_angular_velocity"
                        if callable(getattr(actor, "set_angular_velocity", None))
                        else "set_target_angular_velocity")
        set_velocity = getattr(actor, velocity_name, None)
        set_angular = getattr(actor, angular_name, None)
        if not callable(set_transform) or not callable(set_velocity) or not callable(set_angular):
            raise RuntimeError("reset actor {} lacks complete state API".format(identifier))
        transform = _make(
            self._api, "Transform",
            location=_location(self._api, record.get("location"), "actor {} location".format(identifier)),
            rotation=_rotation(self._api, record.get("rotation"), "actor {} rotation".format(identifier)),
        )
        velocity = _vector(self._api, record.get("velocity"), "actor {} velocity".format(identifier))
        angular = _vector(self._api, record.get("angular_velocity"),
                          "actor {} angular_velocity".format(identifier))
        physics = getattr(actor, "set_simulate_physics", None)
        if callable(physics):
            physics(False)
        set_transform(transform)
        set_velocity(velocity)
        set_angular(angular)
        self._capabilities.setdefault("actor_restore", {})[str(identifier)] = {
            "velocity_api": velocity_name, "angular_velocity_api": angular_name,
            "transform_restored": True,
        }
        if callable(physics):
            physics(True)

    def _restore_lights(self, world_state: Mapping[str, Any], actors: Mapping[int, Any]) -> None:
        traffic = world_state.get("traffic_control")
        if traffic is None:
            self._capabilities["traffic_lights"] = {
                "available": False, "reason": "reset has no traffic_control state"}
            if self.config.require_reproducible_traffic:
                raise RuntimeError("traffic-light state is unavailable in EpisodeReset")
            return
        lights = traffic.get("lights") if isinstance(traffic, Mapping) else None
        if not isinstance(lights, Sequence) or isinstance(lights, (str, bytes)):
            raise RuntimeError("reset traffic_control lights must be a sequence")
        enum = getattr(self._api, "TrafficLightState", None)
        if enum is None:
            raise RuntimeError("CARLA TrafficLightState API unavailable")
        seen = set()
        for row in lights:
            if not isinstance(row, Mapping):
                raise RuntimeError("reset traffic-light row is not a mapping")
            identifier = _integer(row.get("traffic_light_id"), "reset traffic-light ID")
            if identifier in seen:
                raise RuntimeError("duplicate reset traffic-light ID {}".format(identifier))
            seen.add(identifier)
            actor = actors.get(identifier)
            if actor is None or not str(getattr(actor, "type_id", "")).startswith("traffic.traffic_light"):
                raise RuntimeError("reset traffic light {} is missing or type-mismatched".format(identifier))
            state_name = row.get("state")
            if not isinstance(state_name, str):
                raise RuntimeError("CARLA traffic light {} state is not text".format(identifier))
            state = next((getattr(enum, candidate, None) for candidate in (
                state_name, state_name.capitalize(), state_name.upper()) if hasattr(enum, candidate)), None)
            setter = getattr(actor, "set_state", None)
            if state is None or not callable(setter):
                raise RuntimeError("CARLA traffic light {} cannot restore state".format(identifier))
            setter(state)
            getter = getattr(actor, "get_state", None)
            if callable(getter):
                observed_state = getattr(getter(), "name", None)
                if observed_state is not None and str(observed_state).lower() != state_name.lower():
                    raise RuntimeError("CARLA traffic light {} rejected restored state".format(identifier))
        current = {identifier for identifier, actor in actors.items()
                   if str(getattr(actor, "type_id", "")).startswith("traffic.traffic_light")}
        if self.config.require_reproducible_traffic and current != seen:
            raise RuntimeError("EpisodeReset traffic-light actor set differs from current world: missing={} extra={}".format(sorted(current-seen), sorted(seen-current)))
        self._capabilities["traffic_lights"] = {
            "available": True, "state_restored": True,
            "actor_ids_exact": current == seen, "phase_timer_restored": False,
        }

    @staticmethod
    def _replay_ids(value: Any, name: str) -> Dict[int, int]:
        if not isinstance(value, Mapping):
            raise RuntimeError("{} must be a source-to-live mapping".format(name))
        result: Dict[int, int] = {}
        live = set()
        for source, target in value.items():
            if isinstance(source, bool) or isinstance(target, bool):
                raise RuntimeError("{} actor IDs must be integers".format(name))
            try:
                source_id = int(source)
                target_id = int(target)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("{} actor IDs must be integers".format(name)) from exc
            if isinstance(source, str):
                if not source.strip() or str(source_id) != source.strip():
                    raise RuntimeError("{} source IDs must be canonical integers".format(name))
            elif source_id != source:
                raise RuntimeError("{} source IDs must be integers".format(name))
            if target_id <= 0 or source_id <= 0:
                raise RuntimeError("{} actor IDs must be positive".format(name))
            if source_id in result:
                raise RuntimeError("{} contains duplicate source ID {}".format(name, source_id))
            if target_id in live:
                raise RuntimeError("{} is not one-to-one".format(name))
            result[source_id] = target_id
            live.add(target_id)
        return result

    @staticmethod
    def _parity(evidence: Mapping[str, Any], key: str, source_count: int,
                live_count: int) -> None:
        value = evidence.get(key)
        if not isinstance(value, Mapping):
            raise RuntimeError("official replay evidence lacks {}".format(key))
        for field, expected in (("source_count", source_count), ("live_count", live_count)):
            actual = value.get(field)
            if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                raise RuntimeError("official replay {}.{} is not {}".format(key, field, expected))
        for field in ("all_source_ids_present", "one_to_one", "type_match"):
            if value.get(field) is not True:
                raise RuntimeError("official replay {}.{} is not proven".format(key, field))

    def _validate_route_replay(self, evidence: Any, reset: EpisodeReset,
                               actors: Mapping[int, Any], rows: Sequence[Mapping[str, Any]]) -> Tuple[Dict[int, int], Mapping[str, Any]]:
        if not isinstance(evidence, Mapping):
            raise RuntimeError("official route replay callback must return a mapping")
        if evidence.get("schema_version") != "official_route_replay_v1":
            raise RuntimeError("official route replay evidence schema is invalid")
        if evidence.get("route_id") != str(reset.route_id):
            raise RuntimeError("official route replay route_id differs from EpisodeReset")
        identity = MapAssetIdentity.from_mapping(evidence.get("map_identity", {}))
        if identity.key != reset.map_identity.key:
            raise RuntimeError("official route replay map identity differs from EpisodeReset")
        for key, expected in (("source_frame_id", reset.frame_id), ("target_frame_id", reset.frame_id)):
            actual = evidence.get(key)
            if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                raise RuntimeError("official route replay {} differs from EpisodeReset".format(key))
        for key in ("replayed_from_route_start", "timeline_controls_replayed", "official_lifecycle"):
            if evidence.get(key) is not True:
                raise RuntimeError("official route replay {} is not proven".format(key))
        if evidence.get("traffic_light_phase_timer_observed") is not True:
            if evidence.get("traffic_light_phase_timer_restored") is not True:
                raise RuntimeError("official replay traffic-light phase timer was not observed")
        source_ids = {_integer(row.get("actor_id"), "reset actor_id") for row in rows}
        mapping = self._replay_ids(evidence.get("source_to_live_actor_id"),
                                   "source_to_live_actor_id")
        traffic = reset.world_state.get("traffic_control")
        light_rows = traffic.get("lights", ()) if isinstance(traffic, Mapping) else ()
        if not isinstance(light_rows, Sequence) or isinstance(light_rows, (str, bytes)):
            raise RuntimeError("EpisodeReset traffic-control lights must be a sequence")
        light_ids = {_integer(row.get("traffic_light_id"), "reset traffic-light ID")
                     for row in light_rows}
        expected_ids = source_ids | light_ids
        if set(mapping) != expected_ids:
            raise RuntimeError("official route replay actor mapping does not cover reset IDs")
        dynamic_count = len(source_ids)
        light_count = len(light_ids)
        self._parity(evidence, "actor_parity", dynamic_count, dynamic_count)
        self._parity(evidence, "traffic_light_parity", light_count, light_count)
        dynamic_live = set()
        for row in rows:
            source_id = _integer(row.get("actor_id"), "reset actor_id")
            live_id = mapping[source_id]
            actor = actors.get(live_id)
            expected_type = row.get("type_id")
            if actor is None:
                raise RuntimeError("official replay live actor {} is missing".format(live_id))
            observed_type = getattr(actor, "type_id", None)
            if bool(row.get("is_ego", False)):
                type_matches = observed_type == expected_type
            else:
                type_matches = _actor_family(observed_type) == _actor_family(expected_type)
            if not type_matches:
                raise RuntimeError("official replay actor {} type mismatch".format(source_id))
            if not str(expected_type).startswith(("vehicle.", "walker.")):
                raise RuntimeError("official replay actor {} is not dynamic".format(source_id))
            dynamic_live.add(live_id)
        for row in light_rows:
            source_id = _integer(row.get("traffic_light_id"), "reset traffic-light ID")
            live_id = mapping[source_id]
            actor = actors.get(live_id)
            if actor is None or not str(getattr(actor, "type_id", "")).startswith("traffic.traffic_light"):
                raise RuntimeError("official replay traffic light {} is missing or type-mismatched".format(source_id))
        live_dynamic = self._dynamic_actors(actors)
        if set(live_dynamic) != dynamic_live:
            raise RuntimeError("official replay dynamic actor population differs from parity evidence")
        live_lights = {identifier for identifier, actor in actors.items()
                       if str(getattr(actor, "type_id", "")).startswith("traffic.traffic_light")}
        if live_lights != {mapping[item] for item in light_ids}:
            raise RuntimeError("official replay traffic-light population differs from parity evidence")
        return mapping, deepcopy(dict(evidence))

    def restore(self, reset: EpisodeReset) -> None:
        if self._closed:
            raise RuntimeError("CARLA backend is closed")
        if self._loaded_identity != reset.map_identity:
            raise RuntimeError("EpisodeReset map identity was not loaded before restore")
        if reset.route_id is None or self.config.route_plan_provider is None:
            raise RuntimeError("EpisodeReset lacks explicit route plan capability")
        route_plan = self.config.route_plan_provider(str(reset.route_id))
        if not isinstance(route_plan, Sequence) or isinstance(route_plan, (str, bytes)) or len(route_plan) < 2:
            raise RuntimeError("route plan provider returned no complete official route")
        rows = list(reset.actor_states)
        if not rows:
            raise RuntimeError("EpisodeReset actor_states are empty")
        if self.config.require_reproducible_traffic:
            if reset.seed is None or reset.seed != self.config.traffic_manager_seed:
                raise RuntimeError("EpisodeReset seed does not match configured Traffic Manager seed")
        # Stateful live evidence providers must be reset for every candidate.
        # Otherwise collision/blocked/red-light history from one CARLA replay
        # can leak into the next candidate.  The reset hook is optional for
        # stateless callables and is deliberately invoked before the official
        # RouteScenario callback destroys/recreates actors.
        for provider in (self.config.event_provider, self.config.route_progress_provider):
            reset_provider = getattr(provider, "reset", None)
            if callable(reset_provider):
                reset_provider(reset)
        replay_evidence = None
        actor_mapping = None
        if self.config.route_replay_reset is not None:
            # The callback owns the official RouteScenario/ScenarioManager
            # lifecycle.  Do not teleport raw rows after it returns: doing so
            # would make the rollout a synthetic actor-state replay.
            replay_evidence = self.config.route_replay_reset(self.world, reset)
            # The official callback may destroy and respawn RouteScenario
            # actors.  Its parity evidence must therefore be checked against
            # the post-replay population, never a stale pre-callback snapshot.
            if not isinstance(replay_evidence, Mapping):
                raise RuntimeError("official route replay callback must return a mapping")
            replay_evidence = dict(replay_evidence)
            private_actors = replay_evidence.pop("_live_actor_objects", {})
            if not isinstance(private_actors, Mapping):
                raise RuntimeError("official replay private actor handles are invalid")
            actors = self._actors()
            parity = replay_evidence.get("actor_parity")
            removed_extra_ids = ()
            if isinstance(parity, Mapping):
                raw_removed = parity.get("generated_extra_actor_ids", ())
                if not isinstance(raw_removed, Sequence) or isinstance(raw_removed, (str, bytes)):
                    raise RuntimeError("official replay removed actor IDs are invalid")
                removed_extra_ids = {
                    _integer(value, "removed generated actor ID") for value in raw_removed
                }
            for actor_id in removed_extra_ids:
                actors.pop(actor_id, None)
            for actor in private_actors.values():
                actor_id = _integer(getattr(actor, "id", None), "private live actor ID")
                actors[actor_id] = actor
            actor_mapping, replay_evidence = self._validate_route_replay(
                replay_evidence, reset, actors, rows)
            # RouteScenario/BackgroundActivity supplies the official live
            # actors, but its seeded background trajectory is not the captured
            # frame. Restore the recorded transform and velocity onto the
            # one-to-one live actors before the first observation/tick.
            for row in rows:
                source_id = _integer(row.get("actor_id"), "reset actor_id")
                self._restore_actor(
                    actors[actor_mapping[source_id]],
                    row,
                    allow_semantic_type=not bool(row.get("is_ego", False)),
                )
            replay_evidence = deepcopy(dict(replay_evidence))
            replay_evidence["recorded_actor_state_restored"] = True
            self._capabilities["official_route_replay"] = deepcopy(dict(replay_evidence))
            ego = [actors[actor_mapping[_integer(row.get("actor_id"), "reset actor_id")]]
                   for row in rows if bool(row.get("is_ego", False))]
        else:
            actors = self._actors()
            if self.config.require_official_route_replay:
                raise RuntimeError("production reset requires an official route replay callback")
            seen = set()
            ego = []
            for row in rows:
                if not isinstance(row, Mapping):
                    raise ValueError("EpisodeReset actor row is not a mapping")
                identifier = _integer(row.get("actor_id"), "reset actor_id")
                if identifier in seen:
                    raise RuntimeError("duplicate EpisodeReset actor ID {}".format(identifier))
                seen.add(identifier)
                actor = actors.get(identifier)
                if actor is None:
                    raise RuntimeError("EpisodeReset actor {} is missing from current world".format(identifier))
                expected_type = row.get("type_id")
                observed_type = getattr(actor, "type_id", None)
                if not isinstance(expected_type, str) or not expected_type:
                    raise ValueError("reset actor {} lacks type_id".format(identifier))
                if observed_type != expected_type:
                    raise RuntimeError("reset actor {} type mismatch: expected={} observed={}".format(identifier, expected_type, observed_type))
                if not expected_type.startswith(("vehicle.", "walker.")):
                    raise RuntimeError("reset actor {} is not a dynamic vehicle/walker".format(identifier))
                if bool(row.get("is_ego", False)):
                    ego.append(actor)
            dynamic = self._dynamic_actors(actors)
            if self.config.require_reproducible_traffic and set(dynamic) != seen:
                raise RuntimeError("EpisodeReset dynamic actor set differs from current world: missing={} extra={}".format(sorted(set(dynamic)-seen), sorted(seen-set(dynamic))))
            for row in rows:
                self._restore_actor(actors[_integer(row.get("actor_id"), "reset actor_id")], row)
            self._restore_lights(reset.world_state, actors)
        if len(ego) != 1:
            raise RuntimeError("EpisodeReset must identify exactly one ego actor")
        restore_evidence = None
        if self.config.traffic_restore is not None:
            restore_evidence = self.config.traffic_restore(self._traffic_manager, reset)
        elif replay_evidence is not None:
            restore_evidence = replay_evidence
        elif self.config.require_reproducible_traffic:
            raise RuntimeError("Traffic Manager state restore callback is unavailable")
        if self.config.require_reproducible_traffic:
            if not isinstance(restore_evidence, Mapping):
                raise RuntimeError("traffic restore callback must return explicit evidence")
            required = ("traffic_manager_state_restored", "actor_control_restored")
            missing = [key for key in required if restore_evidence.get(key) is not True]
            # A raw capture may contain the live traffic-light state without a
            # CARLA phase timer. In that case the official lifecycle still
            # validates the observed state at restore time, but it must report
            # the timer as unobservable instead of fabricating a restored one.
            timer_restored = restore_evidence.get("traffic_light_phase_timer_restored") is True
            timer_observed = restore_evidence.get("traffic_light_phase_timer_observed") is True
            timer_unobservable = restore_evidence.get("traffic_light_phase_unobservable_count")
            valid_unobservable_count = (
                isinstance(timer_unobservable, int)
                and not isinstance(timer_unobservable, bool)
                and timer_unobservable > 0
            )
            if not timer_observed:
                # Keep compatibility with older evidence that only proved an
                # exact restored timer. New evidence should always include
                # the observed/unobservable provenance fields.
                if not timer_restored:
                    missing.append("traffic_light_phase_timer_observed")
            elif not timer_restored and not valid_unobservable_count:
                missing.append("traffic_light_phase_timer_restored")
            if missing:
                raise RuntimeError("traffic restore evidence is incomplete: {}".format(missing))
        self._reset = reset
        self._ego = ego[0]
        self._observer = CarlaWorldObserver(
            self.world, self._ego, route_plan=route_plan,
            carla_version=self.config.carla_version,
            map_asset_root=self.config.map_asset_root,
            route_id=str(reset.route_id),
        )
        self._last_frame = None
        self._last_time = None

    def _observe_fresh(self, require_advance: bool) -> BackendTick:
        if self._reset is None or self._ego is None or self._observer is None:
            raise RuntimeError("CARLA backend must be restored before observe/tick")
        frame, elapsed = _snapshot(self.world)
        if self._last_frame is not None:
            if frame <= self._last_frame:
                raise RuntimeError("CARLA world frame did not increase")
            if elapsed <= self._last_time:
                raise RuntimeError("CARLA elapsed time did not increase")
        elif require_advance:
            raise RuntimeError("CARLA tick did not produce an initial observation")
        observed = self._observer.observe(world_frame=frame, carla_elapsed_seconds=elapsed)
        if observed.unavailable:
            self._capabilities["observation_unavailable"] = dict(observed.unavailable)
        if self.config.event_provider is None:
            if self.config.strict_observation_providers:
                raise RuntimeError("World-on-Rails requires an explicit event provider")
            events = ()
            self._capabilities["events"] = {"available": False, "reason": "event_provider was not configured"}
        else:
            events = _event_rows(self.config.event_provider(self.world, self._ego, frame))
            self._capabilities["events"] = {"available": True}
        if self.config.route_progress_provider is None:
            if self.config.strict_observation_providers:
                raise RuntimeError("World-on-Rails requires an explicit route-progress provider")
            progress = None
            self._capabilities["route_progress"] = {"available": False, "reason": "route_progress_provider was not configured"}
        else:
            progress = self.config.route_progress_provider(observed)
            if progress is not None:
                progress = _finite(progress, "route progress")
            if self.config.strict_observation_providers and progress is None:
                raise RuntimeError("route-progress provider returned no value")
            self._capabilities["route_progress"] = {"available": progress is not None}
        if self.config.strict_observation_providers and observed.unavailable:
            raise RuntimeError("World-on-Rails observation is incomplete: {}".format(dict(observed.unavailable)))
        observation = {
            "actor_state": deepcopy(observed.actor_state),
            "traffic_control": deepcopy(observed.traffic_control),
            "traffic_static": deepcopy(observed.traffic_static),
            "route_geometry": deepcopy(observed.route_geometry),
            "map_reference": deepcopy(observed.map_reference),
            "unavailable": dict(observed.unavailable),
        }
        terminal_types = {"collision", "vehicle_collision", "offroad", "route_departure", "route_complete", "finished", "low_speed_timeout"}
        terminal = any(str(row.get("type", "")) in terminal_types or bool(row.get("terminal", False)) for row in events)
        state = {
            "schema_version": "carla_backend_world_state_v1",
            "worker_id": self.worker_id,
            "episode_id": self._reset.episode_id,
            "map_identity": {"asset": self._loaded_identity.asset, "opendrive_sha256": self._loaded_identity.opendrive_sha256},
            "world_frame": frame,
            "sim_time_seconds": elapsed,
            "actor_state": deepcopy(observed.actor_state),
            "traffic_control": deepcopy(observed.traffic_control),
            "route_geometry": deepcopy(observed.route_geometry),
            "map_reference": deepcopy(observed.map_reference),
            "reset_provenance": {
                "source_frame_id": int(self._reset.frame_id),
                "source_seed": self._reset.seed,
                "rewound": bool(self._capabilities.get("official_route_replay", {}).get("replayed_from_route_start", False)),
                "reset_mode": ("official_route_replay" if "official_route_replay" in self._capabilities
                                else "actor_state_restore_on_live_world"),
                "official_route_replay": deepcopy(self._capabilities.get("official_route_replay")),
            },
            "capabilities": deepcopy(self._capabilities),
            "terminal": terminal,
        }
        self._last_frame, self._last_time = frame, elapsed
        return BackendTick(sim_time_seconds=elapsed, observation=observation,
                           world_state=state, events=events, route_progress=progress)

    def observe(self) -> BackendTick:
        return self._observe_fresh(require_advance=False)

    def _control(self, value: Mapping[str, Any]) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError("control must be a mapping")
        values = {key: _finite(value.get(key), "control.{}".format(key))
                  for key in ("steer", "throttle", "brake")}
        if not -1.0 <= values["steer"] <= 1.0:
            raise ValueError("control.steer must be in [-1, 1]")
        if any(not 0.0 <= values[key] <= 1.0 for key in ("throttle", "brake")):
            raise ValueError("control throttle/brake must be in [0, 1]")
        result = _make(self._api, "VehicleControl", **values)
        for key in ("hand_brake", "reverse", "manual_gear_shift"):
            if key in value:
                if not isinstance(value[key], bool) or not hasattr(result, key):
                    raise ValueError("control.{} must be boolean and supported".format(key))
                setattr(result, key, value[key])
        if "gear" in value:
            if not hasattr(result, "gear"):
                raise RuntimeError("CARLA VehicleControl lacks gear")
            result.gear = _integer(value["gear"], "control.gear")
        return result

    def tick(self, control: Mapping[str, Any]) -> BackendTick:
        if self._reset is None or self._ego is None:
            raise RuntimeError("CARLA backend must be restored before tick")
        before_frame, before_time = _snapshot(self.world)
        # Capture the pre-tick stamp so a caller may legally tick immediately
        # after restore; the first fresh post-tick observation is still checked
        # for strict frame/time monotonicity.
        self._last_frame, self._last_time = before_frame, before_time
        if self.config.route_replay_tick is not None:
            # The official RouteScenario/ScenarioManager lifecycle owns both
            # applying ego control and advancing CARLA. A production backend
            # must not bypass the scenario tree with a bare world.tick().
            returned = self.config.route_replay_tick(
                self.world, self._ego, self._control(control))
            if returned is not None and not isinstance(returned, Mapping):
                raise RuntimeError("official route replay tick must return a mapping or None")
            replay = self._capabilities.setdefault("official_route_replay", {})
            if not isinstance(replay, dict):
                replay = dict(replay)
                self._capabilities["official_route_replay"] = replay
            replay["tick_mode"] = "official_scenario_manager"
            if returned is not None:
                replay["last_tick"] = deepcopy(dict(returned))
        else:
            if self.config.require_official_route_replay:
                raise RuntimeError("production backend requires official route replay tick callback")
            apply = getattr(self._ego, "apply_control", None)
            world_tick = getattr(self.world, "tick", None)
            if not callable(apply) or not callable(world_tick):
                raise RuntimeError("CARLA ego apply_control/world.tick API unavailable")
            apply(self._control(control))
            returned = world_tick()
        if returned is not None and hasattr(returned, "frame"):
            returned_frame = _integer(getattr(returned, "frame"), "CARLA tick frame")
            observed_frame, _ = _snapshot(self.world)
            if observed_frame != returned_frame:
                raise RuntimeError("CARLA tick result differs from world snapshot")
        return self._observe_fresh(require_advance=True)

    def close(self) -> None:
        if self._closed:
            return
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
        self._closed = True
        self._world = None
        self._reset = None
        self._ego = None
        self._observer = None
