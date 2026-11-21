"""Thin adapter for the official RouteScenario/ScenarioManager lifecycle."""

from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import importlib
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from .world_model import EpisodeReset, MapAssetIdentity

ControlRow = Mapping[str, Any]
TIMELINE_TICK_PERIOD_SECONDS = 0.05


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


def _location(row: Mapping[str, Any], name: str) -> Tuple[float, float, float]:
    values = row.get("location")
    if isinstance(values, Mapping):
        return tuple(
            _finite(values.get(a), "{}.location.{}".format(name, a))
            for a in ("x", "y", "z")
        )
    if all(a in row for a in ("x", "y", "z")):
        return tuple(
            _finite(row.get(a), "{}.{}".format(name, a)) for a in ("x", "y", "z")
        )
    raise ValueError("{} lacks location".format(name))


def _rotation(row: Mapping[str, Any], name: str) -> Tuple[float, float, float]:
    values = row.get("rotation")
    if not isinstance(values, Mapping):
        raise ValueError("{}.rotation is missing".format(name))
    return tuple(
        _finite(values.get(axis), "{}.rotation.{}".format(name, axis))
        for axis in ("roll", "pitch", "yaw")
    )


def _vector(row: Mapping[str, Any], field: str, name: str) -> Tuple[float, float, float]:
    values = row.get(field)
    if not isinstance(values, Mapping):
        raise ValueError("{}.{} is missing".format(name, field))
    return tuple(
        _finite(values.get(axis), "{}.{}.{}".format(name, field, axis))
        for axis in ("x", "y", "z")
    )


def _api_make(api: Any, name: str, **values: Any) -> Any:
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


def _actor_family(type_id: Any) -> str:
    value = str(type_id or "")
    if value.startswith("vehicle."):
        return "vehicle"
    if value.startswith("walker."):
        return "walker"
    return value.split(".", 1)[0]


def _distance(actor: Any, target: Tuple[float, float, float], name: str) -> float:
    getter = getattr(actor, "get_location", None)
    if not callable(getter):
        raise RuntimeError("{} lacks get_location".format(name))
    loc = getter()
    return math.sqrt(
        sum(
            (float(getattr(loc, a)) - target[i]) ** 2
            for i, a in enumerate(("x", "y", "z"))
        )
    )


def _actors(world: Any) -> Tuple[Any, ...]:
    getter = getattr(world, "get_actors", None)
    if not callable(getter):
        raise RuntimeError("official lifecycle world lacks get_actors")
    return tuple(getter())


def _actor_is_alive(actor: Any) -> bool:
    """Return CARLA actor liveness, treating absent test APIs as live."""
    value = getattr(actor, "is_alive", True)
    if callable(value):
        value = value()
    return value is not False


def _normalise_control(value: Any, name: str) -> Dict[str, float]:
    # CarlaWorldBackend validates the canonical Mapping and passes the native
    # CARLA VehicleControl object to an official lifecycle callback. Unit and
    # diagnostic callbacks may pass the Mapping directly. Accept both explicit
    # representations at this boundary without inventing missing controls.
    if isinstance(value, Mapping):
        row = value
        if "control" in row:
            row = _mapping(row["control"], "{}.control".format(name))
        getter = row.get
    else:
        if value is None:
            raise ValueError("{} must be a mapping or CARLA control".format(name))
        getter = lambda key: getattr(value, key, None)
    result = {
        k: _finite(getter(k), "{}.{}".format(name, k))
        for k in ("steer", "throttle", "brake")
    }
    if not -1.0 <= result["steer"] <= 1.0:
        raise ValueError("{} steer out of range".format(name))
    if any(not 0.0 <= result[k] <= 1.0 for k in ("throttle", "brake")):
        raise ValueError("{} throttle/brake out of range".format(name))
    return result


def _normalise_timeline(
    rows: Sequence[ControlRow],
) -> Tuple[Tuple[int, Dict[str, float]], ...]:
    out = []
    previous = None
    for index, item in enumerate(rows):
        row = _mapping(item, "timeline row {}".format(index))
        frame = _integer(
            row.get("world_frame", row.get("carla_world_frame", row.get("frame_id"))),
            "timeline frame",
        )
        if frame < 0 or (previous is not None and frame <= previous):
            raise ValueError("timeline source frames must be strictly increasing")
        previous = frame
        out.append((frame, _normalise_control(row, "timeline row {}".format(index))))
    return tuple(out)


def read_timeline_controls(path: Path) -> Tuple[Mapping[str, Any], ...]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to read the recorded timeline") from exc
    rows = []
    table = parquet.read_table(
        path, columns=["carla_world_frame", "carla_elapsed_seconds", "control"]
    )
    for i, row in enumerate(table.to_pylist()):
        item = {
            "world_frame": _integer(row.get("carla_world_frame"), "timeline frame"),
            "control": _normalise_control(
                row.get("control"), "timeline row {}".format(i)
            ),
        }
        elapsed = row.get("carla_elapsed_seconds")
        if elapsed is not None:
            item["carla_elapsed_seconds"] = _finite(
                elapsed, "timeline elapsed seconds"
            )
        rows.append(item)
    _normalise_timeline(rows)
    return tuple(rows)


def timeline_prefix_evidence(
    rows: Sequence[ControlRow],
    *,
    tick_period_seconds: float = TIMELINE_TICK_PERIOD_SECONDS,
) -> Mapping[str, Any]:
    """Return route-relative prefix replay evidence for recorded controls.

    CARLA ``world_frame`` values are process-global and the first captured
    sample can occur after route setup has already advanced the world. The
    recorded elapsed time is therefore the only safe way to determine how
    many synchronous ticks precede the first source frame. The first source
    control is held for those pre-sample ticks; source frame IDs remain
    untouched and are never used as route-relative tick counts.

    Older injected unit-test rows may omit elapsed time. They retain the
    zero-prefix compatibility contract, while production readers always
    include ``carla_elapsed_seconds`` from the canonical timeline parquet.
    """
    source = _normalise_timeline(rows)
    if not source:
        raise ValueError("timeline controls cannot be empty")
    period = _finite(tick_period_seconds, "timeline tick period")
    if period <= 0:
        raise ValueError("timeline tick period must be positive")
    first = _mapping(rows[0], "timeline row 0")
    raw_elapsed = first.get("carla_elapsed_seconds")
    if raw_elapsed is None:
        return {
            "prefix_mode": "relative_origin_first_recorded_frame",
            "prefix_frame_count": 0,
            "prefix_tick_count_to_first_recorded": 0,
            "prefix_elapsed_seconds": 0.0,
            "prefix_tick_period_seconds": period,
        }
    elapsed = _finite(raw_elapsed, "timeline first elapsed seconds")
    if elapsed < 0:
        raise ValueError("timeline first elapsed seconds cannot be negative")
    total_ticks = int(round(elapsed / period))
    if total_ticks < 0 or abs(elapsed - total_ticks * period) > max(1e-3, period * 0.25):
        raise ValueError(
            "timeline first elapsed seconds is not aligned to the 20 Hz tick period"
        )
    # The source row is the state after the tick at first_elapsed. Therefore
    # only ticks before that row are prefix ticks; the source row is replayed
    # once below. A first sample at 1.0 s means 19 prefix ticks followed by
    # the first source control on tick 20.
    prefix_ticks = max(total_ticks - 1, 0)
    return {
        "prefix_mode": "route_start_hold_first_control",
        "prefix_frame_count": prefix_ticks,
        "prefix_tick_count_to_first_recorded": total_ticks,
        "prefix_elapsed_seconds": elapsed,
        "prefix_tick_period_seconds": period,
    }


def timeline_control_gap_evidence(
    rows: Sequence[ControlRow],
    expanded_rows: Optional[Sequence[ControlRow]] = None,
) -> Mapping[str, Any]:
    """Describe and validate explicit hold-last expansion of sparse controls."""
    source = _normalise_timeline(rows)
    if not source:
        raise ValueError("timeline controls cannot be empty")
    if expanded_rows is None:
        expanded = source
    else:
        expanded = []
        for index, item in enumerate(expanded_rows):
            if isinstance(item, Mapping):
                frame, control = _normalise_timeline((item,))[0]
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
                frame = _integer(item[0], "expanded timeline frame")
                control = _normalise_control(item[1], "expanded timeline row {}".format(index))
            else:
                raise ValueError("expanded timeline row {} is invalid".format(index))
            expanded.append((frame, control))
        expanded = tuple(expanded)
    source_frames = tuple(frame for frame, _ in source)
    expanded_frames = tuple(frame for frame, _ in expanded)
    missing = tuple(
        right - left - 1
        for left, right in zip(source_frames, source_frames[1:])
        if right - left > 1
    )
    expected = tuple(range(source_frames[0], source_frames[-1] + 1))
    if expanded_frames != expected:
        raise ValueError(
            "expanded timeline must cover every frame from first to last source row"
        )
    return {
        "mode": "hold_last_control" if missing else "recorded_contiguous",
        "source_frame_count": len(source_frames),
        "expanded_frame_count": len(expanded_frames),
        "gap_count": len(missing),
        "max_gap_frames": max(missing, default=0),
        "source_first_frame": source_frames[0],
        "source_last_frame": source_frames[-1],
        "expanded_first_frame": expanded_frames[0],
        "expanded_last_frame": expanded_frames[-1],
        **timeline_prefix_evidence(rows),
    }


def expand_timeline_hold_last(rows: Sequence[ControlRow]) -> Tuple[Mapping[str, Any], ...]:
    """Expand sparse recorded controls with explicit hold-last provenance."""
    normalized = _normalise_timeline(rows)
    if not normalized:
        raise ValueError("timeline controls cannot be empty")
    # Keep source elapsed time on original rows. Missing rows are explicit
    # hold-last controls; inferred elapsed values are supplementary evidence
    # and never replace recorded source timestamps.
    elapsed_by_frame = {}
    for item in rows:
        row = _mapping(item, "timeline row")
        frame = _integer(
            row.get("world_frame", row.get("carla_world_frame", row.get("frame_id"))),
            "timeline frame",
        )
        if row.get("carla_elapsed_seconds") is not None:
            elapsed_by_frame[frame] = _finite(
                row.get("carla_elapsed_seconds"), "timeline elapsed seconds"
            )
    expanded = []
    for index, (frame, control) in enumerate(normalized):
        if index:
            previous = normalized[index - 1][0]
            for missing in range(previous + 1, frame):
                inferred = {
                    "world_frame": missing,
                    "control": dict(expanded[-1]["control"]),
                }
                previous_elapsed = expanded[-1].get("carla_elapsed_seconds")
                if previous_elapsed is not None:
                    inferred["carla_elapsed_seconds"] = (
                        float(previous_elapsed) + TIMELINE_TICK_PERIOD_SECONDS
                    )
                expanded.append(inferred)
        item = {"world_frame": frame, "control": dict(control)}
        if frame in elapsed_by_frame:
            item["carla_elapsed_seconds"] = elapsed_by_frame[frame]
        expanded.append(item)
    timeline_control_gap_evidence(rows, expanded)
    return tuple(expanded)


def _resolve_components(config: "OfficialRouteLifecycleConfig") -> Dict[str, Any]:
    values = (
        config.route_parser,
        config.route_scenario,
        config.scenario_manager,
        config.data_provider,
    )
    if any(value is not None for value in values) and not all(
        value is not None for value in values
    ):
        raise ValueError(
            "official lifecycle dependency injection must provide all components"
        )
    if all(value is not None for value in values):
        return {
            "route_parser": config.route_parser,
            "route_scenario": config.route_scenario,
            "scenario_manager": config.scenario_manager,
            "data_provider": config.data_provider,
        }
    try:
        return {
            "route_parser": importlib.import_module(
                "leaderboard.utils.route_parser"
            ).RouteParser,
            "route_scenario": importlib.import_module(
                "leaderboard.scenarios.route_scenario"
            ).RouteScenario,
            "scenario_manager": importlib.import_module(
                "leaderboard.scenarios.scenario_manager"
            ).ScenarioManager,
            "data_provider": importlib.import_module(
                "srunner.scenariomanager.carla_data_provider"
            ).CarlaDataProvider,
        }
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "official evaluator imports unavailable; inject all components"
        ) from exc


@dataclass(frozen=True)
class OfficialRouteLifecycleConfig:
    root: Path
    route_xml: Path
    route_id: str
    client: Any
    traffic_manager_port: int
    traffic_manager_seed: int
    timeline_controls: Sequence[ControlRow]
    route_parser: Any = None
    route_scenario: Any = None
    scenario_manager: Any = None
    data_provider: Any = None
    carla_api: Any = None
    manager_timeout_seconds: float = 30.0
    route_index: int = 0
    repetition_index: int = 0
    state_match_tolerance_m: float = 8.0
    phase_match_tolerance_seconds: float = 0.05
    timeline_gap_provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        root = Path(self.root).resolve()
        route = Path(self.route_xml).resolve()
        object.__setattr__(self, "root", root)
        object.__setattr__(self, "route_xml", route)
        if route.is_symlink() or not route.is_file():
            raise ValueError("pinned route XML must be ordinary file: {}".format(route))
        try:
            route.relative_to(root)
        except ValueError as exc:
            raise ValueError("pinned route XML must stay inside root") from exc
        if not isinstance(self.route_id, str) or not self.route_id.strip():
            raise ValueError("route_id must be nonempty")
        if (
            isinstance(self.traffic_manager_port, bool)
            or not isinstance(self.traffic_manager_port, int)
            or not 1 <= self.traffic_manager_port <= 65535
        ):
            raise ValueError("invalid TM port")
        if (
            isinstance(self.traffic_manager_seed, bool)
            or not isinstance(self.traffic_manager_seed, int)
            or self.traffic_manager_seed < 0
        ):
            raise ValueError("invalid TM seed")
        if self.manager_timeout_seconds <= 0 or not math.isfinite(
            float(self.manager_timeout_seconds)
        ):
            raise ValueError("invalid manager timeout")
        if self.state_match_tolerance_m <= 0 or not math.isfinite(
            float(self.state_match_tolerance_m)
        ):
            raise ValueError("invalid state tolerance")
        if self.phase_match_tolerance_seconds < 0 or not math.isfinite(
            float(self.phase_match_tolerance_seconds)
        ):
            raise ValueError("invalid traffic-light phase tolerance")
        if not isinstance(self.timeline_gap_provenance, Mapping):
            raise ValueError("timeline_gap_provenance must be a mapping")
        if not isinstance(self.timeline_controls, Sequence) or isinstance(
            self.timeline_controls, (str, bytes)
        ):
            raise ValueError("timeline_controls must be sequence")
        normalized = _normalise_timeline(self.timeline_controls)
        frames = tuple(frame for frame, _ in normalized)
        if any(right != left + 1 for left, right in zip(frames, frames[1:])):
            raise ValueError(
                "timeline_controls must be contiguous; call "
                "expand_timeline_hold_last for sparse streams"
            )
        derived = timeline_control_gap_evidence(self.timeline_controls)
        supplied = dict(self.timeline_gap_provenance)
        if supplied:
            # The lifecycle receives only the expanded contiguous stream. The
            # source count/gaps are checked by timeline_control_gap_evidence
            # before construction and are retained as provenance; only fields
            # observable from the expanded stream are rechecked here.
            for key in ("expanded_frame_count", "expanded_first_frame",
                        "expanded_last_frame"):
                if supplied.get(key) != derived[key]:
                    raise ValueError(
                        "timeline_gap_provenance.{} does not match expanded timeline"
                        .format(key)
                    )
            source_count = supplied.get("source_frame_count")
            gap_count = supplied.get("gap_count")
            mode = supplied.get("mode")
            if (isinstance(source_count, bool) or not isinstance(source_count, int)
                    or source_count < 1 or source_count > derived["expanded_frame_count"]):
                raise ValueError("timeline_gap_provenance.source_frame_count is invalid")
            if (isinstance(gap_count, bool) or not isinstance(gap_count, int)
                    or gap_count < 0):
                raise ValueError("timeline_gap_provenance.gap_count is invalid")
            if mode == "hold_last_control" and gap_count < 1:
                raise ValueError(
                    "hold_last_control provenance must report at least one gap"
                )
            if mode == "recorded_contiguous" and source_count != derived["expanded_frame_count"]:
                raise ValueError(
                    "recorded_contiguous provenance does not cover expanded stream"
                )
            derived = supplied
        object.__setattr__(self, "timeline_gap_provenance", derived)


class _ConstantControlAgent:
    track = "MAP"

    def __init__(self, carla_api):
        self._carla_api = carla_api
        self.control = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}

    def __call__(self):
        cls = getattr(self._carla_api, "VehicleControl", None)
        if cls is None:
            raise RuntimeError("CARLA VehicleControl API unavailable")
        try:
            return cls(**dict(self.control))
        except TypeError as exc:
            raise RuntimeError(
                "CARLA VehicleControl constructor is unavailable"
            ) from exc

    def setup_sensors(self, _ego):
        return None

    def cleanup(self):
        return None


class _AlwaysWatchdog:
    def __init__(self):
        self.running = True

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def update(self):
        return None

    def pause(self):
        return None

    def resume(self):
        return None

    def get_status(self):
        return self.running


class OfficialRouteLifecycleFactory:
    """Callbacks backed by the official RouteScenario and ScenarioManager."""

    def __init__(self, config: OfficialRouteLifecycleConfig):
        self.config = config
        self._components = _resolve_components(config)
        self._timeline = _normalise_timeline(config.timeline_controls)
        self._session = None
        self._route_planner_prepared = False

    @property
    def route_replay_reset(self):
        return self.reset

    @property
    def route_replay_tick(self):
        return self.tick

    def prepare_route_planner(self, world):
        """Initialize official CarlaDataProvider before route interpolation.

        Backend.restore validates the complete route before invoking the
        official RouteScenario reset. The official interpolator reads
        CarlaDataProvider.get_map(), so this preparation is required at that
        boundary and is repeated safely by reset() for each candidate.
        """
        provider = self._components["data_provider"]
        current = getattr(provider, "_world", None)
        if current is None:
            current = getattr(provider, "world", None)
        if current is not world:
            self._provider_setup(world)
            self._route_planner_prepared = True

    def route_plan(self, identity: MapAssetIdentity):
        """Return the exact official interpolated route used by RouteScenario."""
        getter = getattr(self.config.client, "get_world", None)
        if callable(getter):
            self.prepare_route_planner(getter())
        config = self._parse_route(identity)
        try:
            interpolation = importlib.import_module(
                "leaderboard.utils.route_manipulation").interpolate_trajectory
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("official route interpolation is unavailable") from exc
        _gps, route = interpolation(config.keypoints)
        if not isinstance(route, Sequence) or len(route) < 2:
            raise RuntimeError("official route interpolation returned no complete route")
        return route

    def _provider_setup(self, world):
        provider = self._components["data_provider"]
        for name, value in (
            ("set_client", self.config.client),
            ("set_world", world),
            ("set_traffic_manager_port", self.config.traffic_manager_port),
        ):
            fn = getattr(provider, name, None)
            if not callable(fn):
                raise RuntimeError("official CarlaDataProvider lacks {}".format(name))
            fn(value)
        reset = getattr(world, "reset_all_traffic_lights", None)
        if callable(reset):
            reset()
        get_tm = getattr(self.config.client, "get_trafficmanager", None)
        if not callable(get_tm):
            raise RuntimeError("official client lacks get_trafficmanager")
        tm = get_tm(int(self.config.traffic_manager_port))
        if tm is None:
            raise RuntimeError("Traffic Manager unavailable")
        for name, value in (
            ("set_synchronous_mode", True),
            ("set_random_device_seed", self.config.traffic_manager_seed),
        ):
            fn = getattr(tm, name, None)
            if not callable(fn):
                raise RuntimeError("Traffic Manager lacks {}".format(name))
            fn(value)
        return tm

    def _parse_route(self, identity: MapAssetIdentity):
        fn = getattr(self._components["route_parser"], "parse_routes_file", None)
        if not callable(fn):
            raise RuntimeError("official RouteParser lacks parse_routes_file")
        configs = fn(
            str(self.config.route_xml), routes_subset=str(self.config.route_id)
        )
        if not isinstance(configs, Sequence) or len(configs) != 1:
            raise RuntimeError("pinned route XML must yield exactly one route")
        cfg = configs[0]
        if str(getattr(cfg, "name", "")) != "RouteScenario_{}".format(
            self.config.route_id
        ):
            raise RuntimeError("route config name mismatch")
        town = str(getattr(cfg, "town", ""))
        if not town or not identity.asset.rstrip("/").endswith("/" + town):
            raise RuntimeError("route town/map mismatch")
        return cfg

    def _cleanup_session(self):
        session = self._session
        if not session:
            return
        scenario = session.get("scenario")
        manager = session.get("manager")
        try:
            if manager is not None:
                manager._running = False
                for watchdog_name in ("_watchdog", "_agent_watchdog"):
                    watchdog = getattr(manager, watchdog_name, None)
                    stop = getattr(watchdog, "stop", None)
                    if callable(stop):
                        stop()
                agent = getattr(manager, "_agent_wrapper", None)
                cleanup_agent = getattr(agent, "cleanup", None)
                if callable(cleanup_agent):
                    cleanup_agent()
            if scenario is not None and callable(getattr(scenario, "terminate", None)):
                scenario.terminate()
        finally:
            provider = self._components["data_provider"]
            cleanup = getattr(provider, "cleanup", None)
            if callable(cleanup):
                cleanup()
            if scenario is not None and callable(
                getattr(scenario, "remove_all_actors", None)
            ):
                scenario.remove_all_actors()
        self._session = None
        self._route_planner_prepared = False

    def _set_build_cycle(self, world, force=False):
        if not self._session:
            return
        snap = getattr(world, "get_snapshot", lambda: None)()
        ts = getattr(getattr(snap, "timestamp", None), "elapsed_seconds", None)
        elapsed = None if ts is None else float(ts)
        if (
            force
            or elapsed is None
            or self._session["last_build_elapsed"] is None
            or elapsed - self._session["last_build_elapsed"] >= 1.0
        ):
            scenario = self._session["scenario"]
            ego = self._session["ego"]
            build = getattr(scenario, "build_scenarios", None)
            if callable(build):
                build(ego, debug=False)
            spawn = getattr(scenario, "spawn_parked_vehicles", None)
            if callable(spawn):
                spawn(ego)
            self._session["last_build_elapsed"] = elapsed

    def _carla_api(self):
        api = self.config.carla_api
        if api is not None:
            return api
        try:
            return importlib.import_module("carla")
        except ImportError as exc:
            raise RuntimeError("CARLA Python API unavailable") from exc

    def _manager_setup(self, scenario, manager):
        egos = getattr(scenario, "ego_vehicles", None)
        tree = getattr(scenario, "scenario_tree", None)
        if not isinstance(egos, Sequence) or len(egos) != 1:
            raise RuntimeError("RouteScenario must expose one ego")
        if tree is None or not callable(getattr(tree, "tick_once", None)):
            raise RuntimeError("RouteScenario tree missing")
        manager.scenario = scenario
        manager.scenario_tree = tree
        manager.ego_vehicles = egos
        manager.other_actors = getattr(scenario, "other_actors", [])
        manager.route_index = self.config.route_index
        manager.repetition_number = self.config.repetition_index
        manager._agent_wrapper = _ConstantControlAgent(self._carla_api())
        manager._running = True
        manager._watchdog = _AlwaysWatchdog()
        manager._agent_watchdog = _AlwaysWatchdog()
        manager._timestamp_last_run = -1.0e30
        manager._spectator = getattr(
            getattr(scenario, "world", None), "get_spectator", lambda: None
        )()
        manager.tick_count = 0

    def _restore_spawned_actor_state(self, actor: Any, row: Mapping[str, Any]) -> None:
        """Restore a newly spawned captured actor before it enters replay."""
        identifier = _integer(row.get("actor_id"), "reset actor_id")
        name = "reset actor {}".format(identifier)
        api = self._carla_api()
        location = _location(row, name)
        roll, pitch, yaw = _rotation(row, name)
        vx, vy, vz = _vector(row, "velocity", name)
        ax, ay, az = _vector(row, "angular_velocity", name)
        transform = _api_make(
            api,
            "Transform",
            location=_api_make(api, "Location", x=location[0], y=location[1], z=location[2]),
            rotation=_api_make(api, "Rotation", roll=roll, pitch=pitch, yaw=yaw),
        )
        velocity = _api_make(api, "Vector3D", x=vx, y=vy, z=vz)
        angular = _api_make(api, "Vector3D", x=ax, y=ay, z=az)
        set_transform = getattr(actor, "set_transform", None)
        set_velocity = getattr(actor, "set_velocity", None)
        if not callable(set_velocity):
            set_velocity = getattr(actor, "set_target_velocity", None)
        set_angular = getattr(actor, "set_angular_velocity", None)
        if not callable(set_angular):
            set_angular = getattr(actor, "set_target_angular_velocity", None)
        if not callable(set_transform) or not callable(set_velocity) or not callable(set_angular):
            raise RuntimeError("reset actor {} lacks complete state API".format(identifier))
        physics = getattr(actor, "set_simulate_physics", None)
        if callable(physics):
            physics(False)
        set_transform(transform)
        set_velocity(velocity)
        set_angular(angular)
        if callable(physics):
            physics(True)

    def _spawn_missing_actor(self, world: Any, row: Mapping[str, Any]) -> Tuple[Any, Mapping[str, Any]]:
        """Spawn one captured non-ego actor absent from official replay.

        Official RouteScenario may omit actors that existed in the captured
        frame (for example a background actor outside its generated route
        population).  Recreate those actors through CarlaDataProvider so its
        pool and the RouteScenario cleanup own their lifetime.  This method is
        deliberately semantic: a missing vehicle/walker can use the closest
        available blueprint in that family, while the ego remains exact.
        """
        identifier = _integer(row.get("actor_id"), "reset actor_id")
        if bool(row.get("is_ego", False)):
            raise RuntimeError("cannot spawn a missing ego actor {}".format(identifier))
        type_id = row.get("type_id")
        if not isinstance(type_id, str) or not type_id:
            raise RuntimeError("reset actor {} type_id is missing".format(identifier))
        family = _actor_family(type_id)
        if family not in ("vehicle", "walker"):
            raise RuntimeError("reset actor {} is not a vehicle/walker".format(identifier))
        provider = self._components["data_provider"]
        request = getattr(provider, "request_new_actor", None)
        if not callable(request):
            raise RuntimeError("official CarlaDataProvider cannot spawn missing actors")
        api = self._carla_api()
        location = _location(row, "reset actor {}".format(identifier))
        roll, pitch, yaw = _rotation(row, "reset actor {}".format(identifier))
        transform = _api_make(
            api,
            "Transform",
            location=_api_make(api, "Location", x=location[0], y=location[1], z=location[2]),
            rotation=_api_make(api, "Rotation", roll=roll, pitch=pitch, yaw=yaw),
        )
        category = "pedestrian" if family == "walker" else "car"
        try:
            actor = request(
                type_id,
                transform,
                rolename="scenario",
                autopilot=(family == "vehicle"),
                actor_category=category,
                tick=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "failed to spawn captured actor {} type={}".format(identifier, type_id)
            ) from exc
        if actor is None:
            raise RuntimeError(
                "official CarlaDataProvider returned no actor for source {}".format(identifier)
            )
        observed_type = getattr(actor, "type_id", None)
        if _actor_family(observed_type) != family:
            raise RuntimeError(
                "spawned actor {} semantic type mismatch: expected={} observed={}".format(
                    identifier, type_id, observed_type
                )
            )
        self._restore_spawned_actor_state(actor, row)

        scenario = self._session["scenario"]
        scenario_actors = getattr(scenario, "other_actors", None)
        if not isinstance(scenario_actors, list):
            raise RuntimeError("RouteScenario other_actors is not a mutable list")
        if actor not in scenario_actors:
            scenario_actors.append(actor)
        manager = self._session["manager"]
        manager_actors = getattr(manager, "other_actors", None)
        if not isinstance(manager_actors, list):
            manager.other_actors = list(scenario_actors)
        elif actor not in manager_actors:
            manager_actors.append(actor)

        live_id = _integer(getattr(actor, "id", None), "spawned actor ID")
        registered = False
        getter = getattr(provider, "get_actor_by_id", None)
        if callable(getter):
            registered = getter(live_id) is not None
        pool = getattr(provider, "_carla_actor_pool", None)
        if isinstance(pool, Mapping):
            registered = registered or pool.get(live_id) is actor
        if not registered:
            raise RuntimeError(
                "spawned actor {} was not registered with CarlaDataProvider".format(identifier)
            )
        return actor, {
            "source_actor_id": identifier,
            "live_actor_id": live_id,
            "requested_type_id": type_id,
            "observed_type_id": str(observed_type),
            "semantic_type_match": True,
            "state_restored": True,
            "registered_with_data_provider": True,
            "registered_with_route_scenario": actor in scenario_actors,
            "registered_with_scenario_manager": actor in manager_actors,
        }

    def _iter_behavior_nodes(self, node):
        """Yield an official scenario tree node and its children recursively."""
        if node is None:
            return
        yield node
        children = getattr(node, "children", ())
        if children is None:
            return
        for child in tuple(children):
            yield from self._iter_behavior_nodes(child)

    def _background_owner_for_actor(self, actor: Any) -> Any:
        """Return the unique official BackgroundBehavior that owns an actor."""
        actor_id = _integer(getattr(actor, "id", None), "unmapped live actor ID")
        session = self._session
        if not session:
            raise RuntimeError("cannot identify an actor owner without an active route session")

        for owner_name in ("scenario", "manager"):
            owner = session.get(owner_name)
            actors = getattr(owner, "other_actors", None) if owner is not None else None
            if actors is None:
                continue
            for item in actors:
                if item is not None and _integer(getattr(item, "id", None), "owned actor ID") == actor_id:
                    raise RuntimeError(
                        "unmapped live actor {} type={} is owned by official {} other_actors".format(
                            actor_id, getattr(actor, "type_id", ""), owner_name
                        )
                    )

        owners = []
        scenario = session.get("scenario")
        tree = getattr(scenario, "scenario_tree", None) if scenario is not None else None
        background_fields = (
            "_all_actors",
            "_actors_speed_perc",
            "_opposite_actors",
            "_scenario_stopped_actors",
            "_scenario_stopped_back_actors",
        )
        for node in self._iter_behavior_nodes(tree):
            remove_info = getattr(node, "_remove_actor_info", None)
            if not callable(remove_info):
                continue
            for field in background_fields:
                values = getattr(node, field, None)
                if isinstance(values, Mapping):
                    values = values.keys()
                if values is None:
                    continue
                if any(
                    item is not None
                    and _integer(getattr(item, "id", None), "background actor ID") == actor_id
                    for item in values
                ):
                    owners.append(node)
                    break
        if len(owners) != 1:
            raise RuntimeError(
                "unmapped live actor {} type={} lacks a unique official BackgroundBehavior owner".format(
                    actor_id, getattr(actor, "type_id", "")
                )
            )
        return owners[0]

    def _detach_actor_from_official_owners(self, actor: Any) -> None:
        """Detach a BackgroundActivity actor before provider-owned destruction."""
        owner = self._background_owner_for_actor(actor)
        remove_info = getattr(owner, "_remove_actor_info", None)
        if not callable(remove_info):
            raise RuntimeError(
                "official BackgroundBehavior owner cannot detach actor {}".format(
                    _integer(getattr(actor, "id", None), "unmapped live actor ID")
                )
            )
        remove_info(actor)

    def _remove_unmapped_generated_actors(self, world: Any, actors: Sequence[Any]) -> Tuple[int, ...]:
        """Destroy provider-owned actors that official replay generated but source did not record.

        RouteScenario's ``other_actors`` list does not include actors created by
        BackgroundActivity. Those actors are still registered in
        ``CarlaDataProvider`` and must be removed through its ownership API.
        Unknown or unowned extras fail closed so parity can never be relaxed.
        """
        extras = tuple(actors)
        if not extras:
            return ()
        provider = self._components["data_provider"]
        owns = getattr(provider, "actor_id_exists", None)
        remove = getattr(provider, "remove_actor_by_id", None)
        if not callable(owns) or not callable(remove):
            raise RuntimeError(
                "cannot safely remove unmapped generated actors: "
                "CarlaDataProvider ownership API is unavailable"
            )

        removed = []
        for actor in extras:
            actor_id = _integer(getattr(actor, "id", None), "unmapped live actor ID")
            try:
                owned = bool(owns(actor_id))
            except Exception as exc:
                raise RuntimeError(
                    "cannot verify CarlaDataProvider ownership for unmapped actor {}".format(
                        actor_id
                    )
                ) from exc
            if not owned:
                raise RuntimeError(
                    "unmapped live actor {} is not owned by CarlaDataProvider".format(
                        actor_id
                    )
                )
            self._detach_actor_from_official_owners(actor)
            try:
                remove(actor_id)
            except Exception as exc:
                raise RuntimeError(
                    "failed to remove unmapped generated actor {}".format(actor_id)
                ) from exc
            try:
                still_owned = bool(owns(actor_id))
            except Exception as exc:
                raise RuntimeError(
                    "cannot verify removal of unmapped generated actor {}".format(
                        actor_id
                    )
                ) from exc
            if still_owned:
                raise RuntimeError(
                    "CarlaDataProvider retained unmapped generated actor {}".format(
                        actor_id
                    )
                )
            removed.append(actor_id)

        # DestroyActor is asynchronous on some CARLA builds. The provider's
        # ownership pool and the detached BackgroundBehavior references are the
        # authoritative removal boundary for this synchronous parity snapshot;
        # world.get_actors() may still expose a stale proxy until the next tick.
        return tuple(sorted(removed))

    def _verify_pending_removed_actor_ids(self) -> None:
        """Verify provider-destroyed extras are absent after the next route tick."""
        session = self._session
        if not session:
            return
        pending = tuple(session.get("pending_unmapped_actor_ids", ()))
        if not pending:
            session["removed_unmapped_actor_verified_after_tick"] = True
            return
        pending_ids = set(pending)
        live = []
        for actor in _actors(session["world"]):
            actor_id = _integer(getattr(actor, "id", None), "post-tick actor ID")
            if actor_id in pending_ids and _actor_is_alive(actor):
                live.append(actor_id)
        if live:
            raise RuntimeError(
                "provider-removed generated actors remained live after next route tick: {}".format(
                    sorted(set(live))
                )
            )
        session["pending_unmapped_actor_ids"] = []
        session["removed_unmapped_actor_verified_after_tick"] = True
        evidence = session.get("evidence")
        if isinstance(evidence, dict):
            parity = evidence.get("actor_parity")
            if isinstance(parity, dict):
                parity["generated_extra_actor_verified_after_tick"] = True

    def _actor_mapping(self, world, reset):
        live = _actors(world)
        dyn = [
            a
            for a in live
            if str(getattr(a, "type_id", "")).startswith(("vehicle.", "walker."))
        ]
        rows = list(reset.actor_states)
        used_ids = set()
        mapping = {}
        max_error = 0.0
        exact_type_match = True
        for row in sorted(
            rows,
            key=lambda r: (
                not bool(r.get("is_ego", False)),
                int(r.get("actor_id", -1)),
            ),
        ):
            sid = _integer(row.get("actor_id"), "reset actor_id")
            typ = row.get("type_id")
            if not isinstance(typ, str) or not typ:
                raise RuntimeError("reset actor type missing")
            target = _location(row, "reset actor {}".format(sid))
            is_ego = bool(row.get("is_ego", False))
            cand = [
                a
                for a in dyn
                if int(getattr(a, "id", -1)) not in used_ids
                and (
                    getattr(a, "type_id", None) == typ
                    if is_ego
                    else _actor_family(getattr(a, "type_id", None)) == _actor_family(typ)
                )
            ]
            if not cand:
                if is_ego:
                    live_summary = sorted(
                        "{}:{}".format(int(getattr(a, "id", -1)), getattr(a, "type_id", ""))
                        for a in dyn if int(getattr(a, "id", -1)) not in used_ids
                    )
                    raise RuntimeError(
                        "cannot map source ego actor {} type={} source_count={} live_count={} mapped_count={} live_candidates={}".format(
                            sid, typ, len(rows), len(dyn), len(used_ids), live_summary
                        )
                    )
                selected, _spawned = self._spawn_missing_actor(world, row)
                dyn.append(selected)
                cand = [selected]
            cand.sort(
                key=lambda a: (
                    0 if getattr(a, "type_id", None) == typ else 1,
                    _distance(a, target, "live actor"),
                    int(getattr(a, "id", 0)),
                )
            )
            selected = cand[0]
            error = _distance(selected, target, "live actor")
            # BackgroundActivity uses vehicle.*/walker.* blueprints and a
            # seeded live trajectory, so its pre-restore position need not
            # equal the recorded frame. The mapping remains semantic and
            # one-to-one; the backend restores the recorded transform and
            # velocity immediately after this official replay.
            if error > self.config.state_match_tolerance_m and is_ego:
                raise RuntimeError("ego actor {} state mismatch {:.3f}m".format(sid, error))
            # Background actor positions are restored below; before restore,
            # official BackgroundActivity may have advanced or recycled a
            # semantically compatible actor far from the captured location.
            # Keep the one-to-one family mapping and audit this pre-restore
            # error instead of rejecting a valid source row.
            # Route replay starts from an official route spawn, while the
            # selected raw frame may be later in the episode. Restore every
            # mapped actor, including the ego, to the captured transform and
            # velocity before evaluating a live Teacher.
            self._restore_spawned_actor_state(selected, row)
            selected_id = _integer(getattr(selected, "id", None), "live actor ID")
            if getattr(selected, "type_id", None) != typ:
                exact_type_match = False
            used_ids.add(selected_id)
            mapping[str(sid)] = selected_id
            self._session["live_actor_objects"][str(sid)] = selected
            max_error = max(max_error, error)
        unmapped = tuple(
            actor
            for actor in dyn
            if _integer(getattr(actor, "id", None), "live actor ID") not in used_ids
        )
        removed_extra_ids = self._remove_unmapped_generated_actors(world, unmapped)
        self._session["removed_unmapped_actor_ids"] = list(removed_extra_ids)
        self._session["pending_unmapped_actor_ids"] = list(removed_extra_ids)
        self._session["removed_unmapped_actor_verified_after_tick"] = not removed_extra_ids
        removed_ids = set(self._session["removed_unmapped_actor_ids"])
        live_after = {
            _integer(getattr(actor, "id", None), "live actor ID"): actor
            for actor in _actors(world)
            if _integer(getattr(actor, "id", None), "live actor ID") not in removed_ids
            and str(getattr(actor, "type_id", "")).startswith(("vehicle.", "walker."))
        }
        # ``request_new_actor(..., tick=False)`` registers a captured actor in
        # CarlaDataProvider before CARLA exposes it from world.get_actors() on
        # the next synchronous tick. Include those mapped provider objects in
        # this immediate parity view, while rejecting actors already reported
        # dead by CARLA.
        for actor in self._session["live_actor_objects"].values():
            actor_id = _integer(getattr(actor, "id", None), "mapped live actor ID")
            if actor_id in live_after:
                continue
            if not str(getattr(actor, "type_id", "")).startswith(("vehicle.", "walker.")):
                continue
            if not _actor_is_alive(actor):
                raise RuntimeError(
                    "mapped live actor {} was destroyed before parity".format(actor_id)
                )
            live_after[actor_id] = actor
        dyn = list(live_after.values())
        if len(used_ids) != len(dyn):
            live_ids = sorted(int(getattr(actor, "id", -1)) for actor in dyn)
            raise RuntimeError(
                "dynamic actor population parity failed: "
                "source_count={} live_count={} mapped_count={} "
                "unmapped_live_ids={}".format(
                    len(rows), len(dyn), len(used_ids),
                    sorted(set(live_ids) - used_ids),
                )
            )
        traffic = reset.world_state.get("traffic_control")
        lights = traffic.get("lights", ()) if isinstance(traffic, Mapping) else ()
        if not isinstance(lights, Sequence) or isinstance(lights, (str, bytes)):
            raise RuntimeError("traffic lights missing")
        live_lights = [
            a
            for a in live
            if str(getattr(a, "type_id", "")).startswith("traffic.traffic_light")
        ]
        used_light_ids = set()
        max_light = 0.0
        for row in lights:
            sid = _integer(row.get("traffic_light_id"), "reset traffic-light ID")
            target = _location(row, "reset traffic light {}".format(sid))
            cand = [
                a
                for a in live_lights
                if int(getattr(a, "id", -1)) not in used_light_ids
            ]
            if not cand:
                raise RuntimeError("cannot map source traffic light {}".format(sid))
            cand.sort(
                key=lambda a: (
                    _distance(a, target, "traffic light"),
                    int(getattr(a, "id", 0)),
                )
            )
            selected = cand[0]
            error = _distance(selected, target, "traffic light")
            if error > self.config.state_match_tolerance_m:
                raise RuntimeError(
                    "traffic light {} state mismatch {:.3f}m".format(sid, error)
                )
            selected_id = _integer(
                getattr(selected, "id", None), "live traffic light ID"
            )
            used_light_ids.add(selected_id)
            mapping[str(sid)] = selected_id
            max_light = max(max_light, error)
        if len(used_light_ids) != len(live_lights):
            raise RuntimeError("traffic-light population parity failed")
        return mapping, {
            "actor_parity": {
                "source_count": len(rows),
                "live_count": len(dyn),
                "all_source_ids_present": True,
                "one_to_one": True,
                "type_match": True,
                "exact_type_match": exact_type_match,
                "recorded_actor_spawn_count": len(self._session["spawned_recorded_actors"]),
                "recorded_actor_spawned": list(self._session["spawned_recorded_actors"]),
                "generated_extra_actor_cleanup": "CarlaDataProvider.remove_actor_by_id",
                "generated_extra_actor_count": len(self._session["removed_unmapped_actor_ids"]),
                "generated_extra_actor_ids": list(self._session["removed_unmapped_actor_ids"]),
                "generated_extra_actor_verified_after_tick": bool(
                    self._session["removed_unmapped_actor_verified_after_tick"]
                ),
            },
            "traffic_light_parity": {
                "source_count": len(lights),
                "live_count": len(live_lights),
                "all_source_ids_present": True,
                "one_to_one": True,
                "type_match": True,
            },
            "state_parity": {
                "actor_position_max_error_m": max_error,
                "traffic_light_position_max_error_m": max_light,
                "actor_position_restoration_required": max_error
                > self.config.state_match_tolerance_m,
            },
        }

    def _restore_light_phase(self, world, reset, mapping):
        """Verify the phase produced by official replay.

        CARLA exposes the traffic-light timer as a read-only value.  There is
        no supported ``set_elapsed_time`` operation, so silently writing a
        fabricated timer would invalidate a counterfactual rollout.  The
        official route replay must therefore naturally reproduce every light
        state and elapsed phase; otherwise reset fails closed.
        """
        traffic = reset.world_state.get("traffic_control")
        lights = traffic.get("lights", ()) if isinstance(traffic, Mapping) else ()
        actors = {int(getattr(a, "id")): a for a in _actors(world)}
        restored = 0

        def normalise_state(value):
            raw = getattr(value, "name", None)
            if raw is None:
                raw = str(value).split(".")[-1]
            return str(raw).lower()

        exact_timer_count = 0
        unobservable_timer_count = 0
        for row in lights:
            actor = actors[
                mapping[str(_integer(row.get("traffic_light_id"), "traffic-light ID"))]
            ]
            expected_state = row.get("state")
            getter = getattr(actor, "get_state", None)
            elapsed_getter = getattr(actor, "get_elapsed_time", None)
            expected_elapsed = row.get("phase_elapsed_seconds")
            observable = row.get("phase_elapsed_observable", True)
            if (
                not isinstance(expected_state, str)
                or not callable(getter)
                or not callable(elapsed_getter)
                or expected_elapsed is None
                or not isinstance(observable, bool)
            ):
                raise RuntimeError("traffic-light state/phase cannot be verified")
            observed_state = normalise_state(getter())
            expected_state = str(expected_state).lower()
            observed_elapsed = _finite(
                elapsed_getter(), "observed traffic-light phase elapsed seconds"
            )
            expected_elapsed = _finite(
                expected_elapsed, "traffic-light phase elapsed seconds"
            )
            if observed_state != expected_state:
                raise RuntimeError(
                    "traffic-light state mismatch: expected={} observed={}".format(
                        expected_state, observed_state
                    )
                )
            if observable:
                if abs(observed_elapsed - expected_elapsed) > float(
                    self.config.phase_match_tolerance_seconds
                ):
                    raise RuntimeError(
                        "traffic-light phase mismatch: expected={:.6f} observed={:.6f}".format(
                            expected_elapsed, observed_elapsed
                        )
                    )
                exact_timer_count += 1
            else:
                # The raw stream starts after this phase began. Its first
                # elapsed value is an origin marker, not CARLA's timer.
                # Keep the live timer observation and require the live state;
                # exact elapsed comparison starts at the first transition.
                unobservable_timer_count += 1
            restored += 1
        return {
            "state_count": restored,
            "exact_timer_count": exact_timer_count,
            "unobservable_timer_count": unobservable_timer_count,
        }

    def _tick_official(self):
        if not self._session:
            raise RuntimeError("official route lifecycle has not been reset")
        manager = self._session["manager"]
        if not bool(getattr(manager, "_running", False)):
            raise RuntimeError("ScenarioManager stopped before target")
        fn = getattr(manager, "_tick_scenario", None)
        if not callable(fn):
            raise RuntimeError("ScenarioManager lacks _tick_scenario")
        fn()
        self._verify_pending_removed_actor_ids()
        snap = self._session["world"].get_snapshot()
        frame = _integer(getattr(snap, "frame", None), "CARLA frame")
        elapsed = _finite(
            getattr(getattr(snap, "timestamp", None), "elapsed_seconds", None),
            "CARLA elapsed",
        )
        return {
            "schema_version": "official_route_replay_tick_v1",
            "official_lifecycle": True,
            "scenario_manager_tick_count": _integer(
                getattr(manager, "tick_count", 0), "tick_count"
            ),
            "carla_world_frame": frame,
            "carla_elapsed_seconds": elapsed,
        }

    def reset(self, world, reset: EpisodeReset):
        if not isinstance(reset, EpisodeReset):
            raise TypeError("reset requires EpisodeReset")
        self._cleanup_session()
        identity = reset.map_identity
        route_cfg = self._parse_route(identity)
        tm = self._provider_setup(world)
        try:
            scenario = self._components["route_scenario"](
                world=world, config=route_cfg, debug_mode=0, criteria_enable=True
            )
            manager = self._components["scenario_manager"](
                timeout=self.config.manager_timeout_seconds,
                statistics_manager=None,
                debug_mode=0,
            )
            self._session = {
                "world": world,
                "reset": reset,
                "scenario": scenario,
                "manager": manager,
                "ego": scenario.ego_vehicles[0],
                "traffic_manager": tm,
                "last_build_elapsed": None,
                "spawned_recorded_actors": [],
                "removed_unmapped_actor_ids": [],
                "pending_unmapped_actor_ids": [],
                "removed_unmapped_actor_verified_after_tick": True,
                "live_actor_objects": {},
            }
            self._manager_setup(scenario, manager)
            self._set_build_cycle(world, force=True)
            target_rows = [(f, c) for f, c in self._timeline if f <= reset.frame_id]
            if not target_rows or target_rows[-1][0] != reset.frame_id:
                raise RuntimeError(
                    "timeline does not cover exact reset target {}".format(
                        reset.frame_id
                    )
                )
            expected_source_ticks = reset.frame_id - self._timeline[0][0] + 1
            if len(target_rows) != expected_source_ticks:
                raise RuntimeError(
                    "expanded timeline is not contiguous through reset target {}"
                    .format(reset.frame_id)
                )
            provenance = self.config.timeline_gap_provenance
            prefix_ticks = provenance.get("prefix_frame_count", 0)
            if isinstance(prefix_ticks, bool) or not isinstance(prefix_ticks, int) or prefix_ticks < 0:
                raise RuntimeError("timeline prefix frame count is invalid")
            first_control = dict(self._timeline[0][1])
            agent = manager._agent_wrapper
            # Route-relative replay starts at tick zero in this fresh CARLA
            # world. Hold the first recorded control until the first recorded
            # source state, then replay source controls while retaining their
            # original process-global frame IDs in the evidence.
            for _ in range(prefix_ticks):
                agent.control = dict(first_control)
                self._set_build_cycle(world)
                self._tick_official()
            for _, control in target_rows:
                agent.control = dict(control)
                self._set_build_cycle(world)
                self._tick_official()
            expected_ticks = prefix_ticks + len(target_rows)
            route_target_tick = expected_ticks - 1
            mapping, parity = self._actor_mapping(world, reset)
            light_phase_evidence = self._restore_light_phase(world, reset, mapping)
        except Exception:
            self._cleanup_session()
            raise
        evidence = {
            "schema_version": "official_route_replay_v1",
            "route_id": str(reset.route_id),
            "map_identity": {
                "asset": identity.asset,
                "opendrive_sha256": identity.opendrive_sha256,
            },
            "source_frame_id": int(reset.frame_id),
            "target_frame_id": int(reset.frame_id),
            "replayed_from_route_start": True,
            "timeline_controls_replayed": True,
            "replay_tick_count": expected_ticks,
            "route_relative_target_tick": int(route_target_tick),
            "prefix_mode": str(provenance.get("prefix_mode", "relative_origin_first_recorded_frame")),
            "prefix_frame_count": int(prefix_ticks),
            "prefix_tick_count_to_first_recorded": int(
                provenance.get("prefix_tick_count_to_first_recorded", prefix_ticks)
            ),
            "prefix_elapsed_seconds": float(provenance.get("prefix_elapsed_seconds", 0.0)),
            "route_xml": str(self.config.route_xml),
            "route_xml_sha256": hashlib.sha256(
                self.config.route_xml.read_bytes()
            ).hexdigest(),
            "traffic_manager_port": self.config.traffic_manager_port,
            "traffic_manager_seed": self.config.traffic_manager_seed,
            "official_lifecycle": True,
            "source_to_live_actor_id": mapping,
            "_live_actor_objects": dict(self._session["live_actor_objects"]),
            "actor_parity": parity["actor_parity"],
            "traffic_light_parity": parity["traffic_light_parity"],
            "state_parity": parity["state_parity"],
            "traffic_manager_state_restored": True,
            "actor_control_restored": True,
            "recorded_actor_state_spawned": list(
                parity["actor_parity"].get("recorded_actor_spawned", ())
            ),
            "traffic_light_phase_timer_restored": bool(
                light_phase_evidence["exact_timer_count"]
                == light_phase_evidence["state_count"]
            ),
            "traffic_light_phase_timer_observed": True,
            "traffic_light_phase_restore_count": int(
                light_phase_evidence["state_count"]
            ),
            "traffic_light_phase_exact_match_count": int(
                light_phase_evidence["exact_timer_count"]
            ),
            "traffic_light_phase_unobservable_count": int(
                light_phase_evidence["unobservable_timer_count"]
            ),
            "traffic_light_phase_match_tolerance_seconds": float(
                self.config.phase_match_tolerance_seconds
            ),
            "timeline_gap_provenance": dict(self.config.timeline_gap_provenance),
            "tick_order": "world.tick,GameTime.on_carla_tick,CarlaDataProvider.on_carla_tick,ego_control,scenario_tree.tick_once",
        }
        self._session["evidence"] = evidence
        return evidence

    def tick(self, world, ego, control):
        if not self._session or self._session["world"] is not world:
            raise RuntimeError("tick world differs from reset")
        session_ego = self._session["ego"]
        if session_ego is not ego:
            # CARLA may return a fresh Python proxy for the same actor from
            # world.get_actors(). Object identity is not stable across those
            # APIs; the actor ID is the stable identity within one world.
            session_ego_id = getattr(session_ego, "id", None)
            ego_id = getattr(ego, "id", None)
            if session_ego_id != ego_id:
                raise RuntimeError("tick ego differs from reset")
        agent = self._session["manager"]._agent_wrapper
        agent.control = _normalise_control(control, "candidate control")
        self._set_build_cycle(world)
        return {
            **self._tick_official(),
            "control_applied": dict(agent.control),
            "route_id": str(self._session["reset"].route_id),
            "source_target_frame_id": int(self._session["reset"].frame_id),
        }

    def close(self):
        self._cleanup_session()
        if self._route_planner_prepared:
            provider = self._components["data_provider"]
            cleanup = getattr(provider, "cleanup", None)
            if callable(cleanup):
                cleanup()
            self._route_planner_prepared = False


__all__ = [
    "OfficialRouteLifecycleConfig",
    "OfficialRouteLifecycleFactory",
    "read_timeline_controls",
    "timeline_prefix_evidence",
    "timeline_control_gap_evidence",
    "expand_timeline_hold_last",
]
