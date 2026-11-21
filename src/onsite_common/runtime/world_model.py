"""Deterministic CARLA world-state rollout scheduling.

This module owns the model-agnostic boundary between a second-stage trainer and
the CARLA world.  It intentionally does not turn cached UniAD features into a
new observation.  A cached feature may be carried by :class:`EpisodeReset` for
M1/teacher bookkeeping, but the planner callback only receives observations
returned by the backend after the current world state has been restored or
advanced.

CARLA process startup and shutdown remain owned by the existing runtime shell
(``scripts/headless_carla_runtime.sh``/``scripts/carla_runtime.sh``).  A
``WorldBackend`` is therefore an already isolated CARLA endpoint.  The
scheduler creates at most two independent backend instances from explicit
worker tuples and never shares a client or world between workers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple


Number = Any
Trajectory = Sequence[Sequence[Number]]
Control = Mapping[str, Number]


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{} must be a non-empty string".format(name))
    return value.strip()


def _copy_mapping(value: Mapping[str, Any]) -> Dict[str, Any]:
    # State/event payloads are deliberately kept JSON-like.  Deep-copying at
    # the boundary prevents a mutable CARLA adapter snapshot from changing the
    # already recorded training ledger after the next tick.
    return deepcopy(dict(value))


@dataclass(frozen=True)
class MapAssetIdentity:
    """Exact map identity used for grouping and map-load validation.

    The asset path distinguishes maps such as ``Town05`` and ``Town05_2``
    even when their OpenDRIVE content happens to share a hash.  Neither field
    is inferred from a route or a short Town name.
    """

    asset: str
    opendrive_sha256: str

    def __post_init__(self) -> None:
        _require_text(self.asset, "map asset")
        sha = _require_text(self.opendrive_sha256, "map OpenDRIVE SHA-256")
        if len(sha) != 64 or any(c not in "0123456789abcdefABCDEF" for c in sha):
            raise ValueError("map OpenDRIVE SHA-256 must be 64 hexadecimal characters")

    @property
    def key(self) -> Tuple[str, str]:
        return self.asset, self.opendrive_sha256.lower()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MapAssetIdentity":
        if not isinstance(value, Mapping):
            raise ValueError("map_identity must be a mapping")
        asset = value.get("asset")
        digest = value.get("opendrive_sha256")
        if digest is None:
            digest = value.get("open_drive_sha256")
        if digest is None:
            digest = value.get("xodr_sha256")
        if asset is None or digest is None:
            raise ValueError("map_identity requires asset and opendrive_sha256")
        return cls(str(asset), str(digest))


@dataclass(frozen=True)
class WorkerSpec:
    """Immutable endpoint tuple for one CARLA worker process."""

    worker_id: str
    rpc_port: int
    traffic_manager_port: int
    display: str
    carla_gpu: int = 0
    model_gpu: int = 0

    def __post_init__(self) -> None:
        _require_text(self.worker_id, "worker_id")
        _require_text(self.display, "worker display")
        for name, value in (
            ("rpc_port", self.rpc_port),
            ("traffic_manager_port", self.traffic_manager_port),
        ):
            if not isinstance(value, int) or not 1 <= value <= 65535:
                raise ValueError("{} must be a valid TCP port".format(name))
        for name, value in (("carla_gpu", self.carla_gpu), ("model_gpu", self.model_gpu)):
            if not isinstance(value, int) or value < 0:
                raise ValueError("{} must be a non-negative GPU index".format(name))
        if self.rpc_port == self.traffic_manager_port:
            raise ValueError("rpc_port and traffic_manager_port must differ")

    @property
    def tuple_key(self) -> Tuple[Any, ...]:
        return (
            self.rpc_port,
            self.traffic_manager_port,
            self.display,
            self.carla_gpu,
            self.model_gpu,
        )


@dataclass(frozen=True)
class EpisodeReset:
    """Recorded world snapshot used to reset a rollout.

    ``cached_features`` is intentionally opaque and never forwarded to the
    planner.  It is available to a trainer for M1/teacher loss bookkeeping and
    to the backend factory if it needs a reset reference, but subsequent
    observations must come from the world backend.
    """

    episode_id: str
    map_identity: MapAssetIdentity
    frame_id: int
    world_state: Mapping[str, Any]
    actor_states: Sequence[Mapping[str, Any]]
    cached_features: Optional[Mapping[str, Any]] = None
    route_id: Optional[str] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        _require_text(self.episode_id, "episode_id")
        if not isinstance(self.frame_id, int) or self.frame_id < 0:
            raise ValueError("frame_id must be a non-negative integer")
        if not isinstance(self.world_state, Mapping):
            raise ValueError("world_state must be a mapping")
        if not isinstance(self.actor_states, Sequence):
            raise ValueError("actor_states must be a sequence")
        if self.cached_features is not None and not isinstance(self.cached_features, Mapping):
            raise ValueError("cached_features must be a mapping when provided")


@dataclass(frozen=True)
class PlannerObservation:
    """One fresh planner observation obtained after a world tick."""

    episode_id: str
    tick_index: int
    sim_time_seconds: float
    observation: Mapping[str, Any]
    world_state: Mapping[str, Any]
    events: Sequence[Mapping[str, Any]] = ()
    route_progress: Optional[float] = None

    def __post_init__(self) -> None:
        if self.tick_index < 0:
            raise ValueError("tick_index must be non-negative")
        if not isfinite(float(self.sim_time_seconds)):
            raise ValueError("sim_time_seconds must be finite")
        if not isinstance(self.observation, Mapping):
            raise ValueError("planner observation must be a mapping")
        if not isinstance(self.world_state, Mapping):
            raise ValueError("planner world_state must be a mapping")


@dataclass(frozen=True)
class PlannerDecision:
    """Full-horizon planner output and the control applied for this tick."""

    trajectory: Trajectory
    control: Control
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, Sequence) or len(self.trajectory) < 2:
            raise ValueError("planner trajectory must contain the complete horizon (at least 2 points)")
        for point in self.trajectory:
            if not isinstance(point, Sequence) or len(point) < 2:
                raise ValueError("every trajectory point must contain at least x and y")
            for value in point:
                try:
                    if not isfinite(float(value)):
                        raise ValueError("trajectory values must be finite")
                except (TypeError, ValueError):
                    raise ValueError("trajectory values must be finite")
        if not isinstance(self.control, Mapping) or not self.control:
            raise ValueError("planner control must be a non-empty mapping")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("planner metadata must be a mapping")


@dataclass(frozen=True)
class BackendTick:
    """Fresh world state returned by a backend after applying control."""

    sim_time_seconds: float
    observation: Mapping[str, Any]
    world_state: Mapping[str, Any]
    events: Sequence[Mapping[str, Any]] = ()
    route_progress: Optional[float] = None

    def __post_init__(self) -> None:
        if not isfinite(float(self.sim_time_seconds)):
            raise ValueError("backend sim_time_seconds must be finite")
        if not isinstance(self.observation, Mapping):
            raise ValueError("backend observation must be a mapping")
        if not isinstance(self.world_state, Mapping):
            raise ValueError("backend world_state must be a mapping")
        if self.route_progress is not None and not isfinite(float(self.route_progress)):
            raise ValueError("route_progress must be finite")


class WorldBackend(Protocol):
    """CARLA adapter owned by an isolated runtime tuple.

    Implementations should use the existing runtime shell to start a CARLA
    process.  ``restore`` must teleport/restore every actor and ego state from
    the recorded frame; it must not use cached model features as observations.
    """

    worker_id: str

    def load_map(self, identity: MapAssetIdentity) -> None:
        ...

    def restore(self, reset: EpisodeReset) -> None:
        ...

    def observe(self) -> BackendTick:
        """Return the current state without advancing the world."""
        ...

    def tick(self, control: Control) -> BackendTick:
        ...

    def close(self) -> None:
        ...


@dataclass(frozen=True)
class TickLedger:
    episode_id: str
    worker_id: str
    tick_index: int
    planner_sim_time_seconds: float
    next_sim_time_seconds: float
    trajectory: Trajectory
    control: Control
    planner_observation: Mapping[str, Any]
    planner_world_state: Mapping[str, Any]
    planner_events: Sequence[Mapping[str, Any]]
    next_observation: Mapping[str, Any]
    next_world_state: Mapping[str, Any]
    events: Sequence[Mapping[str, Any]]
    planner_route_progress: Optional[float]
    next_route_progress: Optional[float]
    planner_metadata: Mapping[str, Any]


@dataclass(frozen=True)
class OnSiteScore:
    """Final score returned by an explicit competition evaluator adapter."""

    namespace: str
    total: float
    components: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.namespace != "competition_v1":
            raise ValueError("closed-loop promotion requires competition_v1 score namespace")
        if not isfinite(float(self.total)):
            raise ValueError("OnSite total score must be finite")
        for key, value in self.components.items():
            _require_text(str(key), "score component")
            if not isfinite(float(value)):
                raise ValueError("score component must be finite")


@dataclass
class EpisodeLedger:
    episode_id: str
    route_id: Optional[str]
    map_identity: MapAssetIdentity
    reset_frame_id: int
    worker_id: str
    reset_world_state: Mapping[str, Any] = field(default_factory=dict)
    reset_actor_states: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    ticks: List[TickLedger] = field(default_factory=list)
    status: str = "running"
    failure_reason: Optional[str] = None
    score: Optional[OnSiteScore] = None

    def append(self, tick: TickLedger) -> None:
        if self.status != "running":
            raise RuntimeError("cannot append to a finalized episode ledger")
        if tick.episode_id != self.episode_id or tick.worker_id != self.worker_id:
            raise ValueError("tick identity does not match episode ledger")
        if self.ticks and tick.tick_index <= self.ticks[-1].tick_index:
            raise ValueError("tick indices must increase")
        self.ticks.append(tick)

    def finalize(self, score: Optional[OnSiteScore] = None) -> None:
        if self.status != "running":
            raise RuntimeError("episode ledger already finalized")
        self.score = score
        self.status = "scored" if score is not None else "pending_score"

    def fail(self, reason: str) -> None:
        if self.status != "running":
            raise RuntimeError("episode ledger already finalized")
        self.failure_reason = _require_text(reason, "failure reason")
        self.status = "failed"

    def as_training_records(self) -> List[Dict[str, Any]]:
        """Return complete trajectory/event records for a second-stage trainer."""
        score_metadata = None
        if self.score is not None:
            score_metadata = {
                "namespace": self.score.namespace,
                "total": self.score.total,
                "components": deepcopy(dict(self.score.components)),
            }
        return [
            {
                "episode_id": self.episode_id,
                "route_id": self.route_id,
                "map_identity": self.map_identity.key,
                "reset_frame_id": self.reset_frame_id,
                "worker_id": self.worker_id,
                "episode_status": self.status,
                "failure_reason": self.failure_reason,
                "competition_v1_score": score_metadata,
                "reset_world_state": deepcopy(dict(self.reset_world_state)),
                "reset_actor_states": deepcopy(list(self.reset_actor_states)),
                "tick_index": item.tick_index,
                "planner_sim_time_seconds": item.planner_sim_time_seconds,
                "next_sim_time_seconds": item.next_sim_time_seconds,
                "trajectory": deepcopy(item.trajectory),
                "control": deepcopy(dict(item.control)),
                "planner_observation": deepcopy(dict(item.planner_observation)),
                "planner_world_state": deepcopy(dict(item.planner_world_state)),
                "planner_events": deepcopy(list(item.planner_events)),
                "next_observation": deepcopy(dict(item.next_observation)),
                "next_world_state": deepcopy(dict(item.next_world_state)),
                "events": deepcopy(list(item.events)),
                "planner_route_progress": item.planner_route_progress,
                "next_route_progress": item.next_route_progress,
                "planner_metadata": deepcopy(dict(item.planner_metadata)),
            }
            for item in self.ticks
        ]


@dataclass(frozen=True)
class RolloutBatch:
    ledgers: Sequence[EpisodeLedger]
    worker_ids: Sequence[str]
    map_groups: Mapping[Tuple[str, str, str], Sequence[str]]


PlannerFactory = Callable[[WorkerSpec], Callable[[PlannerObservation], PlannerDecision]]
BackendFactory = Callable[[WorkerSpec], WorldBackend]
ScoreFunction = Callable[[EpisodeLedger], OnSiteScore]


class WorldModelRolloutScheduler:
    """Run fresh-observation rollouts on up to two isolated CARLA workers.

    The scheduler is deliberately independent of UniAD's model structure.  A
    second-stage optimizer supplies ``planner_factory``; each callback is
    invoked once per world tick and must return a full-horizon trajectory plus
    the control consumed by the fixed project controller.  The backend returns
    the next observation after the world has advanced.  No cached feature is
    ever passed into ``PlannerObservation``.
    """

    def __init__(
        self,
        worker_specs: Sequence[WorkerSpec],
        backend_factory: BackendFactory,
        *,
        max_workers: int = 2,
        rollout_seconds: float = 2.0,
        tick_period_seconds: float = 0.05,
        max_ticks: Optional[int] = None,
        score_function: Optional[ScoreFunction] = None,
    ) -> None:
        """Create a scheduler for explicit, isolated CARLA endpoints.

        ``tick_period_seconds`` records the simulation cadence used to turn a
        duration into a tick budget.  ``max_ticks`` can be supplied for an
        exact bounded rollout and takes precedence over the duration.  The
        caller must still record the effective value in its experiment
        manifest; this class does not invent a hidden frequency.
        """
        if not worker_specs:
            raise ValueError("at least one worker specification is required")
        if len(worker_specs) > 2 or max_workers < 1 or max_workers > 2:
            raise ValueError("world-model scheduler supports one or two workers")
        if max_workers > len(worker_specs):
            raise ValueError("max_workers exceeds worker_specs")
        if rollout_seconds <= 0 or not isfinite(float(rollout_seconds)):
            raise ValueError("rollout_seconds must be finite and positive")
        if tick_period_seconds <= 0 or not isfinite(float(tick_period_seconds)):
            raise ValueError("tick_period_seconds must be finite and positive")
        if max_ticks is not None and (not isinstance(max_ticks, int) or max_ticks < 1):
            raise ValueError("max_ticks must be a positive integer when provided")
        ids = [spec.worker_id for spec in worker_specs]
        if len(set(ids)) != len(ids):
            raise ValueError("worker_id values must be unique")
        tuples = [spec.tuple_key for spec in worker_specs]
        if len(set(tuples)) != len(tuples):
            raise ValueError("worker tuples must be unique")
        rpc_ports = {spec.rpc_port for spec in worker_specs}
        tm_ports = {spec.traffic_manager_port for spec in worker_specs}
        displays = {spec.display for spec in worker_specs}
        if len(rpc_ports) != len(worker_specs) or len(tm_ports) != len(worker_specs):
            raise ValueError("CARLA RPC and Traffic Manager ports must be unique")
        if len(displays) != len(worker_specs):
            raise ValueError("CARLA displays must be unique")
        if rpc_ports.intersection(tm_ports):
            raise ValueError("CARLA RPC and Traffic Manager ports must not overlap")
        self.worker_specs = tuple(worker_specs)
        self.backend_factory = backend_factory
        self.max_workers = max_workers
        self.rollout_seconds = float(rollout_seconds)
        self.tick_period_seconds = float(tick_period_seconds)
        self.max_ticks = max_ticks
        self.score_function = score_function

    @staticmethod
    def group_episodes_by_map(episodes: Iterable[EpisodeReset]) -> Dict[Tuple[str, str, str], List[EpisodeReset]]:
        grouped: Dict[Tuple[str, str, str], List[EpisodeReset]] = {}
        seen: set = set()
        for episode in episodes:
            # One recorded episode contributes multiple valid reset frames.  A
            # reset is unique by episode identity plus source frame, while the
            # same pair must never be scheduled twice.
            reset_key = (episode.episode_id, episode.frame_id)
            if reset_key in seen:
                raise ValueError(
                    "duplicate episode reset: {} frame {}".format(
                        episode.episode_id, episode.frame_id
                    )
                )
            seen.add(reset_key)
            # Route configuration is part of the world binding.  Two routes
            # on one map must not share a restored route/light context.
            group_key = (
                episode.map_identity.key[0],
                episode.map_identity.key[1],
                episode.route_id or "",
            )
            grouped.setdefault(group_key, []).append(episode)
        for group in grouped.values():
            group.sort(key=lambda item: (item.episode_id, item.frame_id))
        return dict(sorted(grouped.items(), key=lambda item: item[0]))

    def run(
        self,
        episodes: Sequence[EpisodeReset],
        planner_factory: PlannerFactory,
    ) -> RolloutBatch:
        if not episodes:
            raise ValueError("at least one episode reset is required")
        grouped = self.group_episodes_by_map(episodes)
        jobs = self._partition_groups(grouped)
        worker_ids = [spec.worker_id for spec in self.worker_specs[: len(jobs)]]
        tasks = []
        for worker_id, job in zip(worker_ids, jobs):
            spec = next(item for item in self.worker_specs if item.worker_id == worker_id)
            tasks.append((spec, job))
        ledgers: List[EpisodeLedger] = []
        with ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="carla-world") as pool:
            futures = [pool.submit(self._run_worker, spec, job, planner_factory) for spec, job in tasks]
            try:
                for future in as_completed(futures):
                    ledgers.extend(future.result())
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        ledgers.sort(key=lambda item: (item.episode_id, item.reset_frame_id))
        return RolloutBatch(
            ledgers=tuple(ledgers),
            worker_ids=tuple(worker_ids),
            map_groups={key: tuple(item.episode_id for item in value) for key, value in grouped.items()},
        )

    def _partition_groups(self, grouped: Mapping[Tuple[str, str, str], Sequence[EpisodeReset]]) -> List[List[EpisodeReset]]:
        jobs: List[List[EpisodeReset]] = [[] for _ in range(min(self.max_workers, len(grouped)))]
        if not jobs:
            # A non-empty episode list always gives a group; this is defensive.
            raise ValueError("cannot partition empty map groups")
        for index, group in enumerate(grouped.values()):
            jobs[index % len(jobs)].extend(group)
        # With one map group, split episodes to use two independent CARLA
        # workers.  This is explicit and deterministic; map identity is still
        # preserved on every reset and each worker loads the exact same asset.
        if len(jobs) == 1 and self.max_workers == 2 and len(jobs[0]) > 1:
            source = jobs[0]
            midpoint = (len(source) + 1) // 2
            jobs = [source[:midpoint], source[midpoint:]]
        return [job for job in jobs if job]

    def _run_worker(
        self,
        spec: WorkerSpec,
        episodes: Sequence[EpisodeReset],
        planner_factory: PlannerFactory,
    ) -> List[EpisodeLedger]:
        backend = self.backend_factory(spec)
        if backend is None or getattr(backend, "worker_id", None) != spec.worker_id:
            raise ValueError("backend_factory returned a backend with the wrong worker identity")
        planner = planner_factory(spec)
        if not callable(planner):
            raise ValueError("planner_factory must return a callable planner")
        loaded_map: Optional[MapAssetIdentity] = None
        ledgers: List[EpisodeLedger] = []
        try:
            for reset in episodes:
                if loaded_map != reset.map_identity:
                    backend.load_map(reset.map_identity)
                    loaded_map = reset.map_identity
                backend.restore(reset)
                ledger = EpisodeLedger(
                    episode_id=reset.episode_id,
                    route_id=reset.route_id,
                    map_identity=reset.map_identity,
                    reset_frame_id=reset.frame_id,
                    worker_id=spec.worker_id,
                    reset_world_state=_copy_mapping(reset.world_state),
                    reset_actor_states=tuple(_copy_mapping(actor) for actor in reset.actor_states),
                )
                try:
                    self._run_episode(backend, planner, reset, ledger)
                    score = self.score_function(ledger) if self.score_function is not None else None
                    if score is not None and not isinstance(score, OnSiteScore):
                        raise ValueError("score_function must return OnSiteScore")
                    ledger.finalize(score)
                except Exception as exc:
                    ledger.fail("{}: {}".format(type(exc).__name__, exc))
                ledgers.append(ledger)
        finally:
            backend.close()
        return ledgers

    def _run_episode(
        self,
        backend: WorldBackend,
        planner: Callable[[PlannerObservation], PlannerDecision],
        reset: EpisodeReset,
        ledger: EpisodeLedger,
    ) -> None:
        tick_budget = self.max_ticks or max(
            1, int(round(self.rollout_seconds / self.tick_period_seconds))
        )
        current = backend.observe()
        for tick_index in range(tick_budget):
            observation = PlannerObservation(
                episode_id=reset.episode_id,
                tick_index=tick_index,
                sim_time_seconds=current.sim_time_seconds,
                observation=_copy_mapping(current.observation),
                world_state=_copy_mapping(current.world_state),
                events=tuple(_copy_mapping(event) for event in current.events),
                route_progress=current.route_progress,
            )
            decision = planner(observation)
            if not isinstance(decision, PlannerDecision):
                raise ValueError("planner callback must return PlannerDecision")
            next_tick = backend.tick(decision.control)
            ledger.append(
                TickLedger(
                    episode_id=reset.episode_id,
                    worker_id=ledger.worker_id,
                    tick_index=tick_index,
                    planner_sim_time_seconds=observation.sim_time_seconds,
                    next_sim_time_seconds=next_tick.sim_time_seconds,
                    trajectory=deepcopy(tuple(tuple(point) for point in decision.trajectory)),
                    control=deepcopy(dict(decision.control)),
                    planner_observation=_copy_mapping(observation.observation),
                    planner_world_state=_copy_mapping(observation.world_state),
                    planner_events=tuple(_copy_mapping(event) for event in observation.events),
                    next_observation=_copy_mapping(next_tick.observation),
                    next_world_state=_copy_mapping(next_tick.world_state),
                    events=tuple(_copy_mapping(event) for event in next_tick.events),
                    planner_route_progress=observation.route_progress,
                    next_route_progress=next_tick.route_progress,
                    planner_metadata=deepcopy(dict(decision.metadata)),
                )
            )
            current = next_tick
