"""Runtime primitives shared by closed-loop data and World-on-Rails training."""

from .world_model import (
    BackendTick, EpisodeReset, EpisodeLedger, MapAssetIdentity, OnSiteScore,
    PlannerDecision, PlannerObservation, RolloutBatch, TickLedger, WorldBackend,
    WorldModelRolloutScheduler, WorkerSpec,
)
from .carla_backend import CarlaWorldBackend, CarlaWorldBackendConfig, RouteReplayReset
from .carla_evidence import (
    CarlaEvidenceConfig, CarlaEvidenceProvider, CarlaRouteProgressProvider,
    PolylineRoute, RouteProjection,
)
from .world_on_rails import (
    RailsCandidate, RailsRewardConfig, RailsTransition, RailsRollout,
    WorldOnRailsEngine, WorldOnRailsTrainer, bellman_q, value_from_action_set,
    rollout_quality_key, select_best_rollout,
)

__all__ = [
    "BackendTick", "EpisodeReset", "EpisodeLedger", "MapAssetIdentity", "OnSiteScore",
    "PlannerDecision", "PlannerObservation", "RolloutBatch", "TickLedger", "WorldBackend",
    "WorldModelRolloutScheduler", "WorkerSpec", "RailsCandidate", "RailsRewardConfig",
    "RailsTransition", "RailsRollout", "WorldOnRailsEngine", "WorldOnRailsTrainer",
    "bellman_q", "value_from_action_set", "rollout_quality_key", "select_best_rollout",
    "CarlaWorldBackend",
    "CarlaWorldBackendConfig", "RouteReplayReset", "CarlaEvidenceConfig",
    "CarlaEvidenceProvider", "CarlaRouteProgressProvider", "PolylineRoute",
    "RouteProjection",
]
