"""Reusable closed-loop series primitives.

The package owns the pieces that are independent of a particular model:
worker tuple resolution, deterministic route scheduling, atomic ledgers and
profile-scoped stop control. The registered model provider remains the only
place that knows how to run a UniAD or VAD route.
"""

from .contracts import WorkerTuple, resolve_worker_tuples
from .scheduler import RouteScheduler

__all__ = ["RouteScheduler", "WorkerTuple", "resolve_worker_tuples"]
