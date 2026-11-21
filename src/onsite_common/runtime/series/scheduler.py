"""Deterministic, work-conserving route queue owned by the parent process."""
from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class RouteClaim:
    route_id: str
    worker_id: str


class RouteScheduler:
    """A small in-memory queue; persistence remains the parent's ledger job.

    Routes are always selected in frozen manifest order. Worker completion
    order cannot change the next pending route or its seed.
    """

    def __init__(self, route_ids: Sequence[str], worker_ids: Sequence[str],
                 pause_after: Optional[int] = None) -> None:
        if not route_ids or len(set(route_ids)) != len(route_ids):
            raise ValueError("route_ids must be nonempty and unique")
        if not worker_ids or len(set(worker_ids)) != len(worker_ids):
            raise ValueError("worker_ids must be nonempty and unique")
        if pause_after is not None and pause_after <= 0:
            raise ValueError("pause_after must be positive")
        self._routes = tuple(route_ids)
        self._workers = tuple(worker_ids)
        self._pause_after = pause_after
        self._claimed: Dict[str, str] = {}
        self._terminal: Dict[str, str] = {}
        self._lock = Lock()

    @property
    def routes(self) -> Tuple[str, ...]:
        return self._routes

    def claim_next(self, worker_id: str) -> Optional[RouteClaim]:
        with self._lock:
            if worker_id not in self._workers:
                raise ValueError("unknown worker: {}".format(worker_id))
            if (self._pause_after is not None and
                    len(self._terminal) + len(self._claimed) >= self._pause_after):
                return None
            if worker_id in self._claimed.values():
                raise RuntimeError("worker already owns an active route: {}".format(worker_id))
            for route_id in self._routes:
                if route_id not in self._claimed and route_id not in self._terminal:
                    self._claimed[route_id] = worker_id
                    return RouteClaim(route_id, worker_id)
            return None

    def finish(self, route_id: str, status: str) -> None:
        with self._lock:
            owner = self._claimed.pop(route_id, None)
            if owner is None:
                raise RuntimeError("route is not actively claimed: {}".format(route_id))
            if route_id in self._terminal:
                raise RuntimeError("route reached terminal status twice: {}".format(route_id))
            self._terminal[route_id] = status

    def requeue(self, route_id: str) -> None:
        with self._lock:
            if route_id not in self._claimed:
                raise RuntimeError("route is not actively claimed: {}".format(route_id))
            self._claimed.pop(route_id)

    @property
    def completed_count(self) -> int:
        with self._lock:
            return len(self._terminal)

    @property
    def active(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._claimed)

    @property
    def terminal(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._terminal)

    @property
    def pending(self) -> List[str]:
        with self._lock:
            return [route for route in self._routes
                    if route not in self._claimed and route not in self._terminal]

    @property
    def should_pause(self) -> bool:
        return self._pause_after is not None and self.completed_count >= self._pause_after

    @property
    def done(self) -> bool:
        return not self.pending and not self.active
