"""Typed contracts for multi-worker closed-loop series requests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple


def _as_int(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("{} must be an integer >= {}".format(field, minimum))
    return value


@dataclass(frozen=True)
class WorkerTuple:
    """One fully isolated CARLA/evaluator resource tuple."""

    worker_id: str
    carla_port: int
    traffic_manager_port: int
    carla_gpu: int
    model_gpu: int
    display_num: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], index: int) -> "WorkerTuple":
        if not isinstance(value, Mapping):
            raise ValueError("parallel.tuples[{}] must be a mapping".format(index))
        worker_id = value.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("parallel.tuples[{}].worker_id is required".format(index))
        carla_port = _as_int(value.get("carla_port"), "{}.carla_port".format(worker_id), 1)
        tm_port = _as_int(value.get("traffic_manager_port"),
                          "{}.traffic_manager_port".format(worker_id), 1)
        carla_gpu = _as_int(value.get("carla_gpu"), "{}.carla_gpu".format(worker_id))
        model_gpu = _as_int(value.get("model_gpu"), "{}.model_gpu".format(worker_id))
        display = value.get("display_num", 100 + carla_port % 9000)
        display_num = _as_int(display, "{}.display_num".format(worker_id), 1)
        if carla_port == tm_port:
            raise ValueError("worker {} uses the same CARLA and TM port".format(worker_id))
        return cls(worker_id, carla_port, tm_port, carla_gpu, model_gpu, display_num)

    @property
    def runtime(self) -> Mapping[str, int]:
        return {
            "carla": self.carla_port,
            "traffic_manager": self.traffic_manager_port,
            "carla_gpu": self.carla_gpu,
            "model_gpu": self.model_gpu,
        }

    def as_dict(self) -> Mapping[str, Any]:
        return {
            "worker_id": self.worker_id,
            "carla_port": self.carla_port,
            "traffic_manager_port": self.traffic_manager_port,
            "carla_gpu": self.carla_gpu,
            "model_gpu": self.model_gpu,
            "display_num": self.display_num,
            "display": ":{}".format(self.display_num),
        }


def default_worker_count(mode: str, parallel: Mapping[str, Any]) -> int:
    defaults = parallel.get("defaults", {})
    if not isinstance(defaults, Mapping):
        raise ValueError("collection.parallel.defaults must be a mapping")
    value = defaults.get(mode)
    if value is None:
        raise ValueError("collection.parallel.defaults lacks {}".format(mode))
    return _as_int(value, "collection.parallel.defaults.{}".format(mode), 1)


def resolve_worker_tuples(config: Any, mode: str, requested: Optional[int] = None) -> Tuple[WorkerTuple, ...]:
    """Resolve a requested count without silently reducing it.

    ProjectConfig.parallel is intentionally a mapping so the common layer does
    not depend on a model native runner. A minimal config object used by legacy
    unit tests still resolves to its one historical runtime tuple.
    """
    parallel = getattr(config, "parallel", None)
    if not isinstance(parallel, Mapping):
        runtime = getattr(config, "runtime", None)
        if not isinstance(runtime, Mapping):
            raise ValueError("parallel worker configuration is missing")
        count = 1 if requested is None else _as_int(requested, "workers", 1)
        if count != 1:
            raise ValueError("parallel worker tuples are not configured")
        return (WorkerTuple("worker0", int(runtime["carla_port"]),
                            int(runtime["traffic_manager_port"]), int(runtime["carla_gpu"]),
                            int(runtime["model_gpu"]),
                            100 + int(runtime["carla_port"]) % 9000),)
    count = default_worker_count(mode, parallel) if requested is None else _as_int(requested, "workers", 1)
    maximum = _as_int(parallel.get("max_workers"), "collection.parallel.max_workers", 1)
    if count > maximum:
        raise ValueError("workers={} exceeds configured max_workers={}".format(count, maximum))
    raw_tuples = parallel.get("tuples")
    if not isinstance(raw_tuples, Sequence) or isinstance(raw_tuples, (str, bytes)):
        raise ValueError("collection.parallel.tuples must be a list")
    tuples = tuple(WorkerTuple.from_mapping(item, i) for i, item in enumerate(raw_tuples))
    validate_worker_tuples(tuples, count)
    return tuples[:count]


def validate_worker_tuples(tuples: Sequence[WorkerTuple], requested: Optional[int] = None) -> None:
    if not tuples:
        raise ValueError("at least one worker tuple is required")
    if requested is not None and requested > len(tuples):
        raise ValueError("requested workers exceed configured worker tuples")
    ids = [item.worker_id for item in tuples]
    ports = [item.carla_port for item in tuples]
    tm_ports = [item.traffic_manager_port for item in tuples]
    displays = [item.display_num for item in tuples]
    if len(ids) != len(set(ids)):
        raise ValueError("parallel worker IDs must be unique")
    if len(ports) != len(set(ports)) or len(tm_ports) != len(set(tm_ports)):
        raise ValueError("parallel CARLA/TM ports must be unique")
    if len(displays) != len(set(displays)):
        raise ValueError("parallel X displays must be unique")
    if set(ports) & set(tm_ports):
        raise ValueError("CARLA and TM ports must not overlap across worker tuples")
