"""Typed stage profiles resolved from the canonical configuration bundle."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .project import ProjectConfig


def load_yaml_mapping(path: Path) -> Mapping[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError("config does not exist: {}".format(config_path))
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load project configuration") from exc
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("config must contain a YAML mapping: {}".format(config_path))
    return payload


def _exact(value: object, expected: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("{} requires exactly {}".format(label, sorted(expected)))
    return value


@dataclass(frozen=True)
class StageProfile:
    """Immutable model-neutral values for one validation or training stage."""

    name: str
    purpose: str
    max_steps: int
    runtime_hz: float
    sensor_capture_hz: float
    heavy_hz: float
    pre_event_seconds: float
    post_event_seconds: float
    strategy_profiles: Tuple[str, ...]
    evaluation_pools: Tuple[str, ...]
    allow_synthetic_gate: bool
    teacher_generator: str
    required_capabilities: Tuple[str, ...]
    config_paths: Mapping[str, str]
    config_sha256: Mapping[str, str]
    config: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.name not in ("validation", "stage1"):
            raise ValueError("unknown stage profile: {}".format(self.name))
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if (self.runtime_hz <= 0 or self.sensor_capture_hz <= 0
                or self.heavy_hz <= 0 or self.heavy_hz > self.runtime_hz):
            raise ValueError("invalid capture frequencies")
        if self.pre_event_seconds < 0 or self.post_event_seconds <= 0:
            raise ValueError("collection windows require nonnegative pre-event and positive post-event durations")
        if not self.strategy_profiles:
            raise ValueError("stage profile has no strategy profiles")
        if not self.evaluation_pools or not self.teacher_generator:
            raise ValueError("stage profile lacks evaluation pools or Teacher controller")

    @property
    def collector(self) -> Mapping[str, Any]:
        return {
            "runtime_hz": self.runtime_hz,
            "sensor_capture_hz": self.sensor_capture_hz,
            "heavy_hz": self.heavy_hz,
            "pre_event_seconds": self.pre_event_seconds,
            "post_event_seconds": self.post_event_seconds,
            "teacher_generator": self.teacher_generator,
        }

    @property
    def training(self) -> Mapping[str, Any]:
        return {
            "max_steps": self.max_steps,
            "strategy_profiles": self.strategy_profiles,
            "allow_synthetic_gate": self.allow_synthetic_gate,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "purpose": self.purpose,
            "max_steps": self.max_steps,
            "runtime_hz": self.runtime_hz,
            "sensor_capture_hz": self.sensor_capture_hz,
            "heavy_hz": self.heavy_hz,
            "pre_event_seconds": self.pre_event_seconds,
            "post_event_seconds": self.post_event_seconds,
            "strategy_profiles": list(self.strategy_profiles),
            "evaluation_pools": list(self.evaluation_pools),
            "allow_synthetic_gate": self.allow_synthetic_gate,
            "required_capabilities": list(self.required_capabilities),
            "teacher_generator": self.teacher_generator,
            "config_paths": dict(self.config_paths),
            "config_sha256": dict(self.config_sha256),
        }


def get_stage_profile(
    name: str,
    *,
    root: Optional[Path] = None,
    config_dir: Optional[Path] = None,
    project: Optional["ProjectConfig"] = None,
) -> StageProfile:
    """Resolve a stage from collection/training/evaluation without hidden defaults."""
    if project is None:
        from .project import ProjectConfig
        repository = Path(root) if root is not None else Path(__file__).resolve().parents[3]
        project = ProjectConfig.load(repository, config_dir)
    elif config_dir is not None:
        raise ValueError("pass either an already loaded project or config_dir")
    if name not in project.collection_profiles:
        raise ValueError("unknown stage profile: {}".format(name))
    collection = _exact(
        project.collection_profiles[name],
        {"purpose", "runtime_hz", "sensor_capture_hz", "heavy_hz",
         "pre_event_seconds", "post_event_seconds", "required_capabilities"},
        "collection.profiles.{}".format(name),
    )
    training = _exact(
        project.training_profiles[name],
        {"strategies", "max_steps", "allow_synthetic_gate"},
        "training.profiles.{}".format(name),
    )
    evaluation = _exact(
        project.evaluation_profiles[name], {"sequence"},
        "evaluation.profiles.{}".format(name),
    )
    strategies = training["strategies"]
    pools = evaluation["sequence"]
    required = collection["required_capabilities"]
    if not isinstance(strategies, (list, tuple)) or not isinstance(pools, (list, tuple)):
        raise ValueError("stage strategies and evaluation sequence must be lists")
    if not isinstance(required, (list, tuple)):
        raise ValueError("required_capabilities must be a list")
    records = project.config_records()
    native_model = project.training_config["model"].get(project.default_model, {})
    merged = {
        "collector": {**dict(collection), "supervision": dict(project.collection_supervision)},
        "training": {**dict(training), **dict(native_model)},
        "evaluation": dict(evaluation),
        "data": dict(project.training_config["data"]),
        "strategy_version": project.training_config["strategy_version"],
        "imitation": dict(project.training_config["imitation"]),
        "optimizer": dict(project.training_config["optimizer"]),
        "runtime": dict(project.training_config["runtime"]),
        "disk_watermark": dict(project.collection_storage),
    }
    return StageProfile(
        name=name,
        purpose=str(collection["purpose"]),
        max_steps=int(training["max_steps"]),
        runtime_hz=float(collection["runtime_hz"]),
        sensor_capture_hz=float(collection["sensor_capture_hz"]),
        heavy_hz=float(collection["heavy_hz"]),
        pre_event_seconds=float(collection["pre_event_seconds"]),
        post_event_seconds=float(collection["post_event_seconds"]),
        strategy_profiles=tuple(str(value) for value in strategies),
        evaluation_pools=tuple(str(value) for value in pools),
        allow_synthetic_gate=bool(training["allow_synthetic_gate"]),
        required_capabilities=tuple(str(value) for value in required),
        teacher_generator=project.default_teacher,
        config_paths={record["name"]: record["path"] for record in records},
        config_sha256={record["name"]: record["sha256"] for record in records},
        config=merged,
    )
