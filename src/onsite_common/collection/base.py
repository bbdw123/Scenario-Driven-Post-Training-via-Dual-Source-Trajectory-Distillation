"""Model-neutral collector contract used by all stage profiles."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple
from ..configuration.profiles import StageProfile
from ..experiments.seeds import build_seed_manifest, write_seed_manifest

@dataclass(frozen=True)
class CollectionRequest:
    root: Path
    output_dir: Path
    route_id: str
    repeat: int
    profile: StageProfile
    raw_root: Optional[Path] = None
    episode_id: Optional[str] = None
    metric_jsonl: Optional[Path] = None
    completed_worker_recovery: bool = False
    planning_cache_recovery: Optional[Mapping[str, str]] = None
    recovery_dir: Optional[Path] = None
    port: Optional[int] = None
    tm_port: Optional[int] = None
    map_override: Optional[str] = None
    controller: str = "student"
    model_gpu: int = 1
    carla_gpu: int = 0
    worker_timeout: int = 1800
    project_seed: Optional[int] = None
    results_dir: Optional[Path] = None
    logs_dir: Optional[Path] = None
    route_xml: Optional[Path] = None
    runner_variant: str = "optimized_tf32"
    agent_blocked_game_seconds: Optional[int] = None
    agent_blocked_min_speed_mps: Optional[float] = None
    agent_blocked_rule_kind: Optional[str] = None
    checkpoint_path: Optional[Path] = None
    teacher_shadow_mode: str = "off"
    takeover_mode: str = "off"
    episode_role: str = "evaluation"
    collect_data: bool = True
    collect_supervision: bool = False
    capture_profile: str = "compact"
    required_capabilities: Tuple[str, ...] = ()
    dry_run: bool = False
    route_source_kind: str = "configured_project_source"
    route_xml_sha256: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["root"] = str(self.root)
        value["output_dir"] = str(self.output_dir)
        value["profile"] = self.profile.to_dict()
        value.pop("required_capabilities", None)
        for key in ("raw_root", "results_dir", "logs_dir", "route_xml", "episode_id", "metric_jsonl", "recovery_dir", "map_override", "checkpoint_path", ):
            if value.get(key) is not None:
                value[key] = str(value[key])
        return value

@dataclass(frozen=True)
class CollectionResult:
    status: str
    route_id: str
    repeat: int
    stage: str
    output_dir: str
    seed_manifest: str
    details: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "route_id": self.route_id, "repeat": self.repeat,
                "stage": self.stage, "output_dir": self.output_dir,
                "seed_manifest": self.seed_manifest, **dict(self.details)}

class BaseCollector(ABC):
    """Template method for seed/request bookkeeping and strict collection."""
    def execute(self, request: CollectionRequest) -> CollectionResult:
        output = Path(request.output_dir).resolve()
        if request.project_seed is None:
            raise ValueError("collection requires the resolved project seed")
        seed = build_seed_manifest(request.project_seed, request.route_id, request.repeat,
                                   config=request.profile.config)
        seed_path = output / "seed_manifest.json"
        if request.dry_run:
            return CollectionResult("DRY_RUN", request.route_id, request.repeat,
                                    request.profile.name, str(output), str(seed_path),
                                    {"profile": request.profile.to_dict(),
                                     "planned_seed_manifest": seed})
        if request.completed_worker_recovery:
            if request.metric_jsonl is None or request.recovery_dir is not None:
                raise ValueError("completed-worker recovery requires its original metric stream")
            from ..experiments.seeds import read_seed_manifest
            recorded = read_seed_manifest(seed_path)
            if recorded != seed:
                raise ValueError("completed-worker recovery seed differs from the recorded run")
            details = self.collect(request, recorded)
            return CollectionResult("PASS", request.route_id, request.repeat,
                                    request.profile.name, str(output), str(seed_path), dict(details))
        if request.planning_cache_recovery is not None:
            raise ValueError("planning-cache recovery requires completed_worker_recovery")
        output.mkdir(parents=True, exist_ok=True)
        write_seed_manifest(seed_path, seed)
        import json
        (output / "collection_request.json").write_text(
            json.dumps(request.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        details = self.collect(request, seed)
        return CollectionResult("PASS", request.route_id, request.repeat,
                                request.profile.name, str(output), str(seed_path), dict(details))

    @abstractmethod
    def collect(self, request: CollectionRequest,
                seed_manifest: Mapping[str, Any]) -> Mapping[str, Any]:
        raise NotImplementedError
