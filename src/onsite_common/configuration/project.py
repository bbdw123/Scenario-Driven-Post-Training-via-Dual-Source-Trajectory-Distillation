"""Canonical configuration bundle shared by UniAD and VAD.

Exactly five reusable YAML files form the active configuration surface. A run
selects stage/route/checkpoint through the CLI and freezes the resolved bundle;
it never supplies an experiment-specific YAML file.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .profiles import load_yaml_mapping
from .training import TrainingConfig

_CONFIG_FILES = {
    "project": "project.yaml",
    "collection": "collection.yaml",
    "teacher": "teacher.yaml",
    "training": "training.yaml",
    "evaluation": "evaluation.yaml",
}
_STAGES = {"validation", "stage1"}


def _exact_keys(value: object, expected: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("{} requires exactly {}".format(label, sorted(expected)))
    return value


def _inside(root: Path, value: object, label: str, *, require_file: bool = True) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("{} path is required".format(label))
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("{} escapes project root".format(label)) from exc
    if require_file and not path.is_file():
        raise FileNotFoundError("{} missing: {}".format(label, path))
    return path


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    config_dir: Path
    config_paths: Mapping[str, Path]
    raw_configs: Mapping[str, Mapping[str, Any]]
    project_seed: int
    default_model: str
    default_teacher: str
    default_runner_variant: str
    formal_runner_variant: str
    accelerated_blocked_game_seconds: int
    blocked_policy: Mapping[str, Any]
    evaluator_namespace: str
    diagnostic_evaluator_namespace: Optional[str]
    raw_schema: str
    route_xml: Mapping[str, Optional[Path]]
    model_checkpoints: Mapping[str, Path]
    runtime: Mapping[str, int]
    parallel: Mapping[str, Any]
    collection_profiles: Mapping[str, Mapping[str, Any]]
    training_profiles: Mapping[str, Mapping[str, Any]]
    evaluation_profiles: Mapping[str, Mapping[str, Any]]
    teacher_profiles: Mapping[str, Mapping[str, Any]]
    collection_supervision: Mapping[str, Any]
    collection_storage: Mapping[str, Any]
    training_config: Mapping[str, Any]
    training: TrainingConfig

    @classmethod
    def load(cls, root: Path, directory: Optional[Path] = None) -> "ProjectConfig":
        root = Path(root).resolve()
        config_dir = Path(directory) if directory is not None else root / "protocol/configs"
        if not config_dir.is_absolute():
            config_dir = root / config_dir
        config_dir = config_dir.resolve()
        if not config_dir.is_dir():
            raise FileNotFoundError("config directory missing: {}".format(config_dir))
        yaml_files = {path.relative_to(config_dir).as_posix() for path in config_dir.rglob("*.yaml")}
        expected_files = set(_CONFIG_FILES.values())
        if yaml_files != expected_files:
            raise ValueError(
                "active config directory must contain exactly {} (found {})".format(
                    sorted(expected_files), sorted(yaml_files)))
        paths = {name: config_dir / filename for name, filename in _CONFIG_FILES.items()}
        configs = {name: load_yaml_mapping(path) for name, path in paths.items()}

        project = _exact_keys(
            configs["project"],
            {"schema_version", "project_seed", "default_model", "raw_schema", "models", "sources"},
            "project.yaml",
        )
        if project["schema_version"] != "onsite_project_v2":
            raise ValueError("unsupported project config schema")
        seed = project["project_seed"]
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2 ** 32:
            raise ValueError("project_seed must be a uint32 integer")
        model = project["default_model"]
        if model not in ("uniad", "vad"):
            raise ValueError("default_model must be uniad or vad")
        if project["raw_schema"] != "posttraining_v1":
            raise ValueError("unsupported raw schema")

        sources = _exact_keys(project["sources"], {"b2d", "a", "b"}, "project.sources")
        routes = {}
        for name, entry in sources.items():
            source = _exact_keys(entry, {"route_xml"}, "project.sources.{}".format(name))
            value = source["route_xml"]
            routes[name] = None if value is None else _inside(root, value, "{} route XML".format(name))

        models = project["models"]
        if not isinstance(models, Mapping) or not models:
            raise ValueError("project.models must declare model assets")
        checkpoints = {}
        for model_name, assets in models.items():
            if model_name not in ("uniad", "vad"):
                raise ValueError("unknown model asset group: {}".format(model_name))
            model_assets = _exact_keys(assets, {"official_checkpoint"}, "project.models.{}".format(model_name))
            checkpoints[model_name] = _inside(
                root, model_assets["official_checkpoint"], "{} official checkpoint".format(model_name))
        if model not in checkpoints:
            raise ValueError("default_model has no declared official checkpoint")

        collection = _exact_keys(
            configs["collection"], {"schema_version", "runner", "runtime", "parallel", "profiles", "storage", "supervision"},
            "collection.yaml")
        if collection["schema_version"] != "onsite_collection_v1":
            raise ValueError("unsupported collection config schema")
        runner = _exact_keys(collection["runner"], {"default_variant", "formal_variant", "blocked_policy"}, "collection.runner")
        if runner["default_variant"] not in ("amp_mixed", "optimized_tf32", "original_fp32"):
            raise ValueError("unknown default runner variant")
        if runner["formal_variant"] != "original_fp32":
            raise ValueError("formal runner must remain original_fp32")
        blocked_policy = _exact_keys(runner["blocked_policy"],
            {"generic_game_seconds", "reviewed_cautious_game_seconds", "reviewed_fast_fail_game_seconds",
             "reviewed_fast_fail_min_speed_mps", "reviewed_family_manifest",
             "reviewed_family_manifest_sha256", "reviewed_fast_fail_families"},
            "collection.runner.blocked_policy")
        thresholds = [blocked_policy[key] for key in (
            "generic_game_seconds", "reviewed_cautious_game_seconds", "reviewed_fast_fail_game_seconds")]
        if any(isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 60
               for value in thresholds):
            raise ValueError("collection blocked policy game seconds must be integers in 1..60")
        if not 1 <= thresholds[2] <= thresholds[1] <= 60:
            raise ValueError("reviewed blocked tiers require fast <= cautious <= 60")
        if blocked_policy["reviewed_fast_fail_min_speed_mps"] not in (0.1, 0.2, 0.3):
            raise ValueError("fast-fail blocked min speed must be 0.1, 0.2 or 0.3 m/s")
        reviewed_path = _inside(root, blocked_policy["reviewed_family_manifest"],
                                "reviewed blocked family manifest")
        reviewed_bytes = reviewed_path.read_bytes()
        reviewed_sha = hashlib.sha256(reviewed_bytes).hexdigest()
        if blocked_policy["reviewed_family_manifest_sha256"] != reviewed_sha:
            raise ValueError("reviewed blocked family manifest SHA-256 drift")
        reviewed_payload = json.loads(reviewed_bytes.decode("utf-8"))
        reviewed = reviewed_payload.get("families")
        if (reviewed_payload.get("schema_version") != "uniad_stage1_family_set_v1" or
                not isinstance(reviewed, list) or not reviewed or
                any(not isinstance(name, str) or not name for name in reviewed) or
                len(reviewed) != len(set(reviewed))):
            raise ValueError("reviewed blocked family manifest is invalid")
        fast = blocked_policy["reviewed_fast_fail_families"]
        if (not isinstance(fast, list) or not fast or
                any(not isinstance(name, str) for name in fast) or
                len(fast) != len(set(fast)) or not set(fast).issubset(reviewed)):
            raise ValueError("reviewed fast-fail families must be a nonempty reviewed subset")
        blocked = blocked_policy["generic_game_seconds"]
        registered_blocked_policy = dict(blocked_policy, reviewed_families=tuple(reviewed))
        runtime = _exact_keys(
            collection["runtime"],
            {"carla_port", "traffic_manager_port", "carla_gpu", "model_gpu", "timeout_seconds"},
            "collection.runtime")
        runtime_values = dict(runtime)
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
               for value in runtime_values.values()):
            raise ValueError("collection runtime values must be nonnegative integers")
        if any(runtime_values[key] <= 0 for key in ("carla_port", "traffic_manager_port", "timeout_seconds")):
            raise ValueError("runtime ports and timeout must be positive")
        if runtime_values["carla_port"] == runtime_values["traffic_manager_port"]:
            raise ValueError("CARLA and traffic manager need distinct ports")
        parallel = _exact_keys(collection["parallel"],
                               {"max_workers", "defaults", "startup_stagger_seconds", "tuples"},
                               "collection.parallel")
        if (isinstance(parallel["max_workers"], bool) or
                not isinstance(parallel["max_workers"], int) or parallel["max_workers"] < 1 or
                parallel["max_workers"] > 4):
            raise ValueError("parallel.max_workers must be an integer in 1..4")
        defaults = parallel["defaults"]
        if not isinstance(defaults, Mapping) or set(defaults) != {"shadow", "uniad", "vad", "teacher"}:
            raise ValueError("parallel.defaults must define shadow, uniad, vad and teacher")
        if any(isinstance(value, bool) or not isinstance(value, int) or
               value < 1 or value > parallel["max_workers"] for value in defaults.values()):
            raise ValueError("parallel defaults must be within max_workers")
        stagger = parallel["startup_stagger_seconds"]
        if isinstance(stagger, bool) or not isinstance(stagger, (int, float)) or stagger < 0:
            raise ValueError("parallel.startup_stagger_seconds must be nonnegative")
        raw_tuples = parallel["tuples"]
        if not isinstance(raw_tuples, list) or len(raw_tuples) < parallel["max_workers"]:
            raise ValueError("parallel.tuples must provide max_workers entries")
        from src.onsite_common.runtime.series.contracts import WorkerTuple, validate_worker_tuples
        worker_tuples = tuple(WorkerTuple.from_mapping(item, index)
                              for index, item in enumerate(raw_tuples))
        validate_worker_tuples(worker_tuples, parallel["max_workers"])
        supervision = _exact_keys(collection["supervision"],
            {"enabled", "depth_hz", "annotation_hz", "queue_frames", "timeout_seconds", "source_manifest"},
            "collection.supervision")
        if not isinstance(supervision["enabled"], bool):
            raise ValueError("supervision.enabled must be boolean")
        if supervision["depth_hz"] != 20 or supervision["annotation_hz"] != 20:
            raise ValueError("official supervision requires 20 Hz depth and 20 Hz two-phase annotations")
        if (isinstance(supervision["queue_frames"], bool)
                or not isinstance(supervision["queue_frames"], int)
                or not 2 <= supervision["queue_frames"] <= 4):
            raise ValueError("supervision queue_frames must be 2..4")
        if not 0 < supervision["timeout_seconds"] <= 120:
            raise ValueError("supervision timeout must be 0..120 seconds")
        if supervision["source_manifest"] != "protocol/manifests/collection/official_annotation_sources_v1.json":
            raise ValueError("unexpected official annotation source manifest")
        collection_profiles = _exact_keys(collection["profiles"], _STAGES, "collection.profiles")
        storage = _exact_keys(
            collection["storage"],
            {"hard_disk_low_watermark_gb", "soft_disk_low_watermark_gb", "min_free_bytes",
             "max_episode_gb", "max_stage1_pilot_gb", "max_writer_queue_mb", "writer_queue_limit"},
            "collection.storage")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0
               for value in storage.values()):
            raise ValueError("collection storage limits must be positive numbers")
        if storage["soft_disk_low_watermark_gb"] <= storage["hard_disk_low_watermark_gb"]:
            raise ValueError("soft disk watermark must exceed hard watermark")

        teacher = _exact_keys(
            configs["teacher"], {"schema_version", "selection", "profiles"}, "teacher.yaml")
        if teacher["schema_version"] != "onsite_teacher_v2":
            raise ValueError("unsupported teacher config schema")
        selection = _exact_keys(teacher["selection"], {"version"}, "teacher.selection")
        teacher_name = selection["version"]
        from src.onsite_common.teacher.versions import get_teacher_version
        teacher_registration = get_teacher_version(teacher_name)
        if teacher_registration.scorer_namespace == "competition_v1":
            raise ValueError("Teacher scorer cannot use the official score namespace")
        teacher_profiles = teacher["profiles"]
        if not isinstance(teacher_profiles, Mapping) or teacher_name not in teacher_profiles:
            raise ValueError("selected Teacher version has no profile in teacher.yaml")
        teacher_registration.validate_candidate_config(root)

        training = configs["training"]
        training_view = TrainingConfig.from_mapping(training, paths["training"])
        training_profiles = training["profiles"]
        for name, native in training["model"].items():
            if name not in models:
                raise ValueError("training model has no project asset: {}".format(name))
            _inside(root, native["native_config"], "{} native config".format(name))
        if model not in training["model"]:
            raise ValueError("default model has no training configuration")
        evaluation = _exact_keys(
            configs["evaluation"], {"schema_version", "formal", "diagnostic", "profiles"},
            "evaluation.yaml")
        if evaluation["schema_version"] != "onsite_evaluation_v1":
            raise ValueError("unsupported evaluation config schema")
        formal = _exact_keys(evaluation["formal"], {"namespace", "source", "require_official"}, "evaluation.formal")
        if formal["namespace"] != "competition_v1" or formal["require_official"] is not True:
            raise ValueError("formal evaluator must be required competition_v1")
        evaluator_source = _inside(
            root, formal["source"], "official evaluator source", require_file=False)
        if not evaluator_source.is_dir():
            raise FileNotFoundError("official evaluator source missing: {}".format(evaluator_source))
        diagnostic = _exact_keys(
            evaluation["diagnostic"], {"closed_loop_namespace", "teacher_candidate_namespace"},
            "evaluation.diagnostic")
        if diagnostic["closed_loop_namespace"] != "b2d_proxy":
            raise ValueError("closed-loop diagnostic namespace must be b2d_proxy")
        if diagnostic["teacher_candidate_namespace"] != teacher_registration.scorer_namespace:
            raise ValueError("Teacher proposal and evaluation namespace disagree")
        evaluation_profiles = _exact_keys(evaluation["profiles"], _STAGES, "evaluation.profiles")

        return cls(
            root=root, config_dir=config_dir, config_paths=paths, raw_configs=configs,
            project_seed=seed, default_model=model, default_teacher=teacher_name,
            default_runner_variant=runner["default_variant"],
            formal_runner_variant=runner["formal_variant"],
            accelerated_blocked_game_seconds=blocked,
            blocked_policy=registered_blocked_policy,
            evaluator_namespace=formal["namespace"],
            diagnostic_evaluator_namespace=diagnostic["closed_loop_namespace"],
            raw_schema=project["raw_schema"], route_xml=routes,
            model_checkpoints=checkpoints, runtime=runtime_values,
            parallel=dict(parallel), collection_profiles=collection_profiles,
            training_profiles=training_profiles,
            evaluation_profiles=evaluation_profiles,
            teacher_profiles=teacher_profiles,
            collection_supervision=dict(supervision),
            collection_storage=dict(collection["storage"]),
            training_config=training, training=training_view,
        )

    def require_route_xml(self, source: str) -> Path:
        if source not in self.route_xml:
            raise ValueError("source must be b2d, a or b")
        path = self.route_xml[source]
        if path is None:
            raise FileNotFoundError("{} route XML has not been released".format(source))
        return path

    def resolve_blocked_rule(self, variant: Optional[str], families: list[str],
                             requested: Optional[int] = None) -> Mapping[str, Any]:
        """Apply only the pinned 27-family accelerated policy; unknowns are generic."""
        if not isinstance(families, list) or not families or any(
                not isinstance(name, str) or not name for name in families):
            raise ValueError("official route requires named scenario families")
        if requested is not None and (isinstance(requested, bool) or
                not isinstance(requested, int) or not 1 <= requested <= 60):
            raise ValueError("collection blocked override must be an integer in 1..60")
        if variant not in ("amp_mixed", "optimized_tf32", "teacher"):
            if requested is not None:
                raise ValueError("--blocked-game-seconds is only for amp_mixed or optimized_tf32")
            return {"rule_kind": "official_unmodified", "agent_blocked_game_seconds": 60,
                    "agent_blocked_min_speed_mps": 0.1,
                    "family_names": families, "reviewed_family_manifest_sha256": None}
        policy = self.blocked_policy
        names = set(families)
        reviewed = set(policy["reviewed_families"])
        fast = set(policy["reviewed_fast_fail_families"])
        if names.issubset(fast):
            kind, seconds = "reviewed_fast_fail", policy["reviewed_fast_fail_game_seconds"]
        elif names.issubset(reviewed):
            kind, seconds = "reviewed_cautious", policy["reviewed_cautious_game_seconds"]
        else:
            kind, seconds = "generic_unreviewed", policy["generic_game_seconds"]
        if requested is not None:
            seconds = requested
            kind += "_cli_override"
        return {"rule_kind": kind, "agent_blocked_game_seconds": seconds,
                "agent_blocked_min_speed_mps": (
                    policy["reviewed_fast_fail_min_speed_mps"] if names.issubset(fast) else 0.1),
                "family_names": families,
                "reviewed_family_manifest_sha256": policy["reviewed_family_manifest_sha256"]}

    def official_checkpoint(self, model: str) -> Path:
        if model not in self.model_checkpoints:
            raise FileNotFoundError("{} official checkpoint is not configured".format(model))
        return self.model_checkpoints[model]

    def config_records(self) -> Tuple[Mapping[str, str], ...]:
        records = []
        for name in _CONFIG_FILES:
            path = self.config_paths[name]
            records.append({
                "name": name,
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        return tuple(records)

    def bundle_sha256(self) -> str:
        digest = hashlib.sha256()
        for record in self.config_records():
            digest.update(record["name"].encode("utf-8"))
            digest.update(record["sha256"].encode("ascii"))
        return digest.hexdigest()
