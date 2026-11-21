"""One typed view of the canonical regression-only training configuration."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .profiles import _exact


_ALLOWED_AUTHORITIES = frozenset(("teacher_takeover", "student"))


def _positive(value: Any, label: str, *, integer: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0
            or (integer and not isinstance(value, int))):
        raise ValueError("{} must be a positive {}".format(label, "integer" if integer else "number"))


def validate_route_weights(value: Any, known_routes: Optional[Sequence[str]] = None) -> Mapping[str, float]:
    """Validate explicit route IDs and positive finite weights at the boundary."""
    if not isinstance(value, Mapping):
        raise ValueError("imitation.route_weights must be a route-to-weight mapping")
    weights = {}
    for route, weight in value.items():
        if not isinstance(route, str) or not route or route != route.strip():
            raise ValueError("route weight keys must be explicit nonempty route ID strings")
        _positive(weight, "route weight for " + route)
        weights[route] = float(weight)
    if known_routes is not None:
        unknown = set(weights) - set(known_routes)
        if unknown:
            raise ValueError("route weights reference unknown dataset routes: " + ", ".join(sorted(unknown)))
    return weights


@dataclass(frozen=True)
class TrainingConfig:
    source_path: Path
    strategy_version: str
    models: Mapping[str, Any]
    data: Mapping[str, Any]
    imitation: Mapping[str, Any]
    optimizer: Mapping[str, Any]
    runtime: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], source_path: Path,
                     *, allow_epoch_override: bool = False) -> "TrainingConfig":
        raw = _exact(payload, {"schema_version", "strategy_version", "model", "profiles",
                              "data", "imitation", "optimizer", "runtime"},
                     "training.yaml")
        if raw["schema_version"] != "onsite_training_v1":
            raise ValueError("unsupported training config schema")
        if raw["strategy_version"] != "cached_planning_regression_v1":
            raise ValueError("unsupported training strategy")
        models = raw["model"]
        if not isinstance(models, Mapping) or not models:
            raise ValueError("training.model must be nonempty")
        for name, model in models.items():
            optional = {key for key in ("training_scope", "dropout_mode") if key in model}
            _exact(model, {"native_config", "trainable_prefix"} | optional, "training.model." + name)
            if not all(isinstance(v, str) and v.strip() for v in model.values()):
                raise ValueError("native configuration and trainable prefix must be explicit")
            scope = model.get("training_scope", "regression")
            if scope not in ("regression", "planning_tail"):
                raise ValueError("unknown native training scope")
            expected = "planning_head.reg_branch" if scope == "regression" else "planning_head"
            if model["trainable_prefix"] != expected:
                raise ValueError("native training scope and trainable prefix disagree")
            if model.get("dropout_mode", "eval") != "eval":
                raise ValueError("cached native training requires explicit eval dropout semantics")
        profiles = _exact(raw["profiles"], {"validation", "stage1"}, "training.profiles")
        for name, profile in profiles.items():
            _exact(profile, {"strategies", "max_steps", "allow_synthetic_gate"}, "training.profiles." + name)
            if profile["strategies"] != ["default"] or not isinstance(profile["allow_synthetic_gate"], bool):
                raise ValueError("invalid stage training profile")
            _positive(profile["max_steps"], "max_steps", integer=True)

        # New configs enumerate all source roles admitted to a mixed round. A
        # legacy single-authority mapping remains readable and is normalized.
        data_payload = raw["data"]
        data_keys = set(data_payload) if isinstance(data_payload, Mapping) else set()
        common_keys = {"source", "target_interval_seconds", "target_steps", "capture_interval_seconds"}
        accepted_key = "accepted_control_authorities"
        legacy_key = "control_authority"
        if data_keys == common_keys | {accepted_key}:
            data = dict(data_payload)
            authorities = data[accepted_key]
        elif data_keys == common_keys | {legacy_key}:
            data = dict(data_payload)
            authority = data.pop(legacy_key)
            authorities = [authority]
            data[accepted_key] = list(authorities)
        else:
            raise ValueError("training.data requires source, accepted_control_authorities, and target timing")
        if data["source"] != "b":
            raise ValueError("training requires B source data")
        if (not isinstance(authorities, (list, tuple)) or not authorities
                or len(authorities) != len(set(authorities))
                or any(authority not in _ALLOWED_AUTHORITIES for authority in authorities)):
            raise ValueError("training.data.accepted_control_authorities is invalid")
        data[accepted_key] = list(authorities)
        for key in ("target_interval_seconds", "capture_interval_seconds", "target_steps"):
            _positive(data[key], key, integer=key == "target_steps")

        imitation_payload = raw["imitation"]
        imitation_keys = {"min_epochs", "max_epochs", "learning_rate"}
        # Old fixed-budget config snapshots remain readable as equal weighting.
        expected_keys = imitation_keys | ({"route_weights"} if isinstance(imitation_payload, Mapping)
                                         and "route_weights" in imitation_payload else set())
        imitation = dict(_exact(imitation_payload, expected_keys, "training.imitation"))
        imitation["route_weights"] = validate_route_weights(imitation.get("route_weights", {}))
        for key in imitation_keys:
            _positive(imitation[key], "imitation." + key, integer=key in {"min_epochs", "max_epochs"})
        if imitation["min_epochs"] != imitation["max_epochs"]:
            raise ValueError("regression-only training requires a fixed epoch budget")
        if not allow_epoch_override and imitation["min_epochs"] != 200:
            raise ValueError("regression-only training requires exactly 200 imitation epochs")

        optimizer = _exact(raw["optimizer"], {"batch_size", "weight_decay", "betas", "eps",
                                              "gradient_clip_norm", "m0_anchor_weight", "m0_output_distill_weight"},
                           "training.optimizer")
        for key in ("batch_size", "eps", "gradient_clip_norm"):
            _positive(optimizer[key], key, integer=key == "batch_size")
        decay = optimizer["weight_decay"]
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay) or decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        anchor_weight = optimizer["m0_anchor_weight"]
        if (isinstance(anchor_weight, bool) or not isinstance(anchor_weight, (int, float))
                or not math.isfinite(anchor_weight) or anchor_weight < 0):
            raise ValueError("m0_anchor_weight must be finite and nonnegative")
        output_distill_weight = optimizer["m0_output_distill_weight"]
        if (isinstance(output_distill_weight, bool)
                or not isinstance(output_distill_weight, (int, float))
                or not math.isfinite(output_distill_weight) or output_distill_weight < 0):
            raise ValueError("m0_output_distill_weight must be finite and nonnegative")
        betas = optimizer["betas"]
        if (not isinstance(betas, list) or len(betas) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or not 0 <= v < 1 for v in betas)):
            raise ValueError("optimizer.betas must contain two values in [0,1)")
        runtime = _exact(raw["runtime"], {"device", "cpu_threads"}, "training.runtime")
        if not isinstance(runtime["device"], str) or not runtime["device"]:
            raise ValueError("runtime.device must be explicit")
        _positive(runtime["cpu_threads"], "cpu_threads", integer=True)
        return cls(source_path, raw["strategy_version"], dict(models), data,
                   dict(imitation), dict(optimizer), dict(runtime))
