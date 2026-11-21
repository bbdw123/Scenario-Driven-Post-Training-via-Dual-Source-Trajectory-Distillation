"""Validated in-memory data shared by cached takeover trainers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class EpisodeSamples:
    features: np.ndarray
    targets: np.ndarray
    masks: np.ndarray
    frames: np.ndarray
    times: np.ndarray
    clips: Sequence[str]
    provenance: Mapping[str, Any]
    ego_speed_mps: np.ndarray
    # ``teacher_takeover`` rows use the executed Teacher command as their
    # imitation target. ``m0_anchor`` rows use the native M0 plan as a
    # retention target and must never be interpreted as Teacher supervision.
    sample_role: str = "teacher_takeover"
    anchor_targets: Optional[np.ndarray] = None
    anchor_mask: Optional[np.ndarray] = None
    boundary_features: Optional[np.ndarray] = None


@dataclass(frozen=True)
class TrainingData:
    features: np.ndarray
    targets: np.ndarray
    masks: np.ndarray
    current_mask: np.ndarray
    # Explicitly separate M0 retention rows from Teacher imitation rows.
    # Optional defaults keep old prepared datasets and focused unit fixtures
    # readable; new manifests always persist these arrays.
    anchor_targets: Optional[np.ndarray] = None
    anchor_mask: Optional[np.ndarray] = None
    sample_roles: Optional[np.ndarray] = None

    # Loaded in exact array order through the hash-bound index episode join.
    # Legacy in-memory fixtures can omit routes only for equal weighting.
    route_ids: Optional[np.ndarray] = None
    boundary_features: Optional[np.ndarray] = None

    def validate(self) -> None:
        n = len(self.features)
        if (not n or self.features.ndim != 2 or self.targets.ndim != 3
                or self.targets.shape[0] != n or self.targets.shape[2] != 2
                or self.masks.shape != self.targets.shape[:2]):
            raise ValueError("invalid cached dataset shapes")
        if self.masks.dtype != np.bool_:
            raise ValueError("training masks must be boolean")
        if (self.current_mask.shape != (n,) or self.current_mask.dtype != np.bool_
                or not self.current_mask.any()):
            raise ValueError("current round must contain training samples")
        if self.anchor_targets is not None:
            if self.anchor_targets.shape != self.targets.shape:
                raise ValueError("anchor target shape does not match trajectory targets")
            if not np.isfinite(self.anchor_targets).all():
                raise ValueError("nonfinite M0 anchor targets")
        if self.anchor_mask is not None:
            if self.anchor_mask.shape != (n,) or self.anchor_mask.dtype != np.bool_:
                raise ValueError("anchor mask must be boolean per sample")
            if self.anchor_targets is None and self.anchor_mask.any():
                raise ValueError("anchor rows require explicit M0 targets")
        if self.sample_roles is not None:
            if self.sample_roles.shape != (n,):
                raise ValueError("sample roles must contain one role per sample")
            roles = {str(role) for role in self.sample_roles.tolist()}
            if not roles.issubset({"teacher_takeover", "m0_anchor"}):
                raise ValueError("unknown post-training sample role")
            if self.anchor_mask is not None:
                expected = self.sample_roles == "m0_anchor"
                if not np.array_equal(expected, self.anchor_mask):
                    raise ValueError("sample role and anchor mask disagree")
        if self.route_ids is not None:
            if (self.route_ids.shape != (n,) or self.route_ids.dtype.kind not in ("U", "S")
                    or any(not isinstance(route, str) or not route or route != route.strip()
                           for route in self.route_ids.tolist())):
                raise ValueError("route IDs must contain one explicit string per sample")
        if self.boundary_features is not None:
            if (self.boundary_features.shape != self.features.shape
                    or self.boundary_features.dtype not in (np.dtype("float32"), np.dtype("float16"))
                    or not np.isfinite(self.boundary_features).all()):
                raise ValueError("invalid or nonfinite native boundary features")
        if not self.masks.any(axis=1).all():
            raise ValueError("every sample needs a command target")
        for value in (self.features, self.targets):
            if not np.isfinite(value).all():
                raise ValueError("nonfinite cached training data")
