"""One small, source-bound cache at the native final planning norm2 input."""
from __future__ import annotations

import hashlib
import json
from typing import Mapping

import numpy as np
import torch

REG_PREFIX = "planning_head.reg_branch."
LAYER_PREFIX = "planning_head.attn_module.layers.2."
TAIL_FEATURE = "planning_pre_norm2_256"
BOUNDARY = LAYER_PREFIX + "norm2.input"
REGRESSION_KEYS = frozenset(REG_PREFIX + name for name in (
    "0.weight", "0.bias", "2.weight", "2.bias"))
TAIL_KEYS = REGRESSION_KEYS | frozenset(LAYER_PREFIX + module + "." + name
    for module in ("norm2", "linear1", "linear2", "norm3")
    for name in ("weight", "bias"))
CACHE_SCHEMA = "uniad_planning_tail_cache_v1"


def frozen_prefix_sha256(state: Mapping) -> str:
    """Bind every native parameter/buffer before the 12-tensor boundary."""
    digest = hashlib.sha256()
    for key in sorted(set(state) - TAIL_KEYS):
        value = state[key].detach().cpu().contiguous().numpy()
        digest.update(json.dumps([key, value.dtype.str, list(value.shape)],
                                 separators=(",", ":")).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def validate_boundary_vector(value, dtype: str):
    if dtype not in ("float32", "float16"):
        raise ValueError("unsupported native planning boundary dtype")
    array = np.asarray(value, dtype=np.dtype(dtype))
    if array.shape != (256,) or not np.isfinite(array).all():
        raise ValueError("native pre-norm2 cache must be a finite 256-vector")
    return array


class PlanningFeatureCapture:
    """Pre/post hooks share one exact native forward; no extra model call."""

    def __init__(self, source: Mapping):
        self.source = dict(source)
        self.begin_frame()

    def begin_frame(self):
        self.vector = None
        self.attention = None
        self.dtype = None

    def capture_norm2(self, module, inputs):
        if self.vector is not None:
            raise RuntimeError("duplicate final norm2 input in one captured forward")
        value = inputs[0]
        if (not torch.is_tensor(value) or tuple(value.shape) != (1, 1, 256)
                or value.dtype not in (torch.float16, torch.float32)
                or not torch.isfinite(value).all()):
            raise RuntimeError("invalid native final norm2 input")
        self.dtype = str(value.dtype).split(".")[-1]
        self.vector = value.detach().cpu()[0, 0].tolist()

    def capture_attention(self, module, inputs, output):
        if self.vector is None or self.attention is not None:
            raise RuntimeError("planning cache hooks are missing or duplicate in one forward")
        if tuple(output.shape) != (1, 1, 256) or not torch.isfinite(output).all():
            raise RuntimeError("invalid native planning attention output")
        self.attention = output.detach().float().cpu()[0, 0].tolist()

    def payload(self, *, step: int, world_frame: int, elapsed_seconds: float):
        if self.vector is None or self.attention is None:
            raise RuntimeError("planning cache lacks same-forward pre/post hooks")
        return {
            TAIL_FEATURE: self.vector,
            "planning_attn_256": self.attention,
            "planning_tail_source": dict(
                self.source, schema_version=CACHE_SCHEMA, boundary=BOUNDARY,
                dtype=self.dtype, shape=[1, 1, 256], agent_step=int(step),
                world_frame=int(world_frame), elapsed_seconds=float(elapsed_seconds),
                forward_source="native_online_same_forward_pre_hook"),
        }
