"""Replay native planning modules after the immutable small-cache boundary."""
from __future__ import annotations

import copy

import torch
from torch import nn

from src.onsite_uniad.collection.planning_features import (
    BOUNDARY, LAYER_PREFIX, REG_PREFIX, REGRESSION_KEYS, TAIL_KEYS)


def build_native_head(native_config, state):
    from mmcv import Config
    from mmcv.models.builder import build_head
    native = Config.fromfile(str(native_config))
    cfg = native.model.planning_head
    if cfg["planning_steps"] != 6 or cfg["embed_dims"] != 256:
        raise ValueError("unsupported native planning dimensions")
    head = build_head(cfg)
    expected = {key[len("planning_head."):]: value for key, value in state.items()
                if key.startswith("planning_head.")}
    head.load_state_dict(expected, strict=True)
    if len(head.attn_module.layers) != 3 or head.attn_module.norm is not None:
        raise ValueError("unsupported native planning decoder boundary")
    layer = head.attn_module.layers[2]
    if layer.norm_first or layer.activation is not torch.nn.functional.relu:
        raise ValueError("planning tail requires native post-norm ReLU decoder")
    return head


class NativePlanningTail(nn.Module):
    """Original LayerNorm/FFN/residual/regression modules, dropout in eval mode.

    This cached training object is never installed into the online model.
    It returns native increments; the shared trainer performs the original
    six-point cumsum for both scopes. Eval mode preserves gradients while
    matching the frozen eval-prefix semantics and the default four-tensor fit.
    """

    training_scope = "planning_tail"
    cache_boundary = BOUNDARY
    dropout_mode = "eval"

    def __init__(self, head):
        super().__init__()
        layer = head.attn_module.layers[2]
        for name in ("norm2", "linear1", "dropout", "linear2", "dropout3", "norm3"):
            setattr(self, name, copy.deepcopy(getattr(layer, name)))
        self.activation = layer.activation
        self.reg_branch = copy.deepcopy(head.reg_branch)
        self.eval()
        if set(self.native_state()) != TAIL_KEYS:
            raise ValueError("native planning tail parameter whitelist differs")

    def forward(self, value):
        if value.ndim != 2 or value.shape[1] != 256:
            raise ValueError("planning tail input must be batch x 256")
        x = self.norm2(value.unsqueeze(0))
        # Exact TransformerDecoderLayer._ff_block order and the same x bypass.
        ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
        y = self.norm3(x + self.dropout3(ff))
        return self.reg_branch(y).squeeze(0)

    def native_state(self):
        return {self.native_key(key): value for key, value in self.state_dict().items()}

    @staticmethod
    def native_key(key):
        if key.startswith("reg_branch."):
            return REG_PREFIX + key[len("reg_branch."):]
        return LAYER_PREFIX + key


def scope_keys(scope):
    if scope == "regression":
        return REGRESSION_KEYS
    if scope == "planning_tail":
        return TAIL_KEYS
    raise ValueError("unknown native training scope: " + str(scope))
