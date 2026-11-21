"""Masked continuous trajectory losses for regression-only post-training."""
from __future__ import annotations

import torch


def masked_squared_error(prediction, target, mask):
    """Per-sample mean XY error over observed future points only."""
    if prediction.ndim != 3 or target.ndim != 3 or mask.ndim != 2:
        raise ValueError("trajectory prediction, target and mask ranks are invalid")
    if prediction.shape[:2] != target.shape[:2] or target.shape[:2] != mask.shape:
        raise ValueError("trajectory prediction, target and mask shapes are inconsistent")
    if not mask.any(dim=1).all():
        raise ValueError("sample has no supervised future")
    error = (prediction - target[..., :2]).square().sum(dim=-1)
    return (error * mask).sum(dim=1) / (2 * mask.sum(dim=1))


def weighted_mean(losses, weights):
    """Mean over selected role rows, preserving exact equal-weight reduction.

    Rescaling finite positive weights avoids overflow in their sum. Float64
    weights avoid losing a small but valid configured weight during transport.
    """
    if losses.ndim != 1 or weights.shape != losses.shape or not len(losses):
        raise ValueError("weighted loss needs matching nonempty per-sample vectors")
    if not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("sample weights must be finite and positive")
    if (weights == weights[0]).all():
        return losses.mean()
    scaled = weights / weights.max()
    return (losses * scaled).sum() / scaled.sum()
