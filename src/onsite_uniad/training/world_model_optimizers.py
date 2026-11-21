"""Planning-tail optimizers for M2 World-on-Rails training.

All updates are at the complete six-point trajectory boundary.  The module
contains ordinary Teacher imitation for the M1 baseline and three policy
improvement choices for M2: AWR, CEM elite regression, and REINFORCE.  None of
these methods invokes the image/BEV encoder, a response model, or competition
score during training.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from src.onsite_common.runtime.world_on_rails import WorldOnRailsTrainer


def native_increments_to_trajectory(value: Tensor) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[1] != 12:
        raise ValueError("reg_branch output must have shape [batch, 12]")
    return value.reshape(value.shape[0], 6, 2).cumsum(dim=1)


def _trajectory(value: Tensor, name: str) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 3 or tuple(value.shape[1:]) != (6, 2):
        raise ValueError(f"{name} must have shape [batch, 6, 2]")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return value


class CachedTeacherImitation:
    """M1 supervision retained for the comparison baseline."""

    @staticmethod
    def loss(predicted: Tensor, teacher: Tensor, mask: Tensor | None = None) -> Tensor:
        predicted = _trajectory(predicted, "predicted")
        teacher = _trajectory(teacher, "teacher")
        if predicted.shape != teacher.shape:
            raise ValueError("predicted and teacher shapes differ")
        value = torch.nn.functional.smooth_l1_loss(predicted, teacher, reduction="none")
        if mask is None:
            return value.mean()
        if tuple(mask.shape) != tuple(predicted.shape[:2]):
            raise ValueError("mask must have shape [batch, 6]")
        weight = mask.to(value.dtype).unsqueeze(-1)
        return (value * weight).sum() / (weight.sum().clamp_min(1.0) * 2.0)


__all__ = ["CachedTeacherImitation", "WorldOnRailsTrainer", "native_increments_to_trajectory"]
