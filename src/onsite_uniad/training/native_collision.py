"""Preserve Bench2Drive CollisionLoss values while restoring its gradient path.

The pinned upstream ``to_corners`` constructs tensors from tensor inputs with
``torch.tensor(...)``. That detaches predicted x/y from all collision losses.
Only the corner constructor is replaced; the upstream overlap, weights, future
boxes and forward method remain authoritative.
"""
from __future__ import annotations

from types import MethodType
from typing import Any


def _differentiable_corners(self: Any, bbox: Any) -> Any:
    import torch

    x, y, width, length, theta = bbox
    corners = x.new_tensor(((width / 2, -length / 2),
                            (width / 2, length / 2),
                            (-width / 2, length / 2),
                            (-width / 2, -length / 2)))
    rotation = torch.stack((torch.stack((torch.cos(theta), torch.sin(theta))),
                            torch.stack((-torch.sin(theta), torch.cos(theta)))))
    center = torch.stack((x, y))[:, None]
    return (rotation @ corners.T + center).T


def enable_differentiable_native_collision(planning_head: Any) -> None:
    """Repair only the pinned upstream CollisionLoss corner gradient."""
    losses = getattr(planning_head, "loss_collision", None)
    if losses is None or len(losses) != 3:
        raise RuntimeError("native planning head lacks the three configured collision losses")
    for loss in losses:
        if type(loss).__name__ != "CollisionLoss" or not hasattr(loss, "to_corners"):
            raise RuntimeError("unexpected native planning collision implementation")
        loss.to_corners = MethodType(_differentiable_corners, loss)
