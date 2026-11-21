"""A contract-preserving UniAD image-backbone/FPN wrapper.

The wrapper intentionally receives the already-built upstream modules.  It does
not own checkpoint loading or alter the model graph; this keeps TensorRT
experiments isolated from the frozen production variants.
"""

from typing import List, Optional

import torch
from torch import Tensor, nn


class UniADImageEncoder(nn.Module):
    """Run UniAD's image backbone and neck with the original tensor contract."""

    def __init__(self, backbone: nn.Module, neck: Optional[nn.Module] = None,
                 grid_mask: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.grid_mask = grid_mask

    def forward(self, images: Tensor) -> List[Tensor]:
        """Return feature levels shaped ``(B, N, C, H, W)``.

        ``images`` must be the same six-camera, normalized tensor passed to
        ``UniADTrack.extract_img_feat``: ``(B, N, C, H, W)``.  No resize,
        normalization, camera reduction, or dtype conversion is performed.
        """
        if images.ndim != 5:
            raise ValueError("images must have shape (B, N, C, H, W)")
        batch, cameras, channels, height, width = images.shape
        flat = images.reshape(batch * cameras, channels, height, width)
        if self.grid_mask is not None:
            flat = self.grid_mask(flat)
        features = self.backbone(flat)
        if isinstance(features, dict):
            features = list(features.values())
        if self.neck is not None:
            features = self.neck(features)
        return [feature.reshape(batch, cameras, feature.shape[1],
                                feature.shape[2], feature.shape[3])
                for feature in features]
