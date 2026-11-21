"""Safe mixed-precision boundaries for the UniAD closed-loop runner."""
from __future__ import annotations

from typing import Any

_BOUNDARY_MARKER = "_onsite_fp32_boundary_v1"


def install_deformable_attention_fp32_boundary() -> None:
    """Keep MMCV's unsupported CUDA deformable-attention kernel in FP32.

    The outer runner may use CUDA FP16 autocast. The bundled MMCV CUDA
    extension only dispatches floating-point inputs through its FP32 kernel,
    so this narrow boundary casts only its floating tensors and disables
    autocast for that call. The patch is process-local and idempotent.
    """
    import torch
    from mmcv.ops import multi_scale_deform_attn as deformable_module

    function = deformable_module.MultiScaleDeformableAttnFunction
    if getattr(function, _BOUNDARY_MARKER, False):
        return

    original_forward = function.forward

    def fp32_forward(ctx: Any, value: Any, value_spatial_shapes: Any,
                     value_level_start_index: Any, sampling_locations: Any,
                     attention_weights: Any, im2col_step: Any) -> Any:
        floating = (value, sampling_locations, attention_weights)
        casted = tuple(
            item.float() if torch.is_floating_point(item) else item
            for item in floating
        )
        with torch.autocast(device_type=value.device.type, enabled=False):
            return original_forward(
                ctx,
                casted[0],
                value_spatial_shapes,
                value_level_start_index,
                casted[1],
                casted[2],
                im2col_step,
            )

    function.forward = staticmethod(fp32_forward)
    setattr(function, _BOUNDARY_MARKER, True)
