"""Process-local FP32 boundary for MMCV's deformable-attention CUDA kernel."""
from __future__ import annotations

from typing import Any

_BOUNDARY_MARKER = "_onsite_fp32_boundary_v1"


def install_deformable_attention_fp32_boundary() -> None:
    """Cast floating inputs only; retain integer indices and native dispatch."""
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
        casted = tuple(item.float() if torch.is_floating_point(item) else item
                       for item in floating)
        with torch.autocast(device_type=value.device.type, enabled=False):
            return original_forward(ctx, casted[0], value_spatial_shapes,
                                    value_level_start_index, casted[1], casted[2],
                                    im2col_step)

    function.forward = staticmethod(fp32_forward)
    setattr(function, _BOUNDARY_MARKER, True)
