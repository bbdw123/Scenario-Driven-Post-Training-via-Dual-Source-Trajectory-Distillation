"""VAD backbone autocast, retaining FP32 FPN/temporal/planning and native PID."""
from __future__ import annotations

from functools import wraps

from src.onsite_common.runtime.mixed_precision import (
    install_deformable_attention_fp32_boundary,
)


def configure_precision(model, variant: str) -> None:
    """Do not cast weights or wrap the agent/Teacher/controller in autocast."""
    import torch

    if variant not in ("original_fp32", "optimized_tf32", "amp_mixed"):
        raise ValueError("unsupported VAD precision variant: {}".format(variant))
    previous = getattr(model, "_onsite_precision_variant", None)
    if previous is not None:
        if previous != variant:
            raise ValueError("VAD model precision is already configured: {}".format(previous))
        return
    fast = variant != "original_fp32"
    torch.backends.cuda.matmul.allow_tf32 = fast
    torch.backends.cudnn.allow_tf32 = fast
    torch.set_float32_matmul_precision("high" if fast else "highest")
    if variant == "amp_mixed":
        install_deformable_attention_fp32_boundary()
        original_backbone = model.img_backbone.forward

        @wraps(original_backbone)
        def mixed_backbone(*args, **kwargs):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                features = original_backbone(*args, **kwargs)
            # ResNet emits a tuple of stage features. Preserve its container;
            # native FPN, temporal cache, transformer and six-mode head stay FP32.
            return type(features)(feature.float() for feature in features)

        model.img_backbone.forward = mixed_backbone
    model._onsite_precision_variant = variant
