"""Native UniAD training adapter.

This module is deliberately thin: it delegates construction and losses to the
Bench2DriveZoo/MMDetection stack and never silently substitutes a toy model.
"""
from __future__ import annotations
import hashlib, importlib, json, sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


def _torch():
    try:
        import torch
        return torch
    except Exception as exc:
        raise RuntimeError("PyTorch is required for native UniAD training") from exc


def build_model(config: Any, *, checkpoint: Optional[str] = None, device: str = "cuda") -> Any:
    """Build model from an MMCV config or a project factory.

    ``config`` may be a config filename, config object, or mapping containing
    ``model``.  No fallback architecture is created when imports fail.
    """
    torch = _torch()
    target_device = torch.device(device)
    if target_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        # Bench2DriveZoo's legacy GridMask uses Tensor.cuda() without an
        # index.  Select the requested device once so that legacy operations
        # and the model stay on the same GPU during native forward.
        torch.cuda.set_device(target_device)
    try:
        from mmcv import Config
        # Bench2DriveZoo carries its own mmcv model registry.  It is not the
        # separately packaged mmdet stack; importing mmdet here would select a
        # different registry (or silently use an incompatible installation).
        from mmcv.models import build_model as native_build_model
    except Exception as exc:
        raise RuntimeError("Bench2DriveZoo custom MMCV model stack unavailable") from exc
    cfg = Config.fromfile(str(config)) if isinstance(config, (str, Path)) else config
    model_cfg = cfg.get("model", cfg) if hasattr(cfg, "get") else cfg.model
    model = native_build_model(model_cfg, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    if checkpoint:
        load_checkpoint(model, checkpoint, map_location="cpu")
    model.to(target_device); return model


def load_checkpoint(model: Any, checkpoint: str, *, map_location: str = "cpu") -> Mapping[str, Any]:
    path = Path(checkpoint)
    if not path.is_file(): raise FileNotFoundError(path)
    try:
        from mmcv.utils.checkpoint import load_checkpoint as mmcv_load
        return mmcv_load(model, str(path), map_location=map_location)
    except Exception as exc:
        raise RuntimeError("native checkpoint loading failed") from exc


def set_trainable_scope(model: Any, scope: Mapping[str, Any]) -> list[str]:
    """Freeze all parameters then enable explicitly named prefixes."""
    prefixes = tuple(scope.get("trainable_prefixes", scope.get("include", ())))
    if not prefixes: raise ValueError("trainable scope must declare trainable_prefixes")
    excluded = tuple(scope.get("frozen_prefixes", scope.get("exclude", ())))
    enabled = []
    for name, param in model.named_parameters():
        param.requires_grad = any(name == p or name.startswith(p + ".") for p in prefixes) and not any(name == p or name.startswith(p + ".") for p in excluded)
        if param.requires_grad: enabled.append(name)
    if not enabled: raise RuntimeError("trainable scope enabled zero parameters")
    return enabled


def build_optimizer(model: Any, cfg: Mapping[str, Any]) -> Any:
    torch = _torch(); params = [p for p in model.parameters() if p.requires_grad]
    if not params: raise RuntimeError("no trainable parameters")
    typ = str(cfg.get("type", "AdamW")); cls = getattr(torch.optim, typ, None)
    if cls is None: raise ValueError("unsupported torch optimizer: %s" % typ)
    kwargs = {k:v for k,v in cfg.items() if k != "type"}; return cls(params, **kwargs)


def train_step(model: Any, batch: Mapping[str, Any], optimizer: Any, *, loss_key: str = "loss") -> dict[str, float]:
    torch = _torch(); model.train(); optimizer.zero_grad(set_to_none=True)
    output = model(return_loss=True, **batch) if callable(model) else None
    if not isinstance(output, Mapping): raise RuntimeError("native model did not return a loss mapping")
    losses = {k:v for k,v in output.items() if "loss" in k and torch.is_tensor(v)}
    if not losses: raise RuntimeError("native model returned no differentiable loss")
    loss = losses[loss_key] if loss_key in losses else sum(losses.values())
    if not loss.requires_grad: raise RuntimeError("loss has no gradient")
    loss.backward(); optimizer.step()
    return {k: float(v.detach().cpu()) for k,v in losses.items()}


def save_checkpoint(model: Any, path: str, *, optimizer: Any = None, meta: Optional[Mapping[str, Any]] = None) -> str:
    torch = _torch(); out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), "meta": dict(meta or {})}
    if optimizer is not None: payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, str(out)); return hashlib.sha256(out.read_bytes()).hexdigest()
