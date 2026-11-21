#!/usr/bin/env python3
"""Run the smallest truthful native UniAD planning-loss gradient smoke.

The complete track/motion/occupancy sample needs the B2D sensor and map
payloads.  This smoke still uses the official UniAD checkpoint and the native
``PlanningHeadSingleMode``; it exercises its forward, planning losses, and
backward path without fabricating a replacement model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def run(repo: Path, checkpoint: Path, config: Path, device: str) -> dict:
    import torch

    sys.path[:0] = [str(repo / "third_party/upstream/Bench2DriveZoo"), str(repo / "third_party/upstream/Bench2DriveZoo" / "adzoo"), str(repo)]
    from mmcv.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
    from src.onsite_uniad.native.model import build_model

    started = time.time()
    model = build_model(str(config), checkpoint=str(checkpoint), device=device)
    model.train()
    head = model.planning_head
    dev = torch.device(device)
    embed = 256
    bev = torch.randn((head.bev_h * head.bev_w, 1, embed), device=dev, requires_grad=True)
    pos = torch.randn((1, embed, head.bev_h, head.bev_w), device=dev, requires_grad=True)
    traj_q = torch.randn((1, 1, 6, embed), device=dev, requires_grad=True)
    track_q = torch.randn((1, embed), device=dev, requires_grad=True)
    outputs = {"sdc_traj_query": traj_q, "sdc_track_query": track_q, "bev_pos": pos}
    target = torch.zeros((1, 1, head.planning_steps, 3), device=dev)
    mask = torch.ones_like(target, dtype=torch.bool)
    empty = LiDARInstance3DBoxes(torch.zeros((0, 9), device=dev), box_dim=9)
    future = [empty for _ in range(head.planning_steps + 1)]
    result = head.forward_train(bev, outputs, target, mask, torch.tensor([0], device=dev), [future])
    losses = result["losses"]
    total = sum(losses.values())
    total.backward()
    gradient_l1 = sum(float(p.grad.detach().abs().sum()) for p in head.parameters() if p.grad is not None)
    return {
        "status": "PASS",
        "scope": "native_planning_head_forward_loss_backward",
        "losses": {k: float(v.detach().cpu()) for k, v in losses.items()},
        "total_loss": float(total.detach().cpu()),
        "gradient_l1": gradient_l1,
        "elapsed_seconds": time.time() - started,
        "device": device,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "limitations": ["full track/motion/occupancy forward requires B2D sensor and map/info payloads"],
    }


def main() -> int:
    root = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=root)
    parser.add_argument("--checkpoint", type=Path,
                        help="optional explicit checkpoint selected for this run")
    parser.add_argument("--device",
                        help="optional runtime device override; default is training.yaml")
    parser.add_argument("--output", type=Path, required=True,
                        help="explicit project-scoped run/report JSON path")
    args = parser.parse_args()
    try:
        args.output.resolve().relative_to(root.resolve())
    except ValueError:
        parser.error("--output must stay inside the project root")
    from src.onsite_common.configuration import ProjectConfig
    project = ProjectConfig.load(root)
    native_config = root / project.training.models[project.default_model]["native_config"]
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else project.official_checkpoint(project.default_model)
    device = args.device or project.training.runtime["device"]
    result = run(args.repo, checkpoint, native_config, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
