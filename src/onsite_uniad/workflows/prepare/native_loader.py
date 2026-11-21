"""Check native UniAD interfaces or a recorded official supervision episode.

--supervision-episode selects a read-only CPU target audit (no model/backward).

The fixture uses synthetic camera pixels and map contents. This verifies the
native data/model interface only; it never produces a training candidate.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
FIXTURE_RELATIVE = Path("data/fixtures/native_safe")


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def fixture_paths(root: Path) -> dict[str, Path]:
    fixture = root / FIXTURE_RELATIVE
    paths = {
        "data_root": fixture / "data",
        "annotation": fixture / "infos/b2d_infos_repair_tiny.pkl",
        "map_info": fixture / "infos/b2d_map_infos.pkl",
    }
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError("native fixture {} is missing: {}".format(name, path))
    return paths


def _move_to_device(value: Any, device: str, torch: Any,
                    container_type: type) -> Any:
    if isinstance(value, container_type):
        return (value.data if value.cpu_only else
                _move_to_device(value.data, device, torch, container_type))
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, list):
        return [_move_to_device(item, device, torch, container_type) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device, torch, container_type)
                     for item in value)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device, torch, container_type)
                for key, item in value.items()}
    return value


def run(root: Path, device: str) -> dict[str, Any]:
    zoo = root / "third_party/upstream/Bench2DriveZoo"
    config_path = zoo / "adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py"
    checkpoint = root / "weights/models/uniad/official/uniad_base_b2d.pth"
    for path in (config_path, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    fixture = fixture_paths(root)
    sys.path[:0] = [str(zoo), str(zoo / "adzoo"), str(root)]
    with _working_directory(zoo):

        import torch
        from mmcv import Config
        from mmcv.datasets import build_dataset
        from mmcv.datasets.builder import build_dataloader
        from mmcv.parallel import DataContainer
        from src.onsite_uniad.native.model import build_model

        config = Config.fromfile(str(config_path))
        dataset_config = config.data.train.copy()
        dataset_config.data_root = str(fixture["data_root"])
        dataset_config.ann_file = str(fixture["annotation"])
        dataset_config.map_root = str(fixture["data_root"])
        dataset_config.map_file = str(fixture["map_info"])
        dataset_config.pipeline = config.train_pipeline
        dataset = build_dataset(dataset_config)
        loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                                  num_gpus=1, dist=False, shuffle=False)
        batch = _move_to_device(next(iter(loader)), device, torch, DataContainer)

        started = time.time()
        model = build_model(str(config_path), checkpoint=str(checkpoint), device=device)
        model.train()
        output = model(batch, return_loss=True)
        loss = output["loss"]
        if not torch.isfinite(loss).all():
            raise ValueError("native forward produced nonfinite loss")
        loss.backward()
        gradient_l1 = sum(float(parameter.grad.detach().abs().sum())
                          for parameter in model.parameters()
                          if parameter.grad is not None)
        if not math.isfinite(gradient_l1) or gradient_l1 <= 0:
            raise ValueError("native backward produced zero or nonfinite gradient")
        return {
            "status": "PASS",
            "scope": "full_native_uniad_forward_loss_backward_safe_sample",
            "loss": float(loss.detach().cpu()),
            "gradient_l1": gradient_l1,
            "elapsed_seconds": time.time() - started,
            "sample": str(fixture["annotation"]),
            "training_candidate_eligible": False,
            "limitations": [
                "Camera pixels are synthetic 32x32 images resized by the official pipeline.",
                "The map payload is an empty synthetic map for interface validation.",
            ],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--supervision-episode", type=Path,
                        help="read-only official tracking/motion target audit; no model or backward")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if args.supervision_episode is not None:
        sys.path[:0] = [str(args.root.resolve() / "third_party/upstream/Bench2DriveZoo")]
        from src.onsite_uniad.native.recorded_supervision import audit_recorded_episode
        result = audit_recorded_episode(args.root, args.supervision_episode)
    else:
        result = run(args.root.resolve(), args.device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
