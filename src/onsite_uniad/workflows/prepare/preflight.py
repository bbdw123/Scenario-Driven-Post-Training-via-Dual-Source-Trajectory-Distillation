#!/usr/bin/env python3
"""Fail-closed Stage-1 preflight over the canonical five-file config bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_seed_manifest(project: Any, route_id: str, repeat: int = 0) -> dict[str, Any]:
    from src.onsite_common.experiments.seeds import build_seed_manifest
    return build_seed_manifest(project.project_seed, route_id, repeat)


def run(config_dir: Path, output: Path, route_id: str = "smoke_route",
        repeat: int = 0) -> dict[str, Any]:
    from src.onsite_common.configuration.profiles import get_stage_profile
    from src.onsite_common.configuration.project import ProjectConfig

    project = ProjectConfig.load(ROOT, config_dir)
    profile = get_stage_profile("stage1", project=project)
    config = profile.config
    seed = make_seed_manifest(project, route_id, repeat)
    checkpoint = project.official_checkpoint("uniad")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "seed_manifest.json").write_text(
        json.dumps(seed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checks = [
        ("config.exact_five_files", len(project.config_records()) == 5),
        ("config.bundle_sha256", len(project.bundle_sha256()) == 64),
        ("checkpoint_exists", checkpoint.is_file()),
        ("checkpoint_sha256", len(_sha256(checkpoint)) == 64),
        ("seed_manifest", all(seed.get(key) is not None for key in (
            "environment_seed", "scenario_seed", "traffic_manager_seed",
            "weather_randomization_seed"))),
        ("seed_repeat_consistency", seed == make_seed_manifest(project, route_id, repeat)),
        ("frozen_protocol", Path(str(project.training_config["frozen_protocol"])).name
         == "continual_posttraining_protocol_v1.yaml"),
        ("disk_free", shutil.disk_usage(out).free >= int(
            project.collection_storage["min_free_bytes"])),
        ("native_imports", _native_imports()),
        ("native_model_checkpoint_load", _native_model_checkpoint_load(profile, checkpoint)),
        ("native_forward_backward", _native_forward_backward(out)),
        ("native_loader_parity", _artifact_pass(out, "loader_parity.json")),
        ("replay_sd_execution", _artifact_pass(out, "replay_sd_execution.json")),
        ("teacher_contract", _teacher_contract(project)),
        ("replay_config", _replay_config(config)),
        ("selective_sd_config", _selective_sd_config(config)),
        ("output_permissions", os.access(out, os.W_OK)),
    ]
    result = {
        "pilot_id": "uniad_stage1",
        "config_sources": list(project.config_records()),
        "config_bundle_sha256": project.bundle_sha256(),
        "checks": {key: bool(value) for key, value in checks},
        "pass": all(value for _, value in checks),
        "seed_manifest": seed,
    }
    (out / "preflight.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# PRE-FLIGHT uniad_stage1", "", "Result: {}".format(
        "PASS" if result["pass"] else "FAIL"), ""]
    lines.extend("- [{}] {}".format("x" if value else " ", key)
                 for key, value in checks)
    (out / "PREFLIGHT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _native_imports() -> bool:
    try:
        import torch
        import mmcv
        return hasattr(torch, "Tensor") and hasattr(mmcv, "Config")
    except Exception:
        return False


def _native_model_checkpoint_load(profile: Any, checkpoint: Path) -> bool:
    if not checkpoint.is_file():
        return False
    try:
        sys.path.insert(0, str(ROOT / "third_party/upstream/Bench2DriveZoo"))
        sys.path.insert(0, str(ROOT / "third_party/upstream/Bench2DriveZoo/adzoo"))
        from src.onsite_uniad.native.model import build_model
        native = Path(str(profile.config["training"]["native_config"]))
        if not native.is_absolute():
            native = ROOT / native
        old = os.getcwd()
        os.chdir(str(ROOT / "third_party/upstream/Bench2DriveZoo"))
        try:
            build_model(str(native), checkpoint=str(checkpoint), device="cpu")
        finally:
            os.chdir(old)
        return True
    except Exception:
        return False


def _native_forward_backward(output: Path) -> bool:
    path = Path(output) / "full_native_forward_backward.json"
    if not path.is_file():
        path = Path(output) / "native_forward_backward.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        loss = payload.get("total_loss", payload.get("loss"))
        return (
            payload.get("status") == "PASS"
            and payload.get("scope") in (
                "native_planning_head_forward_loss_backward",
                "full_native_uniad_forward_loss_backward_safe_sample",
            )
            and loss is not None
            and float(loss) >= 0.0
            and float(payload.get("gradient_l1", 0.0)) > 0.0
        )
    except Exception:
        return False


def _artifact_pass(output: Path, name: str) -> bool:
    try:
        return json.loads((Path(output) / name).read_text(encoding="utf-8")).get(
            "status") == "PASS"
    except Exception:
        return False


def _teacher_contract(project: Any) -> bool:
    try:
        from src.onsite_common.teacher.versions import resolve_teacher
        spec = resolve_teacher(project.default_teacher, ROOT)
        return spec.control_agent_path.is_file() and spec.shadow_agent_path.is_file()
    except Exception:
        return False


def _replay_config(config: Mapping[str, Any]) -> bool:
    ratios = config.get("replay", {}).get("ratios", {})
    required = (
        "current_correction", "historical_correction_replay",
        "clean_behavior_replay", "counterfactual",
    )
    return (all(key in ratios and float(ratios[key]) >= 0 for key in required)
            and abs(sum(float(ratios[key]) for key in required) - 1.0) < 1e-6)


def _selective_sd_config(config: Mapping[str, Any]) -> bool:
    sd = config.get("self_distillation", {})
    strategies = config.get("strategies", {})
    return bool(sd.get("preservation_eligible_only")) and any(
        bool(profile.get("selective_distillation"))
        for version in strategies.values() if isinstance(version, Mapping)
        for profile in version.values() if isinstance(profile, Mapping)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="explicit project-scoped run/report directory")
    parser.add_argument("--route-id", default="smoke_route")
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    try:
        args.output.resolve().relative_to(ROOT.resolve())
    except ValueError:
        parser.error("--output must stay inside the project root")
    result = run(ROOT / "protocol/configs", args.output, args.route_id, args.repeat)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
