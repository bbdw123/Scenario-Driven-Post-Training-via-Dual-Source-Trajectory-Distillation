"""Seed one official evaluator process before executing its existing entrypoint."""
from __future__ import annotations

import argparse
import json
import importlib.util
import os
import runpy
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.onsite_common.experiments.seeds import read_seed_manifest, seed_runtime


def _apply_scenario_runner_rng(manifest: dict) -> dict:
    """Bind ScenarioRunner's shared RNG to the run's scenario seed.

    ScenarioRunner exposes the RNG only through CarlaDataProvider and the
    vendored version has no public setter. Keep the bridge in this project
    entrypoint so the official source stays untouched, and fail closed if the
    expected provider contract changes.
    """
    try:
        import numpy as np
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "ScenarioRunner CarlaDataProvider is unavailable before evaluator start"
        ) from exc

    seed = int(manifest["scenario_seed"])
    if not all(hasattr(CarlaDataProvider, name) for name in ("_random_seed", "_rng")):
        raise RuntimeError("ScenarioRunner CarlaDataProvider RNG contract changed")
    CarlaDataProvider._random_seed = seed
    CarlaDataProvider._rng = np.random.RandomState(seed)
    actual = CarlaDataProvider.get_random_seed()
    if not isinstance(actual, np.random.RandomState):
        raise RuntimeError("ScenarioRunner CarlaDataProvider RNG was not installed")
    return {
        "status": "applied",
        "provider": "srunner.scenariomanager.carla_data_provider.CarlaDataProvider",
        "algorithm": "numpy.RandomState",
        "seed": seed,
        "bridge": "project_seeded_entrypoint",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--applied-output", type=Path, required=True)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if any(key in os.environ for key in (
            "ONSITE_SCENARIO_CONTROL_PROFILE", "ONSITE_SCENARIO_CONTROL_BINDING")):
        raise ValueError("retired scenario control environment is forbidden")
    manifest = read_seed_manifest(args.manifest)
    if not args.script.is_file():
        raise FileNotFoundError(args.script)
    overlay_application = {"status": "official_package_no_overlay", "route_scenario_origin": None}
    overlay_env = os.environ.get("ONSITE_LEADERBOARD_OVERLAY")
    if overlay_env:
        overlay = Path(overlay_env).resolve()
        expected = overlay / "leaderboard/scenarios/route_scenario.py"
        if not expected.is_file():
            raise FileNotFoundError("registered leaderboard overlay missing: {}".format(expected))
        sys.path.insert(0, str(overlay))
        selected = importlib.util.find_spec("leaderboard.scenarios.route_scenario")
        if selected is None or Path(str(selected.origin)).resolve() != expected:
            raise RuntimeError("evaluator did not bind the registered leaderboard overlay")
        overlay_application = {"status": "registered_overlay_bound",
                               "route_scenario_origin": str(expected)}
    if os.environ.get("PYTHONHASHSEED") != str(manifest["environment_seed"]):
        raise RuntimeError("PYTHONHASHSEED was not applied before interpreter startup")
    actual = seed_runtime(manifest)
    scenario_runner_rng = _apply_scenario_runner_rng(manifest)
    teacher_bridge = None
    drive_mode = os.environ.get("ONSITE_DRIVE_MODE")
    if drive_mode in ("teacher", "shadow"):
        from src.onsite_common.teacher.versions import (
            load_entrypoint, resolve_teacher,
        )
        version_key = ("ONSITE_TEACHER_VERSION" if drive_mode == "teacher"
                       else "ONSITE_TEACHER_SHADOW_VERSION")
        version = os.environ.get(version_key)
        if not version:
            raise RuntimeError("{} is required for {} drive mode".format(
                version_key, drive_mode))
        project_root = Path(os.environ["ONSITE_PROJECT_ROOT"]).resolve()
        teacher_spec = resolve_teacher(version, root=project_root)
        if teacher_spec.scenario_bridge_entrypoint:
            # Install the verified Garage scenario registry before the official
            # evaluator imports its bare scenario modules. Shadow runs use the
            # same bridge as standalone Teacher runs; this keeps both provider
            # references in one process and avoids late alias reconciliation.
            teacher_bridge = load_entrypoint(teacher_spec.scenario_bridge_entrypoint)(root=project_root)
        else:
            teacher_bridge = {"status": "not_required_by_registered_controller"}
    project_root = (Path(os.environ["ONSITE_PROJECT_ROOT"])
                    if os.environ.get("ONSITE_PROJECT_ROOT") else None)
    route_inputs = None
    if drive_mode in ("uniad", "teacher", "shadow"):
        from src.onsite_common.runtime.route_input import validate_selected_route
        forwarded_routes = [value.split("=", 1)[1] for value in args.script_args
                            if value.startswith("--routes=")]
        if len(forwarded_routes) != 1:
            raise ValueError("evaluator must receive exactly one selected route XML")
        route_inputs = (Path(forwarded_routes[0]), Path(os.environ["ONSITE_ROUTE_XML"]),
                        str(manifest["route_id"]))
        validate_selected_route(*route_inputs, root=project_root)
    import torch
    payload = {
        "schema_version": "applied_seeds_v1",
        "seed_manifest": str(args.manifest.resolve()),
        "python_hash_seed": int(manifest["environment_seed"]),
        "process_rng": actual,
        "scenario_runner_rng_application": scenario_runner_rng,
        "traffic_manager_seed": int(manifest["traffic_manager_seed"]),
        "traffic_manager_application": "passed_to_official_leaderboard_cli",
        "weather_randomization_seed_application": "not_applied_fixed_route_xml_weather",
        "teacher_scenario_bridge": teacher_bridge,
        "teacher_candidate_seed_application": (
            "pending_shadow_setup_record" if os.environ.get("ONSITE_TEACHER_SHADOW_MODE") == "observe"
            else "not_applied_shadow_off"),
        "leaderboard_overlay_application": overlay_application,
        "torch_determinism": {
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
    }
    args.applied_output.parent.mkdir(parents=True, exist_ok=True)
    with args.applied_output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    forwarded = list(args.script_args)
    if forwarded and forwarded[0] == "--":
        forwarded.pop(0)
    sys.argv = [str(args.script), *forwarded]
    try:
        runpy.run_path(str(args.script), run_name="__main__")
    finally:
        if route_inputs is not None:
            validate_selected_route(*route_inputs, root=project_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
