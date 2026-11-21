"""Expose Garage Teacher scenario payloads to the unchanged official evaluator.

Five pinned Garage scenario modules differ from the corresponding competition
modules only by appended ``CarlaDataProvider.active_scenarios`` registrations.
The competition leaderboard imports scenario modules by bare filename. Loading
these five modules first preserves the official evaluator, route, criteria and
all other scenarios, while supplying the actual actor payloads PDM-Lite needs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[5]
BRIDGE_VERSION = "garage_teacher_scenarios_v4_v1"
_SCENARIOS: Dict[str, Tuple[str, str]] = {
    "construction_crash_vehicle": (
        "ae0a601a9d9a0a1eeded367f28091cfd6acb172db1f94d276bce49106914cad8",
        "3d0383f4cfa37492bdcaf285e3847cff5a1738fa2e2cc352d0f6f871f70784cc"),
    "invading_turn": (
        "f2a685089d3de66dad4579b97db634de95ad32a36f8e09ad0aad46d9a82d8fe3",
        "3b8519f07e20ec837e899bce1636bd62aedf0d9ca8f0113bc94c0fc7038cf4bb"),
    "route_obstacles": (
        "f42f03029c6d7b1965d25219d2fe745d772c8f327dcb5dd9bdac59692fb5ff28",
        "838933aaf73198956ad9ab560df7ff9c3954597de2b23eaf08b66c53996f7db4"),
    "vehicle_opens_door": (
        "13aa24ad01b853399cc943757f08569ad01474dc20d3d8d3efa0c641ce583ccb",
        "5e54a131e2440e52efb6c5219d7015bd484e87e9e11c13824d5208cab56ed6ee"),
    "yield_to_emergency_vehicle": (
        "8a4e3a9b9fbcb801a06c51f3f4de24febfe596b0b380a8c5f5d48ad739f83739",
        "f31c877d2f4b1daeb8faaad0fbb877a7fc0cb782b6bbd5be4060804544e0dd13"),
}


def _source_pair(root: Path, name: str, expected: Tuple[str, str]) -> Tuple[Path, Path]:
    official = (root / "third_party/official/competition/onsite-train-test-integration"
                / "scenario_runner/srunner/scenarios" / (name + ".py"))
    garage = (root / "third_party/carla_garage/Bench2Drive"
              / "scenario_runner/srunner/scenarios" / (name + ".py"))
    for path, digest in zip((official, garage), expected):
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Teacher scenario source changed: {}".format(path))
    official_lines = official.read_text(encoding="utf-8").splitlines(keepends=True)
    garage_lines = iter(garage.read_text(encoding="utf-8").splitlines(keepends=True))
    if any(not any(candidate == line for candidate in garage_lines) for line in official_lines):
        raise ValueError("Garage scenario is not an additive overlay of {}".format(name))
    return official, garage


def verify_sources(root: Path = ROOT) -> Dict[str, str]:
    """Fail on source drift before importing CARLA or starting a scenario."""
    verified = {}
    for name, expected in _SCENARIOS.items():
        _, garage = _source_pair(Path(root), name, expected)
        verified[name] = str(garage)
    return verified


def install(root: Path = ROOT) -> dict:
    """Preload the five additive scenario modules in one evaluator process."""
    sources = verify_sources(root)
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    if hasattr(CarlaDataProvider, "active_scenarios"):
        raise RuntimeError("scenario provider already defines active_scenarios; audit bridge")
    already_loaded = [name for name in sources if name in sys.modules]
    if already_loaded:
        raise RuntimeError("Teacher scenario modules imported before bridge: {}".format(
            already_loaded))
    CarlaDataProvider.active_scenarios = []
    CarlaDataProvider.onsite_teacher_bridge_version = BRIDGE_VERSION
    for name, filename in sources.items():
        spec = importlib.util.spec_from_file_location(name, filename)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load verified Garage scenario: {}".format(filename))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return {"version": BRIDGE_VERSION, "modules": sources}
