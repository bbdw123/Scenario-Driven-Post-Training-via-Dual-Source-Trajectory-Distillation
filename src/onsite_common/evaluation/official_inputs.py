"""Stage exact simulator artifacts for the unchanged official competition scorer.

CSV files are produced by the official UniAD trajectory wrapper. The leaderboard
produces result.json; this module copies its exact bytes under the filename the
official offline scorer requires. OpenDRIVE is copied from the loaded CARLA map
asset preserved in an immutable raw episode, or from the selected installed map
asset when the unmodified FP32 agent intentionally does not collect raw data.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from src.onsite_common.data_contract.raw.map_assets import (
    require_official_map_name, require_official_opendrive_pin, canonical_map_asset, require_route_map_asset,
)
from src.onsite_common.data_contract.raw.episode import episode_asset_root
from src.onsite_common.evaluation.competition_v1 import (
    OFFICIAL_SCORED_STATUSES, OfficialEvaluatorSpec, run_official_evaluator,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_exact(source: Path, destination: Path) -> str:
    if source.is_symlink() or not source.is_file() or source.stat().st_size == 0:
        raise ValueError("official input source missing/empty/symlink: {}".format(source))
    digest = _sha256(source)
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not destination.is_file() or _sha256(destination) != digest:
            raise ValueError("official input already exists with different bytes: {}".format(destination))
    else:
        with destination.open("xb") as output, source.open("rb") as original:
            shutil.copyfileobj(original, output)
        if _sha256(destination) != digest:
            raise RuntimeError("official input copy SHA-256 mismatch: {}".format(destination))
    return digest


def _installed_xodr(root: Path, map_asset: str, town: str) -> Path:
    if require_official_map_name(map_asset) != town:
        raise ValueError("map asset and route Town differ")
    if not map_asset.startswith("/Game/"):
        raise ValueError("CARLA map asset must be an explicit /Game path")
    parts = Path(map_asset[len("/Game/"):]).parts
    content = root / "third_party/runtime/carla/source/CARLA_0.9.15/Unreal/CarlaUE4/Content"
    folder = content.joinpath(*parts[:-1])
    candidates = (folder / "OpenDrive" / (town + ".xodr"),
                  folder / town / "OpenDrive" / (town + ".xodr"))
    present = [path for path in candidates if path.is_file() and not path.is_symlink()]
    if len(present) != 1:
        raise FileNotFoundError("selected CARLA map has no unique installed XODR: {}".format(map_asset))
    require_official_opendrive_pin(root, map_asset, _sha256(present[0]))
    return present[0]


def _startup_xodr(root: Path, results_dir: Path, map_asset: str, town: str, *,
                  route_id: Optional[str] = None) -> Path:
    """Require the observed startup map even for intentionally uncaptured runs."""
    installed = _installed_xodr(root, map_asset, town)
    report_path = results_dir / "map_startup.json"
    if not report_path.is_file() or report_path.is_symlink():
        raise ValueError("official scoring lacks actual official map startup evidence")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (not isinstance(report, Mapping) or report.get("schema_version") != "map_startup_v1"
            or report.get("requested_asset") != map_asset
            or (report.get("route_id") is not None and report["route_id"] != route_id)
            or canonical_map_asset(report.get("loaded_map_name")) != map_asset
            or report.get("opendrive_sha256") != _sha256(installed)):
        raise ValueError("actual startup map differs from selected installed official map")
    return installed


def _episode_xodr_with_source(root: Path, episode: Path, town: str,
                              map_asset: str) -> Tuple[Path, str]:
    """Require the actually observed full namespace and exact installed XODR."""
    if require_official_map_name(map_asset) != town:
        raise ValueError("map asset and route Town differ")
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    runtime = metadata.get("runtime", {})
    if not isinstance(runtime, Mapping) or runtime.get("map_version") != town:
        raise ValueError("raw episode map identity differs from selected official map")
    from src.onsite_common.data_contract.raw.map_provenance import require_episode_official_map
    reference = require_episode_official_map(episode, project_root=root)
    if canonical_map_asset(reference["map_name"]) != map_asset:
        raise ValueError("raw episode map identity differs from selected official map")
    installed = _installed_xodr(root, map_asset, town)
    observed = episode_asset_root(episode, metadata) / reference["opendrive_asset"]
    if _sha256(observed) != _sha256(installed):
        raise ValueError("raw episode OpenDRIVE differs from selected installed official map")
    return observed, "raw_carla_observer"


def _episode_xodr(root: Path, episode: Path, town: str, map_asset: str) -> Path:
    """Return the verified XODR for an episode (legacy path-only helper)."""
    return _episode_xodr_with_source(root, episode, town, map_asset)[0]


def _scoring_rule_town(root: Path, map_source: Path, map_asset: str, town: str) -> str:
    """Use an official rule name only for a byte-identical installed map."""
    if "_" not in town:
        return town
    rules_path = (OfficialEvaluatorSpec.discover().python_root /
                  "evaluateUtils/TrafficRule_compliance/onsite.json")
    rules = json.loads(rules_path.read_text(encoding="utf-8-sig"))
    if town in rules:
        return town
    base, variant = town.rsplit("_", 1)
    if not variant.isdigit() or base not in rules:
        raise ValueError("official semantic rules missing for " + town)
    alias_asset = map_asset.rsplit("/", 1)[0] + "/" + base
    alias_map = _installed_xodr(root, alias_asset, base)
    if _sha256(map_source) != _sha256(alias_map):
        raise ValueError("official semantic rule alias map bytes differ: " + town)
    return base


def stage_official_inputs(root: Path, results_dir: Path, route_id: str, town: str,
                          map_asset: str, episode: Optional[Path],
                          control_authority: str) -> Mapping[str, Any]:
    """Require one official CSV scenario and stage byte-identical sidecars once."""
    if require_official_map_name(map_asset) != town:
        raise ValueError("map asset and route Town differ")
    if not map_asset.startswith("/Game/"):
        raise ValueError("CARLA map asset must be an explicit /Game path")
    if control_authority not in ("uniad", "teacher"):
        raise ValueError("official trajectory controller must be UniAD or Teacher")
    root, results_dir = Path(root).resolve(), Path(results_dir).resolve()
    require_route_map_asset(root, map_asset, town, route_id)
    scenarios = [path for path in (results_dir / "official_trajectory").iterdir()
                 if path.is_dir() and not path.is_symlink()]
    if len(scenarios) != 1:
        raise ValueError("official CSV wrapper must produce exactly one scenario directory")
    scenario = scenarios[0]
    csv_paths = {name: scenario / name for name in ("ego.csv", "background.csv")}
    if any(not path.is_file() or path.is_symlink() or path.stat().st_size == 0
           for path in csv_paths.values()):
        raise FileNotFoundError("official wrapper did not produce both nonempty CSV files")
    result_json = results_dir / "result.json"
    if not result_json.is_file() or result_json.is_symlink():
        raise FileNotFoundError("unchanged leaderboard result.json is required")
    # Preserve the simulator sidecar exactly, including unfinished metrics.
    # The official loader owns the distinction between algorithm failure (zero)
    # and invalid input (error); do not duplicate its labels/values policy here.
    result = json.loads(result_json.read_text(encoding="utf-8-sig"))
    if not isinstance(result, dict):
        raise ValueError("leaderboard result must be a JSON object")
    if episode is not None:
        map_source, map_identity_source = _episode_xodr_with_source(
            root, Path(episode), town, map_asset)
    else:
        map_source = _startup_xodr(root, results_dir, map_asset, town, route_id=route_id)
        map_identity_source = "verified_carla_startup"
    rule_town = _scoring_rule_town(root, map_source, map_asset, town)
    map_destination = scenario / (rule_town + ".xodr")
    if rule_town != town:
        old_map = scenario / (town + ".xodr")
        if old_map.exists() or old_map.is_symlink():
            if old_map.is_symlink() or not old_map.is_file() or _sha256(old_map) != _sha256(map_source):
                raise ValueError("previous staged map differs from raw map: " + str(old_map))
            old_map.unlink()
    eval_destination = scenario / ("eval_" + control_authority + "_route" + route_id + ".json")
    map_sha = _copy_exact(map_source, map_destination)
    eval_sha = _copy_exact(result_json, eval_destination)
    return {
        "schema_version": "official_competition_inputs_v1",
        "evaluator_namespace": "competition_v1",
        "control_authority": control_authority,
        "scenario_dir": str(scenario),
        "source_map": str(map_source), "map_sha256": map_sha,
        "route_id": str(route_id), "map_asset": map_asset, "town": town,
        "semantic_rule_town": rule_town,
        "source_result": str(result_json), "eval_sha256": eval_sha,
        "csv_sha256": {name: _sha256(path) for name, path in csv_paths.items()},
        "raw_episode": str(episode) if episode is not None else None,
        "map_identity_source": map_identity_source,
        "official_exporter_sha256": "57acfc8d5490b4bdbca22eb902f523c844d22abfd834f06be1dc2ad7eaf443de",
    }


def evaluate_official_inputs(root: Path, results_dir: Path, route_id: str, town: str,
                             map_asset: str, episode: Optional[Path],
                             control_authority: str) -> Mapping[str, Any]:
    staged = dict(stage_official_inputs(root, results_dir, route_id, town, map_asset,
                                        episode, control_authority))
    result = run_official_evaluator(Path(staged["scenario_dir"]),
                                    Path(results_dir) / "competition_v1",
                                    python_executable=str(Path(root) / "env/uniad-py38/bin/python"))
    if result.get("result_status") not in OFFICIAL_SCORED_STATUSES:
        raise RuntimeError("official evaluator did not return a scored status")
    staged["official_result"] = result
    manifest = Path(results_dir) / "competition_v1_inputs.json"
    payload = json.dumps(staged, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if manifest.exists():
        if manifest.read_text(encoding="utf-8") != payload:
            raise ValueError("competition_v1 input manifest already differs")
    else:
        with manifest.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    return staged
