"""Two auditable closed-loop scorecards for the controller of one episode.

The B2D leaderboard and official OnSite scorer keep their own raw outputs.
A shadow teacher's proposal scores are not closed-loop evaluations: only the
agent that actually controlled the CARLA ego vehicle owns these scorecards.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .competition_v1 import OFFICIAL_SCORED_STATUSES


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_once(path: Path, payload: Mapping[str, Any]) -> None:
    data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise ValueError("closed-loop scorecard already differs: {}".format(path))
    else:
        with path.open("xb") as output:
            output.write(data)


def has_scored_driving_outcome(route_status: Any) -> bool:
    """Return whether the official evaluator registered a usable route outcome.

    Official failed driving outcomes such as blocking, collisions and
    TickRuntime still carry route/penalty/composed scores.  Crash statuses
    describe an evaluator or simulation failure and are not score evidence.
    Keep this classifier shared by collection and scorecard writing so a
    cleanup failure cannot discard an already registered partial score.
    """
    complete = route_status in ("Completed", "Perfect")
    failed = isinstance(route_status, str) and route_status.startswith("Failed")
    if not (complete or failed):
        return False
    return not (failed and any(
        marker in route_status.lower() for marker in ("crashed", "simulation")))


def write_closed_loop_scorecards(
    report_dir: Path,
    results_dir: Path,
    experiment_id: str,
    drive_mode: str,
    control_authority: str,
    official_inputs: Mapping[str, Any],
) -> Mapping[str, str]:
    """Write numeric scorecards after both scenario evaluators pass."""
    if control_authority not in ("uniad", "teacher"):
        raise ValueError("unknown CARLA control authority")
    if drive_mode not in ("uniad", "teacher", "shadow"):
        raise ValueError("unknown drive mode")
    if drive_mode == "teacher" and control_authority != "teacher":
        raise ValueError("teacher drive mode must control CARLA")
    if drive_mode != "teacher" and control_authority != "uniad":
        raise ValueError("UniAD/shadow drive mode must control CARLA")
    if official_inputs.get("evaluator_namespace") != "competition_v1":
        raise ValueError("official competition score input namespace mismatch")

    b2d_file = Path(results_dir) / "result.json"
    if not b2d_file.is_file() or b2d_file.is_symlink():
        raise FileNotFoundError("B2D closed-loop result missing: {}".format(b2d_file))
    b2d = json.loads(b2d_file.read_text(encoding="utf-8"))
    records = b2d.get("_checkpoint", {}).get("records", [])
    if len(records) != 1 or b2d.get("entry_status") != "Finished" or b2d.get("eligible") is not True:
        raise ValueError("B2D evaluator did not finish and register one eligible route")
    route_status = records[0].get("status")
    complete = route_status in ("Completed", "Perfect")
    if not has_scored_driving_outcome(route_status):
        raise ValueError("B2D route lacks an official scored driving outcome")
    b2d_scores = records[0].get("scores")
    if not isinstance(b2d_scores, dict) or any(
            isinstance(b2d_scores.get(key), bool) or not isinstance(b2d_scores.get(key), (int, float)) or not math.isfinite(b2d_scores[key])
            for key in ("score_route", "score_penalty", "score_composed")):
        raise ValueError("B2D route scores missing")

    official = official_inputs.get("official_result")
    if not isinstance(official, Mapping) or official.get("result_status") not in OFFICIAL_SCORED_STATUSES:
        raise ValueError("official OnSite closed-loop result missing")
    if (isinstance(official.get("total_score"), bool) or not isinstance(official.get("total_score"), (int, float))
            or not math.isfinite(official["total_score"]) or not isinstance(official.get("scores"), dict)):
        raise ValueError("official OnSite scores missing")
    scenario = Path(str(official_inputs.get("scenario_dir", ""))).name
    official_file = Path(results_dir) / "competition_v1" / (scenario + ".json")
    if not official_file.is_file() or official_file.is_symlink():
        raise FileNotFoundError("official scorer raw output missing: {}".format(official_file))
    persisted = json.loads(official_file.read_text(encoding="utf-8"))
    if (persisted.get("total_score") != official["total_score"] or
            persisted.get("scores") != official["scores"] or
            persisted.get("result_status") != official["result_status"]):
        raise ValueError("official persisted scorer output differs")

    folder = Path(report_dir) / "closed_loop_scores"
    folder.mkdir(exist_ok=True)
    shared = {
        "schema_version": "closed_loop_scorecard_v1",
        "result_kind": "actual_closed_loop" if complete else "actual_closed_loop_partial",
        "experiment_id": experiment_id,
        "drive_mode": drive_mode,
        "control_authority": control_authority,
        "route_outcome": route_status,
        "whole_route_completed": complete,
        "score_status": "evaluated" if complete else "evaluated_partial_route",
    }
    binding_file = Path(results_dir) / "blocked_evaluator_binding.json"
    if binding_file.is_file():
        binding = json.loads(binding_file.read_text(encoding="utf-8"))
        shared.update({
            "leaderboard_ruleset_variant": binding["ruleset_variant"],
            "agent_blocked_game_seconds": binding["agent_blocked_game_seconds"],
            "agent_blocked_min_speed_mps": binding["agent_blocked_min_speed_mps"],
            "blocked_policy_rule_kind": binding["blocked_policy_rule_kind"],
            "collection_accelerated_blocked_seconds": binding["collection_accelerated_blocked_seconds"],
            "blocked_evaluator_binding": str(binding_file),
            "blocked_evaluator_binding_sha256": _sha256(binding_file),
        })
    b2d_card = dict(shared, evaluator_namespace="b2d_proxy",
                    total_score=b2d_scores["score_composed"], dimensions=b2d_scores,
                    source_artifact=str(b2d_file), source_sha256=_sha256(b2d_file))
    official_card = dict(shared, evaluator_namespace="competition_v1",
                         total_score=official["total_score"], dimensions=official["scores"],
                         source_artifact=str(official_file), source_sha256=_sha256(official_file),
                         official_input_manifest=str(Path(results_dir) / "competition_v1_inputs.json"))
    if official["result_status"] == "algorithm_failure_incomplete_eval":
        official_card.update(
            score_status=official["result_status"],
            failure_reason=official.get("failure_reason"),
            whole_route_completed=False,
            result_kind="official_algorithm_failure",
        )
    b2d_card_file = folder / "b2d_proxy.json"
    official_card_file = folder / "competition_v1.json"
    _write_once(b2d_card_file, b2d_card)
    _write_once(official_card_file, official_card)
    return {"b2d_proxy": str(b2d_card_file), "competition_v1": str(official_card_file)}


def write_censored_closed_loop_scorecards(
    report_dir: Path,
    results_dir: Path,
    experiment_id: str,
    drive_mode: str,
    control_authority: str,
) -> Mapping[str, str]:
    """Write two explicit null-score records for a verified truncated route.

    A blocked-stop raw episode is useful evidence but the unchanged official
    evaluators did not finish. Partial CSV bytes cannot become a route score.
    """
    if drive_mode != "shadow" or control_authority != "uniad":
        raise ValueError("censored raw collection requires UniAD-controlled shadow mode")
    results_dir = Path(results_dir)
    reason = results_dir / "early_stop_reason.json"
    result = results_dir / "result.json"
    for path in (reason, result):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError("censored score source missing: {}".format(path))
    terminal = json.loads(reason.read_text(encoding="utf-8"))
    leaderboard = json.loads(result.read_text(encoding="utf-8"))
    if (terminal.get("status") != "EARLY_STOP_BLOCKED" or
            leaderboard.get("entry_status") != "Started" or
            leaderboard.get("_checkpoint", {}).get("records") != []):
        raise ValueError("route was not conclusively censored before official completion")
    scenarios = [path for path in (results_dir / "official_trajectory").iterdir()
                 if path.is_dir() and not path.is_symlink()]
    if len(scenarios) != 1:
        raise ValueError("censored route must have one official trajectory directory")
    csv = {name: scenarios[0] / name for name in ("ego.csv", "background.csv")}
    if any(path.is_symlink() or not path.is_file() or path.stat().st_size == 0
           for path in csv.values()):
        raise FileNotFoundError("official trajectory exporter lacked partial CSVs")
    folder = Path(report_dir) / "closed_loop_scores"
    folder.mkdir(exist_ok=True)
    shared = {
        "schema_version": "closed_loop_scorecard_v1",
        "result_kind": "censored_closed_loop",
        "experiment_id": experiment_id,
        "drive_mode": drive_mode,
        "control_authority": control_authority,
        "route_status": "EARLY_STOP_BLOCKED",
        "score_status": "unavailable_incomplete_route",
        "total_score": None,
        "dimensions": None,
        "terminal_reason_artifact": str(reason),
        "terminal_reason_sha256": _sha256(reason),
    }
    binding_file = results_dir / "blocked_evaluator_binding.json"
    if binding_file.is_file():
        binding = json.loads(binding_file.read_text(encoding="utf-8"))
        shared.update({
            "leaderboard_ruleset_variant": binding["ruleset_variant"],
            "agent_blocked_game_seconds": binding["agent_blocked_game_seconds"],
            "agent_blocked_min_speed_mps": binding["agent_blocked_min_speed_mps"],
            "blocked_policy_rule_kind": binding["blocked_policy_rule_kind"],
            "collection_accelerated_blocked_seconds": binding["collection_accelerated_blocked_seconds"],
            "blocked_evaluator_binding": str(binding_file),
            "blocked_evaluator_binding_sha256": _sha256(binding_file),
        })
    b2d_file = folder / "b2d_proxy.json"
    official_file = folder / "competition_v1.json"
    _write_once(b2d_file, dict(shared, evaluator_namespace="b2d_proxy",
                               source_artifact=str(result), source_sha256=_sha256(result)))
    _write_once(official_file, dict(shared, evaluator_namespace="competition_v1",
                                  partial_trajectory_artifacts={name: str(path)
                                                                for name, path in csv.items()},
                                  partial_trajectory_sha256={name: _sha256(path)
                                                             for name, path in csv.items()}))
    return {"b2d_proxy": str(b2d_file), "competition_v1": str(official_file)}
