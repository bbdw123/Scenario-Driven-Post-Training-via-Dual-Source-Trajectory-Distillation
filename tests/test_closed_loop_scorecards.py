"""The two reported closed-loop scores always belong to the CARLA controller."""
import hashlib
import json
from pathlib import Path

import pytest

from src.onsite_common.evaluation.closed_loop_scorecards import (
    has_scored_driving_outcome, write_closed_loop_scorecards)


@pytest.mark.parametrize("status,expected", [
    ("Completed", True),
    ("Perfect", True),
    ("Failed - Agent got blocked", True),
    ("Failed - Collision", True),
    ("Failed - TickRuntime", True),
    ("Failed - Agent crashed", False),
    ("Failed - Simulation crashed", False),
    ("Started", False),
])
def test_scored_driving_status_classifier(status, expected):
    assert has_scored_driving_outcome(status) is expected


@pytest.mark.parametrize("mode,authority", [
    ("uniad", "uniad"),
    ("shadow", "uniad"),
    ("teacher", "teacher"),
])
def test_two_closed_loop_scorecards_share_actual_controller(tmp_path, mode, authority):
    results = tmp_path / "results"
    report = tmp_path / "report"
    results.mkdir()
    report.mkdir()
    b2d = {"entry_status": "Finished", "eligible": True,
           "_checkpoint": {"records": [
        {"status": "Completed", "scores": {
            "score_route": 95, "score_penalty": 0.9, "score_composed": 85.5}}
    ]}}
    (results / "result.json").write_text(json.dumps(b2d))
    official_dir = results / "competition_v1"
    official_dir.mkdir()
    official = {"result_status": "evaluated", "total_score": 72.1,
                "scores": {"safety": 100, "efficiency": 80, "comfort": 45, "compliance": 100}}
    (official_dir / "scenario.json").write_text(json.dumps(official))
    inputs = {"evaluator_namespace": "competition_v1",
              "scenario_dir": str(results / "official_trajectory" / "scenario"),
              "official_result": official}
    paths = write_closed_loop_scorecards(report, results, "experiment-1", mode, authority, inputs)
    assert set(paths) == {"b2d_proxy", "competition_v1"}
    b2d_card = json.loads((report / "closed_loop_scores/b2d_proxy.json").read_text())
    official_card = json.loads((report / "closed_loop_scores/competition_v1.json").read_text())
    assert b2d_card["control_authority"] == official_card["control_authority"] == authority
    assert b2d_card["total_score"] == 85.5
    assert official_card["total_score"] == 72.1
    assert b2d_card["result_kind"] == official_card["result_kind"] == "actual_closed_loop"
    assert b2d_card["source_sha256"] == hashlib.sha256((results / "result.json").read_bytes()).hexdigest()


def test_shadow_cannot_claim_teacher_control(tmp_path):
    with pytest.raises(ValueError, match="must control CARLA"):
        write_closed_loop_scorecards(tmp_path, tmp_path, "e", "shadow", "teacher",
                                     {"evaluator_namespace": "competition_v1"})


def test_missing_official_score_fails_instead_of_proxy_fallback(tmp_path):
    results = tmp_path / "results"
    report = tmp_path / "report"
    results.mkdir()
    report.mkdir()
    (results / "result.json").write_text(json.dumps({
        "entry_status": "Finished", "eligible": True,
        "_checkpoint": {"records": [
        {"status": "Completed", "scores": {
            "score_route": 100, "score_penalty": 1, "score_composed": 100}}]}}))
    with pytest.raises(ValueError, match="official OnSite closed-loop result missing"):
        write_closed_loop_scorecards(report, results, "e", "shadow", "uniad",
                                     {"evaluator_namespace": "competition_v1"})


def test_early_stopped_shadow_has_two_null_scorecards_with_partial_csv_evidence(tmp_path):
    from src.onsite_common.evaluation.closed_loop_scorecards import write_censored_closed_loop_scorecards
    results, report = tmp_path / "results", tmp_path / "report"
    scenario = results / "official_trajectory" / "RouteScenario_24041"
    scenario.mkdir(parents=True)
    report.mkdir()
    (scenario / "ego.csv").write_text("frame,x,y\n1,0,0\n")
    (scenario / "background.csv").write_text("frame,actor\n1,4\n")
    (results / "early_stop_reason.json").write_text(json.dumps({
        "status": "EARLY_STOP_BLOCKED", "reason": "low_speed_and_no_displacement"}))
    (results / "result.json").write_text(json.dumps({
        "entry_status": "Started", "_checkpoint": {"records": []}}))
    cards = write_censored_closed_loop_scorecards(report, results, "run1", "shadow", "uniad")
    assert set(cards) == {"b2d_proxy", "competition_v1"}
    for path in cards.values():
        card = json.loads(Path(path).read_text())
        assert card["control_authority"] == "uniad"
        assert card["total_score"] is None
        assert card["score_status"] == "unavailable_incomplete_route"
    assert write_censored_closed_loop_scorecards(report, results, "run1", "shadow", "uniad") == cards


def test_official_failed_route_keeps_both_partial_numeric_scores(tmp_path):
    results, report = tmp_path / "results", tmp_path / "report"
    results.mkdir()
    report.mkdir()
    (results / "result.json").write_text(json.dumps({
        "entry_status": "Finished", "eligible": True, "_checkpoint": {"records": [{
            "status": "Failed - Agent got blocked",
            "scores": {"score_route": 70.0, "score_penalty": 0.8,
                       "score_composed": 56.0}}]}}))
    official_dir = results / "competition_v1"
    official_dir.mkdir()
    official = {"result_status": "evaluated", "total_score": 42.0,
                "scores": {"safety": 80.0, "efficiency": 30.0,
                           "comfort": 100.0, "compliance": 100.0}}
    (official_dir / "scenario.json").write_text(json.dumps(official))
    inputs = {"evaluator_namespace": "competition_v1",
              "scenario_dir": str(results / "official_trajectory/scenario"),
              "official_result": official}
    cards = write_closed_loop_scorecards(report, results, "blocked-1",
                                         "shadow", "uniad", inputs)
    b2d = json.loads(Path(cards["b2d_proxy"]).read_text())
    onsite = json.loads(Path(cards["competition_v1"]).read_text())
    assert b2d["total_score"] == 56.0
    assert onsite["total_score"] == 42.0
    assert b2d["result_kind"] == onsite["result_kind"] == "actual_closed_loop_partial"
    assert b2d["whole_route_completed"] is onsite["whole_route_completed"] is False
    assert b2d["route_outcome"] == "Failed - Agent got blocked"


def test_agent_crash_record_never_becomes_a_driving_score(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "result.json").write_text(json.dumps({
        "entry_status": "Finished", "eligible": True, "_checkpoint": {"records": [{
            "status": "Failed - Agent crashed",
            "scores": {"score_route": 70.0, "score_penalty": 1.0,
                       "score_composed": 70.0}}]}}))
    with pytest.raises(ValueError, match="lacks an official scored driving outcome"):
        write_closed_loop_scorecards(tmp_path, results, "crash", "shadow", "uniad",
                                     {"evaluator_namespace": "competition_v1"})
