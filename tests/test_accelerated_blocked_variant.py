"""One checked leaderboard rule override, with official bytes intact."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.onsite_uniad.runtime.variants.blocked_test_overlay import prepare
from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.runtime import closed_loop, closed_loop_series

WORKTREE = Path(__file__).resolve().parents[1]
MAIN = Path("/data/onsite2026-track10-uniad")
PRIOR_COMPLETED_SERIES = MAIN / "state/closed_loop_series/20260915T192703Z"
SOURCE_REL = Path(
    "third_party/official/competition/onsite-train-test-integration/"
    "leaderboard/leaderboard/scenarios/route_scenario.py")


def _fixture(root: Path) -> Path:
    source = root / SOURCE_REL
    source.parent.mkdir(parents=True)
    for package in (source.parent.parent, source.parent):
        (package / "__init__.py").write_text("", encoding="ascii")
    source.write_bytes(b"from srunner.scenarios.basic_scenario import BasicScenario\n"
                       b"criteria.add_child(ActorBlockedTest(\n ego, min_speed=0.1, "
                       b"max_time=60.0, terminate_on_failure=True, name=\"AgentBlockedTest\")\n")
    manifest = root / "protocol/manifests/leaderboard_blocked_variant_v1.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "schema_version": "leaderboard_blocked_variant_v1",
        "official_route_scenario": str(SOURCE_REL),
        "official_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "anchor": "max_time=60.0, terminate_on_failure=True, name=\"AgentBlockedTest\"",
    }), encoding="utf-8")
    return source


def test_optimized_override_is_exact_one_anchor_and_imported_from_run(tmp_path):
    official = _fixture(tmp_path)
    original = official.read_bytes()
    result, run = tmp_path / "results", tmp_path / "runtime"
    result.mkdir()
    run.mkdir()
    binding = prepare(tmp_path, result, run, variant="optimized_tf32", game_seconds=40, min_speed_mps=0.1, rule_kind="reviewed_fast_fail")
    generated = Path(binding["generated_module"]).read_bytes()
    assert official.read_bytes() == original
    assert generated == (original
        .replace(b"max_time=60.0", b"max_time=40.0", 1)
        .replace(b"from srunner.scenarios.basic_scenario import BasicScenario\n",
                 b"from srunner.scenarios.basic_scenario import BasicScenario\n"
                 b"from src.onsite_uniad.runtime.variants.collection_blocked_criterion "
                 b"import CollectionActorBlockedTest\n", 1)
        .replace(b"criteria.add_child(ActorBlockedTest(",
                 b"criteria.add_child(CollectionActorBlockedTest(", 1))
    assert binding["overlay_change_count"] == 3
    assert binding["scenario_blocked_switch_policy"] == "ignore_scenario_timeout_switch"
    assert binding["collection_accelerated_blocked_seconds"] == 40
    assert json.loads((result / "blocked_evaluator_binding.json").read_text()) == binding
    probe = subprocess.run(
        [sys.executable, "-c",
         "import importlib.util; print(importlib.util.find_spec("
         "'leaderboard.scenarios.route_scenario').origin)"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH":
                           str(Path(binding["overlay_root"])) + os.pathsep +
                           str(official.parent.parent.parent)},
        text=True, capture_output=True, check=True)
    assert Path(probe.stdout.strip()).resolve() == Path(binding["generated_module"]).resolve()


def test_cautious_60_preserves_official_time_anchor_but_records_scenario_switch(tmp_path):
    official = _fixture(tmp_path)
    result, run = tmp_path / "results", tmp_path / "runtime"
    result.mkdir()
    run.mkdir()
    binding = prepare(tmp_path, result, run, variant="optimized_tf32",
                      game_seconds=60, min_speed_mps=0.1, rule_kind="reviewed_cautious")
    generated = Path(binding["generated_module"]).read_bytes()
    assert official.read_bytes().count(b"max_time=60.0") == 1
    assert generated.count(b"max_time=60.0") == 1
    assert b"criteria.add_child(CollectionActorBlockedTest(" in generated
    assert binding["agent_blocked_game_seconds"] == 60
    assert binding["scenario_blocked_switch_policy"] == "ignore_scenario_timeout_switch"
    assert binding["overlay_change_count"] == 2


def test_original_uses_official_60_without_creating_overlay(tmp_path):
    official = _fixture(tmp_path)
    result, run = tmp_path / "results", tmp_path / "runtime"
    result.mkdir()
    run.mkdir()
    binding = prepare(tmp_path, result, run, variant="original_fp32", game_seconds=60, min_speed_mps=0.1, rule_kind="official_unmodified")
    assert binding["ruleset_variant"] == "official_unmodified"
    assert binding["agent_blocked_game_seconds"] == 60
    assert binding["collection_accelerated_blocked_seconds"] is None
    assert not (run / "blocked_evaluator_overlay").exists()
    assert official.read_bytes().count(b"max_time=60.0") == 1
    with pytest.raises(ValueError, match="must remain 60"):
        prepare(tmp_path, result, run, variant="original_fp32", game_seconds=40, min_speed_mps=0.1, rule_kind="official_unmodified")


def test_hash_or_anchor_drift_fails_before_overlay(tmp_path):
    official = _fixture(tmp_path)
    result, run = tmp_path / "results", tmp_path / "runtime"
    result.mkdir()
    run.mkdir()
    official.write_bytes(official.read_bytes() + b"# drift\n")
    with pytest.raises(ValueError, match="SHA-256 drift"):
        prepare(tmp_path, result, run, variant="optimized_tf32", game_seconds=40, min_speed_mps=0.1, rule_kind="reviewed_fast_fail")
    assert not (run / "blocked_evaluator_overlay").exists()
    assert not (result / "blocked_evaluator_binding.json").exists()



@pytest.mark.skipif(not MAIN.is_dir(), reason="server-only policy assets")
def test_pinned_27_family_rules_cover_fast_and_cautious_tiers():
    project = ProjectConfig.load(MAIN, WORKTREE / "protocol/configs")
    families = project.blocked_policy["reviewed_families"]
    assert len(families) == len(set(families)) == 27
    assert project.blocked_policy["reviewed_fast_fail_families"] == ["HighwayExit"]
    for family in families:
        rule = project.resolve_blocked_rule("optimized_tf32", [family])
        expected = 15 if family == "HighwayExit" else 60
        assert rule["agent_blocked_game_seconds"] == expected
        assert rule["agent_blocked_min_speed_mps"] == (0.2 if family == "HighwayExit" else 0.1)
        assert rule["rule_kind"] == (
            "reviewed_fast_fail" if family == "HighwayExit" else "reviewed_cautious")
        assert rule["reviewed_family_manifest_sha256"] == (
            project.blocked_policy["reviewed_family_manifest_sha256"])
    assert project.resolve_blocked_rule("original_fp32", ["HighwayExit"])[
        "agent_blocked_game_seconds"] == 60
    assert project.resolve_blocked_rule("optimized_tf32", ["UnreviewedExample"])[
        "rule_kind"] == "generic_unreviewed"
    fast_override = project.resolve_blocked_rule("optimized_tf32", ["HighwayExit"], 20)
    assert fast_override["rule_kind"] == "reviewed_fast_fail_cli_override"
    assert fast_override["agent_blocked_game_seconds"] == 20
    with pytest.raises(ValueError, match="1..60"):
        project.resolve_blocked_rule("optimized_tf32", ["HighwayExit"], 65)
    with pytest.raises(ValueError, match="only for optimized_tf32"):
        project.resolve_blocked_rule("original_fp32", ["UnreviewedExample"], 40)


@pytest.mark.skipif(not MAIN.is_dir(), reason="server-only dry-run")
def test_cli_and_series_pin_generic_custom_fast_and_original(monkeypatch, capsys):
    from types import SimpleNamespace
    project = ProjectConfig.load(MAIN, WORKTREE / "protocol/configs")
    assert project.accelerated_blocked_game_seconds == 60
    monkeypatch.setattr(ProjectConfig, "load", classmethod(
        lambda cls, root, directory=None: project))
    base = ["--root", str(MAIN), "--source", "a", "--route-id", "6504",
            "--drive-mode", "uniad", "--dry-run", "--timestamp", "20260101T120000Z"]
    assert closed_loop.main([*base, "--variant", "optimized_tf32"]) == 0
    default = json.loads(capsys.readouterr().out)
    assert default["agent_blocked_game_seconds"] == 60
    assert default["blocked_policy_rule"]["rule_kind"] == "generic_unreviewed"
    assert default["leaderboard_ruleset_variant"] == "collection_accelerated_blocked"
    assert closed_loop.main([*base, "--variant", "optimized_tf32",
                             "--blocked-game-seconds", "35"]) == 0
    custom = json.loads(capsys.readouterr().out)
    assert custom["agent_blocked_game_seconds"] == 35
    assert custom["blocked_policy_rule"]["rule_kind"] == "generic_unreviewed_cli_override"
    with pytest.raises(ValueError, match="1..60"):
        closed_loop.main([*base, "--variant", "optimized_tf32",
                          "--blocked-game-seconds", "65"])
    assert closed_loop.main([*base, "--variant", "original_fp32"]) == 0
    original = json.loads(capsys.readouterr().out)
    assert original["agent_blocked_game_seconds"] == 60
    assert original["collection_accelerated_blocked_seconds"] is None
    with pytest.raises(ValueError, match="only for optimized_tf32"):
        closed_loop.main([*base, "--variant", "original_fp32",
                          "--blocked-game-seconds", "40"])

    fast = ["--root", str(MAIN), "--source", "b2d", "--route-id", "24041",
            "--drive-mode", "uniad", "--variant", "optimized_tf32",
            "--dry-run", "--timestamp", "20260101T120001Z"]
    assert closed_loop.main(fast) == 0
    highway = json.loads(capsys.readouterr().out)
    assert highway["agent_blocked_game_seconds"] == 15
    assert highway["blocked_policy_rule"]["family_names"] == ["HighwayExit"]
    assert closed_loop.main([*fast, "--blocked-game-seconds", "20"]) == 0
    highway_override = json.loads(capsys.readouterr().out)
    assert highway_override["agent_blocked_game_seconds"] == 20
    assert highway_override["blocked_policy_rule"]["rule_kind"] == "reviewed_fast_fail_cli_override"
    with pytest.raises(ValueError, match="1..60"):
        closed_loop.main([*fast, "--blocked-game-seconds", "65"])

    parser = closed_loop_series.build_parser()
    args = parser.parse_args(["--root", str(MAIN), "--stage", "validation",
                              "--source", "a", "--route-id", "6504",
                              "--drive-mode", "uniad", "--blocked-game-seconds", "33"])
    request = closed_loop_series._request(args, MAIN, project)
    rule = request["blocked_policy_rules_by_route"]["6504"]
    assert rule["agent_blocked_game_seconds"] == 33
    assert rule["rule_kind"] == "generic_unreviewed_cli_override"
    identity = SimpleNamespace(scene="a_uniad_6504_HighwayEmergencyBrake",
                               purpose="closed_loop_uniad", timestamp="20260101T120000Z",
                               batch_id="20260101T120000Z", repeat=0)
    command = closed_loop_series._command(MAIN, request, "6504", identity)
    assert command[command.index("--blocked-game-seconds") + 1] == "33"
    args = parser.parse_args(["--root", str(MAIN), "--stage", "validation",
                              "--source", "b2d", "--route-id", "24041",
                              "--drive-mode", "uniad"])
    highway_request = closed_loop_series._request(args, MAIN, project)
    assert highway_request["blocked_policy_rules_by_route"]["24041"][
        "agent_blocked_game_seconds"] == 15
    assert "--blocked-game-seconds" not in closed_loop_series._command(
        MAIN, highway_request, "24041", identity)
    args = parser.parse_args(["--root", str(MAIN), "--stage", "validation",
                              "--source", "a", "--route-id", "6504",
                              "--drive-mode", "uniad", "--variant", "original_fp32"])
    original_request = closed_loop_series._request(args, MAIN, project)
    assert original_request["blocked_policy_rules_by_route"]["6504"][
        "agent_blocked_game_seconds"] == 60
    assert "--blocked-game-seconds" not in closed_loop_series._command(
        MAIN, original_request, "6504", identity)

@pytest.mark.skipif(not MAIN.is_dir(), reason="server-only official source")
def test_current_official_source_generates_one_checked_override(tmp_path):
    from src.onsite_uniad.runtime.variants.blocked_test_overlay import build_evaluator_overlay
    manifest = json.loads((WORKTREE / "protocol/manifests/leaderboard_blocked_variant_v1.json").read_text())
    source = MAIN / SOURCE_REL
    official = source.read_bytes()
    record = build_evaluator_overlay(
        source, tmp_path / "overlay", expected_sha256=manifest["official_sha256"],
        anchor=manifest["anchor"].encode(), game_seconds=15, min_speed_mps=0.1)
    assert source.read_bytes() == official
    generated = Path(record["generated_module"]).read_bytes()
    assert (b"max_time=15.0, terminate_on_failure=True, name=\"AgentBlockedTest\""
            in generated)
    assert b"criteria.add_child(CollectionActorBlockedTest(" in generated
    assert b"collection_blocked_criterion import CollectionActorBlockedTest" in generated
    assert record["generated_module_sha256"] == hashlib.sha256(generated).hexdigest()


def test_scorecards_label_altered_criterion_when_binding_exists(tmp_path):
    from src.onsite_common.evaluation.closed_loop_scorecards import write_closed_loop_scorecards
    results, report = tmp_path / "results", tmp_path / "report"
    results.mkdir()
    report.mkdir()
    (results / "result.json").write_text(json.dumps({
        "entry_status": "Finished", "eligible": True,
        "_checkpoint": {"records": [{"status": "Failed - Agent got blocked",
                                   "scores": {"score_route": 15, "score_penalty": 0.5,
                                              "score_composed": 7.5}}]}}))
    official_result = {"result_status": "evaluated", "total_score": 11.0,
                       "scores": {"safety": 10, "efficiency": 10, "comfort": 10,
                                  "compliance": 10}}
    (results / "competition_v1").mkdir()
    (results / "competition_v1/scenario.json").write_text(json.dumps(official_result))
    binding = {
        "schema_version": "blocked_evaluator_binding_v1",
        "ruleset_variant": "collection_accelerated_blocked",
        "blocked_policy_rule_kind": "reviewed_fast_fail",
        "agent_blocked_game_seconds": 15,
        "agent_blocked_min_speed_mps": 0.2,
        "collection_accelerated_blocked_seconds": 15,
    }
    (results / "blocked_evaluator_binding.json").write_text(json.dumps(binding))
    inputs = {"evaluator_namespace": "competition_v1",
              "scenario_dir": str(results / "official_trajectory/scenario"),
              "official_result": official_result}
    cards = write_closed_loop_scorecards(
        report, results, "fast-fail-route", "shadow", "uniad", inputs)
    for path in cards.values():
        card = json.loads(Path(path).read_text())
        assert card["leaderboard_ruleset_variant"] == "collection_accelerated_blocked"
        assert card["blocked_policy_rule_kind"] == "reviewed_fast_fail"
        assert card["agent_blocked_game_seconds"] == 15
        assert card["agent_blocked_min_speed_mps"] == 0.2
        assert card["result_kind"] == "actual_closed_loop_partial"


def test_fast_fail_overlay_resists_intermittent_0_1_mps_spikes(tmp_path):
    official = _fixture(tmp_path)
    result, run = tmp_path / "results", tmp_path / "runtime"
    result.mkdir()
    run.mkdir()
    binding = prepare(tmp_path, result, run, variant="optimized_tf32",
                      game_seconds=15, min_speed_mps=0.2,
                      rule_kind="reviewed_fast_fail")
    generated = Path(binding["generated_module"]).read_bytes()
    assert b"min_speed=0.2, max_time=15.0" in generated
    assert b"min_speed=0.1, max_time=60.0" in official.read_bytes()
    assert binding["agent_blocked_min_speed_mps"] == 0.2
    assert binding["overlay_change_count"] == 4


@pytest.mark.skipif(
    not MAIN.is_dir() or not PRIOR_COMPLETED_SERIES.is_dir(),
    reason="server-only route pool and prior completed-series evidence",
)
def test_new_batch_can_skip_only_selected_prior_completed_routes():
    config = ProjectConfig.load(MAIN, WORKTREE / "protocol/configs")
    parser = closed_loop_series.build_parser()
    args = parser.parse_args(["--source", "b2d", "--skip-route-id", "24041",
                              "--skip-route-id", "23658", "--completed-series-id",
                              "20260915T192703Z", "--dry-run"])
    request = closed_loop_series._request(args, MAIN, config)
    assert len(request["routes"]) == 79
    assert request["skipped_route_ids"] == ["24041", "23658"]
    assert {row["experiment_id"] for row in request["skipped_terminal_evidence"]} == {
        "20260915T192708Z__stage1__uniad__b2d__b2d_uniad_24041_HighwayExit__series_20260915T192703Z_a0__r0",
        "20260915T195447Z__stage1__uniad__b2d__b2d_uniad_23658_HighwayExit__series_20260915T192703Z_a0__r0",
    }
    assert "23670" in {row["route_id"] for row in request["routes"]}
    missing_proof = parser.parse_args(["--source", "b2d", "--skip-route-id", "24041",
                                       "--dry-run"])
    with pytest.raises(ValueError, match="requires --completed-series-id"):
        closed_loop_series._request(missing_proof, MAIN, config)
    args = parser.parse_args(["--source", "b2d", "--skip-route-id", "999999",
                              "--dry-run"])
    with pytest.raises(ValueError, match="skipped route IDs must be unique and selected"):
        closed_loop_series._request(args, MAIN, config)

@pytest.mark.skipif(not MAIN.is_dir(), reason="server-only scenario-runner environment")
def test_active_scenario_does_not_suspend_accelerated_blocked_test(monkeypatch):
    """Official scenario pause defers the result; accelerated criterion must finish."""
    import types
    import py_trees

    official_repo = MAIN / "third_party/official/competition/onsite-train-test-integration"
    carla_api = MAIN / "third_party/runtime/carla/source/CARLA_0.9.15/PythonAPI/carla"
    egg = carla_api / "dist/carla-0.9.15-py3.8-linux-x86_64.egg"
    for path in (official_repo / "scenario_runner", carla_api, egg):
        monkeypatch.syspath_prepend(str(path))
    from srunner.scenariomanager.scenarioatomics import atomic_criteria
    from src.onsite_uniad.runtime.variants.collection_blocked_criterion import (
        CollectionActorBlockedTest)

    now = [1.0]
    actor = types.SimpleNamespace(id=7)
    location = types.SimpleNamespace(x=1.0, y=2.0, z=3.0)
    monkeypatch.setattr(atomic_criteria.GameTime, "get_time", lambda: now[0])
    monkeypatch.setattr(atomic_criteria.GameTime, "get_frame", lambda: 17)
    monkeypatch.setattr(atomic_criteria.CarlaDataProvider, "get_velocity", lambda _: 0.0)
    monkeypatch.setattr(atomic_criteria.CarlaDataProvider, "get_location", lambda _: location)
    board = py_trees.blackboard.Blackboard()

    official = atomic_criteria.ActorBlockedTest(
        actor, min_speed=0.2, max_time=15, terminate_on_failure=True)
    official.update()
    now[0] = 17.0
    board.set("AC_SwitchActorBlockedTest", False, overwrite=True)
    assert official.update() == py_trees.common.Status.RUNNING
    assert official.test_status != "FAILURE"

    now[0] = 1.0
    accelerated = CollectionActorBlockedTest(
        actor, min_speed=0.2, max_time=15, terminate_on_failure=True)
    accelerated.update()
    now[0] = 17.0
    board.set("AC_SwitchActorBlockedTest", False, overwrite=True)
    assert accelerated.update() == py_trees.common.Status.FAILURE
    assert accelerated.test_status == "FAILURE"
    assert len(accelerated.events) == 1
    assert board.get("AC_SwitchActorBlockedTest") is None


    # A long legitimate light wait can consume 45 game seconds. The cautious
    # collection bound must leave a real post-green rescue window.
    now[0] = 1.0
    cautious = CollectionActorBlockedTest(
        actor, min_speed=0.1, max_time=60, terminate_on_failure=True)
    cautious.update()
    now[0] = 48.0
    board.set("AC_SwitchActorBlockedTest", False, overwrite=True)
    assert cautious.update() == py_trees.common.Status.RUNNING
    assert cautious.test_status != "FAILURE"
    now[0] = 62.0
    assert cautious.update() == py_trees.common.Status.FAILURE
