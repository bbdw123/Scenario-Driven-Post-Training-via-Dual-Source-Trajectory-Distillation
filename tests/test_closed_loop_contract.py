"""The shared closed-loop command validates assets before allocating a run."""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.onsite_common.runtime.closed_loop import _map_asset, _route, main
from src.onsite_common.collection.base import CollectionRequest
from src.onsite_common.collection.closed_loop import ClosedLoopCollector, WorkerInvocation
from src.onsite_common.configuration.profiles import get_stage_profile
from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.experiments.seeds import build_seed_manifest, write_seed_manifest
from src.onsite_uniad.collection.collector import UniADCollector


def test_b2d_and_a_route_select_distinct_inventories():
    config = ProjectConfig.load(__import__("pathlib").Path(__file__).resolve().parents[1])
    b2d = _route(config.require_route_xml("b2d"), "1711")
    a = _route(config.require_route_xml("a"), "6502")
    assert b2d["town"] == a["town"] == "Town12"
    assert b2d["route_id"] != a["route_id"]
    assert b2d["xml_sha256"] != a["xml_sha256"]
    assert _map_asset(config.root, "Town12") == "/Game/Carla/Maps/Town12/Town12"
    with pytest.raises(ValueError, match="exactly once"):
        _route(config.require_route_xml("b2d"), "6502")



def test_all_b_routes_resolve_installed_maps_and_opendrive():
    import xml.etree.ElementTree as ET

    from src.onsite_common.evaluation.official_inputs import _installed_xodr

    config = ProjectConfig.load(__import__("pathlib").Path(__file__).resolve().parents[1])
    xml = config.require_route_xml("b")
    for node in ET.parse(xml).getroot().findall(".//route"):
        town = _route(xml, node.get("id"))["town"]
        asset = _map_asset(config.root, town)
        assert _installed_xodr(config.root, asset, town).is_file()
    assert _map_asset(config.root, "Town05_2") == "/Game/ZhiLing/tongji_T/Town05_2"


def test_dry_run_does_not_create_experiment(capsys):
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    stamp = "20260101T000000Z"
    expected = root / "experiments/validation/a/RouteScenario_6502" / (
        stamp + "__validation__uniad__a__RouteScenario_6502__closed_loop_shadow__r42")
    assert not expected.exists()
    assert main(["--root", str(root), "--source", "a", "--route-id", "6502",
                 "--repeat", "42", "--timestamp", stamp, "--dry-run"]) == 0
    assert '"status": "DRY_RUN"' in capsys.readouterr().out
    assert not expected.exists()


def test_cross_source_route_and_unverified_production_fail_before_run():
    with pytest.raises(ValueError, match="exactly once"):
        main(["--source", "b", "--route-id", "6502", "--dry-run"])
    with pytest.raises(RuntimeError, match="unavailable"):
        main(["--source", "a", "--route-id", "6502", "--dry-run",
              "--require-training-ready"])


@pytest.mark.parametrize("drive_mode,model,shadow,capture", [
    ("uniad", "uniad", "off", False),
    ("shadow", "uniad", "observe", True),
    ("teacher", "teacher", "off", False),
])
def test_one_drive_mode_resolves_control_and_capture_without_writing(
        drive_mode, model, shadow, capture, capsys):
    stamp = "20260101T000001Z"
    args = ["--source", "a", "--route-id", "6502", "--timestamp", stamp,
            "--drive-mode", drive_mode, "--dry-run"]
    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["identity"]["model"] == model
    assert plan["drive_mode"] == drive_mode
    assert plan["teacher_shadow"] == shadow
    assert plan["collect_data"] is capture
    assert (plan["checkpoint_sha256"] is None) == (model == "teacher")
    assert not (__import__("pathlib").Path(__file__).resolve().parents[1] / plan["paths"]["record_dir"]).exists()


def test_only_shadow_collects_by_default_and_uniad_requires_explicit_flag(capsys):
    args = ["--source", "a", "--route-id", "6502", "--drive-mode", "uniad",
            "--dry-run", "--timestamp", "20260101T000002Z"]
    assert main([*args, "--collect-data"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["collect_data"] is True
    assert plan["control_authority"] == "uniad"


def test_official_supervision_capture_is_explicit(capsys):
    stamp = "20260101T000002Z"
    args = ["--source", "a", "--route-id", "6502", "--drive-mode", "shadow",
            "--collect-data", "--collect-supervision", "--dry-run",
            "--timestamp", stamp]
    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["collect_data"] is True
    assert plan["collect_supervision"] is True
    with pytest.raises(ValueError, match="requires --collect-data"):
        main(["--source", "a", "--route-id", "6502", "--drive-mode", "uniad",
              "--collect-supervision", "--dry-run",
              "--timestamp", "20260101T000003Z"])


def test_teacher_capture_and_uniad_specific_options_fail_before_reservation():
    args = ["--source", "a", "--route-id", "6502", "--drive-mode", "teacher", "--dry-run"]
    with pytest.raises(RuntimeError, match="no adapter"):
        main([*args, "--collect-data"])
    with pytest.raises(ValueError, match="does not accept a UniAD checkpoint"):
        main([*args, "--variant", "optimized_tf32"])


def test_uniad_worker_receives_the_resolved_checkpoint(tmp_path):
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    config = ProjectConfig.load(root)
    checkpoint = config.official_checkpoint("uniad")
    request = CollectionRequest(
        root=root, output_dir=tmp_path / "runtime", results_dir=tmp_path / "results",
        route_id="6502", repeat=0, profile=get_stage_profile("validation"),
        route_xml=config.require_route_xml("a"), checkpoint_path=checkpoint,
        controller="uniad", port=3719, tm_port=8719,
        map_override="/Game/Carla/Maps/Town12/Town12",
        project_seed=config.project_seed)
    invocation = UniADCollector().worker_invocation(request, tmp_path / "results")
    assert invocation.environment["UNIAD_CHECKPOINT"] == str(checkpoint)
    assert invocation.environment["ONSITE_DRIVE_MODE"] == "uniad"


def test_shadow_collection_enables_explicit_takeover_mode(tmp_path):
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    config = ProjectConfig.load(root)
    base = CollectionRequest(
        root=root, output_dir=tmp_path / "runtime", results_dir=tmp_path / "results",
        route_id="6502", repeat=0, profile=get_stage_profile("validation"),
        route_xml=config.require_route_xml("a"),
        checkpoint_path=config.official_checkpoint("uniad"), controller="uniad",
        port=3719, tm_port=8719,
        map_override="/Game/Carla/Maps/Town12/Town12",
        project_seed=config.project_seed, teacher_shadow_mode="observe",
        collect_data=True)
    base = __import__("dataclasses").replace(base, takeover_mode="teacher_2s")
    invocation = UniADCollector().worker_invocation(base, tmp_path / "results")
    assert invocation.environment["ONSITE_TAKEOVER_MODE"] == "teacher_2s"
    assert json.loads(invocation.environment["ONSITE_SUPERVISION_CONFIG"])["enabled"] is False
    with_supervision = replace(base, collect_supervision=True)
    invocation = UniADCollector().worker_invocation(with_supervision, tmp_path / "results")
    assert json.loads(invocation.environment["ONSITE_SUPERVISION_CONFIG"])["enabled"] is True
    assert "ONSITE_TEACHER_CANDIDATE_MODE" not in invocation.environment
    assert invocation.environment["ONSITE_TEACHER_SHADOW_VERSION"] == "teacher_v4_multimodal"
    without_capture = replace(base, collect_data=False)
    invocation = UniADCollector().worker_invocation(without_capture, tmp_path / "results")
    assert "ONSITE_TEACHER_CANDIDATE_MODE" not in invocation.environment
    assert "ONSITE_TEACHER_PROPOSAL" not in invocation.environment


def test_dry_run_seed_plan_matches_project_and_stage_without_writing(
        capsys, tmp_path):
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    project = ProjectConfig.load(root)
    stamp = "20260101T000000Z"
    args = ["--root", str(root), "--source", "a", "--route-id", "6502",
            "--repeat", "43", "--timestamp", stamp, "--dry-run"]
    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["planned_seed_manifest"] == build_seed_manifest(
        project.project_seed, "6502", 43)
    expected = root / "experiments/validation/a/RouteScenario_6502" / (
        stamp + "__validation__uniad__a__RouteScenario_6502__closed_loop_shadow__r43")
    assert not expected.exists()

    assert len(plan["config_sources"]) == 5
    assert len(plan["config_bundle_sha256"]) == 64
    assert not expected.exists()


def test_no_collection_still_requires_applied_seed_record(
        tmp_path, monkeypatch):
    class FakeCollector(ClosedLoopCollector):
        def worker_invocation(self, request, result_dir):
            return WorkerInvocation(("worker",), {}, tmp_path / "metric.jsonl")

        def build_episode(self, request, metric, raw_root):
            raise AssertionError("no-collect evaluation must not build an episode")

    monkeypatch.setattr(
        "src.onsite_common.collection.closed_loop.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0))
    run = tmp_path / "runtime"
    run.mkdir()
    results = tmp_path / "results"
    results.mkdir()
    (tmp_path / "metric.jsonl").write_text("{}\n", encoding="utf-8")
    result_file = results / "result.json"
    result_file.write_text(json.dumps({"entry_status": "Finished",
        "eligible": True, "_checkpoint": {"records": [
        {"status": "Completed"}]}}), encoding="utf-8")
    manifest = build_seed_manifest(17, "6502")
    seed_path = write_seed_manifest(run / "seed_manifest.json", manifest)
    request = CollectionRequest(
        root=tmp_path, output_dir=run, results_dir=results, route_id="6502",
        repeat=0, profile=get_stage_profile("validation"),
        project_seed=17, collect_data=False)
    collector = FakeCollector()
    with pytest.raises(FileNotFoundError, match="process seed application record missing"):
        collector.collect(request, manifest)
    application = {
        "schema_version": "applied_seeds_v1",
        "seed_manifest": str(seed_path.resolve()),
        "python_hash_seed": manifest["environment_seed"],
        "process_rng": {"python_random": manifest["scenario_seed"],
                        "numpy": manifest["numpy_seed"], "torch": manifest["torch_seed"]},
        "torch_determinism": {},
        "traffic_manager_seed": manifest["traffic_manager_seed"],
        "traffic_manager_application": "passed_to_official_leaderboard_cli",
        "weather_randomization_seed_application": "not_applied_fixed_route_xml_weather",
    }
    applied = run / "applied_seeds.json"
    applied.write_text(json.dumps(application), encoding="utf-8")
    assert collector.collect(request, manifest)["raw_episode"] is None
    (tmp_path / "metric.jsonl").unlink()
    # The manual's unmodified FP32 agent has no project metric sidecar; seed
    # application and evaluator result still gate a no-collect official run.
    assert collector.collect(request, manifest)["control_authority"] == request.controller
    teacher_request = replace(request, controller="teacher")
    assert collector.collect(teacher_request, manifest)["control_authority"] == "teacher"
    result_file.write_text(json.dumps({"entry_status": "Finished",
        "eligible": True, "_checkpoint": {"records": [
        {"status": "Failed - Agent crashed"}]}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="lacks a scored driving outcome"):
        collector.collect(teacher_request, manifest)
    result_file.write_text(json.dumps({"entry_status": "Finished",
        "eligible": True, "_checkpoint": {"records": [
        {"status": "Completed"}]}}), encoding="utf-8")
    application["traffic_manager_seed"] += 1
    applied.write_text(json.dumps(application), encoding="utf-8")
    with pytest.raises(ValueError, match="CARLA seed application differs"):
        collector.collect(teacher_request, manifest)


def test_scored_failed_route_survives_worker_cleanup_failure(tmp_path, monkeypatch):
    class FakeCollector(ClosedLoopCollector):
        def worker_invocation(self, request, result_dir):
            return WorkerInvocation(("worker",), {}, tmp_path / "metric.jsonl")

        def build_episode(self, request, metric, raw_root):
            raise AssertionError("scored no-collect route must not build an episode")

    monkeypatch.setattr(
        "src.onsite_common.collection.closed_loop.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=2))
    run = tmp_path / "runtime"
    results = tmp_path / "results"
    run.mkdir()
    results.mkdir()
    (results / "result.json").write_text(json.dumps({
        "entry_status": "Finished", "eligible": True,
        "_checkpoint": {"records": [{
            "status": "Failed - Agent got blocked",
            "scores": {"score_route": 72.95, "score_penalty": 0.128907,
                       "score_composed": 9.403737}}]}}), encoding="utf-8")
    (run / "infrastructure_failure_v1.pending.json").write_text(json.dumps({
        "schema_version": "closed_loop_infrastructure_failure_v1",
        "retryable": True, "reason": "carla_exited_after_scoring",
        "route_id": "6502", "carla_port": 3719,
        "traffic_manager_port": 8719, "identity_evidence": "carla.log"}),
        encoding="utf-8")
    manifest = build_seed_manifest(17, "6502")
    seed_path = write_seed_manifest(run / "seed_manifest.json", manifest)
    (run / "applied_seeds.json").write_text(json.dumps({
        "schema_version": "applied_seeds_v1",
        "seed_manifest": str(seed_path.resolve()),
        "python_hash_seed": manifest["environment_seed"],
        "process_rng": {"python_random": manifest["scenario_seed"],
                        "numpy": manifest["numpy_seed"], "torch": manifest["torch_seed"]},
        "torch_determinism": {},
        "traffic_manager_seed": manifest["traffic_manager_seed"],
        "traffic_manager_application": "passed_to_official_leaderboard_cli",
        "weather_randomization_seed_application": "not_applied_fixed_route_xml_weather"
    }), encoding="utf-8")
    request = CollectionRequest(
        root=tmp_path, output_dir=run, results_dir=results, route_id="6502",
        repeat=0, profile=get_stage_profile("validation"), project_seed=17,
        collect_data=False)

    result = FakeCollector().collect(request, manifest)

    assert result["route_status"] == "Failed - Agent got blocked"
    assert result["worker_exit"]["scored_with_cleanup_warning"] is True
    assert (run / "infrastructure_failure_v1.json").is_file()
    assert not (run / "infrastructure_failure_v1.pending.json").exists()


def test_single_teacher_version_uses_pinned_backend_and_rejects_retired_versions(capsys):
    assert main(["--source", "a", "--route-id", "6502", "--drive-mode", "teacher",
                 "--teacher-version", "teacher_v4_multimodal", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["teacher_version"] == "teacher_v4_multimodal"
    assert plan["teacher_control_backend_version"] == "teacher_v4_multimodal"
    assert plan["teacher_candidate_generator_version"] == "teacher_v4_multimodal"
    assert main(["--source", "a", "--route-id", "6502", "--drive-mode", "shadow",
                 "--dry-run"]) == 0
    default_plan = json.loads(capsys.readouterr().out)
    assert default_plan["teacher_version"] == "teacher_v4_multimodal"
    with pytest.raises(ValueError, match="unknown Teacher version"):
        main(["--source", "a", "--route-id", "6502", "--drive-mode", "teacher",
              "--teacher-version", "removed_teacher", "--dry-run"])


def test_original_fp32_uses_official_no_capture_contract(capsys):
    args = ["--source", "a", "--route-id", "6502", "--drive-mode", "uniad",
            "--variant", "original_fp32", "--dry-run", "--timestamp", "20260101T000010Z"]
    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["runner_variant"] == "original_fp32"
    assert plan["collect_data"] is False
    with pytest.raises(ValueError, match="cannot collect posttraining raw"):
        main([*args, "--collect-data"])


def test_series_child_command_dry_run_claim_matches_parent_semantic_identity(capsys):
    from pathlib import Path
    from src.onsite_common.experiments.identity import RunIdentity, RunPaths
    from src.onsite_common.runtime.closed_loop import _semantic_scene
    from src.onsite_common.runtime.closed_loop_series import _command

    root = Path(__file__).resolve().parents[1]
    config = ProjectConfig.load(root)
    route = _route(config.require_route_xml("a"), "6502")
    scene = _semantic_scene(route, "a", "uniad")
    assert scene == "a_uniad_6502_" + route["scenario_families"][0]
    identity = RunIdentity.create("validation", "a", scene,
                                  "20260916T000000Z", "uniad",
                                  "series_20260916T000000Z_a0", 0,
                                  batch_id="20260916T000000Z")
    runtime = config.runtime
    request = {
        "stage": "validation", "source": "a", "drive_mode": "uniad",
        "repeat": 0, "episode_role": "evaluation",
        "runtime": {
            "carla": runtime["carla_port"],
            "traffic_manager": runtime["traffic_manager_port"],
            "carla_gpu": runtime["carla_gpu"],
            "model_gpu": runtime["model_gpu"],
            "timeout_seconds": runtime["timeout_seconds"],
        },
        "route_pool": None, "variant": None, "teacher_version": None,
        "checkpoint": None, "candidate_record": None,
        "collect_data": False, "require_training_ready": False,
    }
    command = _command(root, request, "6502", identity)
    assert command[command.index("--scene") + 1] == identity.scene
    assert main(["--root", str(root), *command[2:], "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["identity"]["scene"] == identity.scene
    assert plan["identity"]["experiment_id"] == identity.experiment_id
    assert plan["identity"]["batch_id"] == identity.batch_id
    assert plan["paths"] == RunPaths.for_identity(root, identity).as_relative_paths()
    assert not (root / plan["paths"]["record_dir"]).exists()


def test_child_rejects_wrong_semantic_scene_before_reserving(capsys):
    from src.onsite_common.runtime.closed_loop import _semantic_scene
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    config = ProjectConfig.load(root)
    route = _route(config.require_route_xml("a"), "6502")
    expected = _semantic_scene(route, "a", "uniad")
    wrong = expected.replace("6502", "6504")
    with pytest.raises(ValueError, match="--scene differs from verified"):
        main(["--root", str(root), "--source", "a", "--route-id", "6502",
              "--drive-mode", "uniad", "--scene", wrong,
              "--timestamp", "20260916T000001Z", "--dry-run"])
    assert not capsys.readouterr().out


def test_b2d_named_pool_semantic_scene_dry_run_uses_verified_family(capsys):
    from pathlib import Path
    from src.onsite_common.runtime.closed_loop import _semantic_scene

    root = Path(__file__).resolve().parents[1]
    config = ProjectConfig.load(root)
    route = _route(config.require_route_xml("b2d"), "24041")
    scene = _semantic_scene(route, "b2d", "uniad")
    assert scene == "b2d_uniad_24041_HighwayExit"
    assert main(["--root", str(root), "--stage", "stage1", "--source", "b2d",
                 "--route-id", "24041", "--route-pool", "uniad_27_train",
                 "--drive-mode", "uniad", "--no-collect-data", "--scene", scene,
                 "--timestamp", "20260916T000003Z", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["identity"]["scene"] == scene
    assert plan["route_pool"]["model"] == "uniad"
    assert plan["route"]["route_id"] == "24041"
    assert not (root / plan["paths"]["record_dir"]).exists()
