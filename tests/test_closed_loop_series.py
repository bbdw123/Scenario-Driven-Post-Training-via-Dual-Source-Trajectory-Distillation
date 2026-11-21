"""Batch lifecycle: real routing policy with a fake child, never a fake CARLA score."""
import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from src.onsite_common.runtime import closed_loop_series as series


def _request(root):
    return {
        "schema_version": series.SCHEMA, "root": str(root),
        "stage": "stage1", "source": "b2d",
        "routes": [{"route_id": "1711", "town": "Town12",
                    "scenario_families": ["ParkingCutIn"]},
                   {"route_id": "24759", "town": "Town05",
                    "scenario_families": ["ParkingCutIn"]}],
        "drive_mode": "shadow", "repeat": 0, "episode_role": "evaluation",
        "variant": None, "teacher_version": None, "checkpoint": None,
        "checkpoint_sha256": None, "candidate_record": None,
        "collect_data": None, "require_training_ready": False,
        "infra_retries": 1,
        "runtime": {"carla": 39171, "traffic_manager": 39172,
                    "carla_gpu": 0, "model_gpu": 1, "timeout_seconds": 1800},
        "config_bundle_sha256": "a" * 64, "route_xml_sha256": "b" * 64,
        "route_pool": None, "route_pool_manifest_sha256": None,
    }


def _args(root, *, dry_run=False, resume=False):
    return SimpleNamespace(
        root=root, series_id="series_test_v1", resume=resume, dry_run=dry_run,
        pause_after=None, retry_deferred=False, deferred_route_ids=None,
    )


def _setup(monkeypatch, root):
    request = _request(root)
    config = SimpleNamespace(collection_storage={"min_free_bytes": 1})
    monkeypatch.setattr(series.ProjectConfig, "load", lambda _: config)
    monkeypatch.setattr(series, "_request", lambda *unused: request)
    monkeypatch.setattr(series, "_require_clean_git_snapshot", lambda *unused, **kwargs: "a" * 40)
    monkeypatch.setattr(series, "_assert_quiescent", lambda *unused, **kwargs: None)
    monkeypatch.setattr(series, "_verify_terminal", lambda *unused: "PASS")
    monkeypatch.setattr(series.subprocess, "check_output",
                        lambda *unused, **kwargs: "a" * 40)
    return request


def _write_marker(root, command):
    flags = dict(zip(command[2::2], command[3::2]))
    route = flags["--route-id"]
    timestamp = flags["--timestamp"]
    purpose = flags["--purpose"]
    from src.onsite_common.experiments.identity import RunIdentity, RunPaths
    scene = flags["--scene"]
    assert scene == "b2d_uniad_{}_ParkingCutIn".format(route)
    identity = RunIdentity.create("stage1", "b2d", scene,
                                  timestamp, "uniad", purpose, 0,
                                  batch_id=flags["--batch-id"])
    paths = RunPaths.for_identity(root, identity)
    paths.reserve("a" * 64, "b2d_proxy")
    runtime = paths.active_dir
    raw = paths.raw_episode_dir
    raw.mkdir(parents=True)
    (raw / "partial_sensor.bin").write_bytes(b"crashed-attempt-only")
    stage = paths.raw_root / ".collecting" / (identity.experiment_id + ".crashfake")
    stage.mkdir(parents=True)
    (stage / "partial_sensor.bin").write_bytes(b"unfinished-jpeg")
    (runtime / "infrastructure_failure_v1.json").write_text(json.dumps({
        "schema_version": "closed_loop_infrastructure_failure_v1",
        "reason": "owned_carla_process_exited", "retryable": True,
        "route_id": route, "carla_port": 39171, "traffic_manager_port": 39172,
        "identity_evidence": "owned /proc starttime matched",
    }), encoding="utf-8")
    return paths


def test_serial_batch_retries_only_verified_ue4_exit(tmp_path, monkeypatch):
    request = _setup(monkeypatch, tmp_path)
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        route = command[command.index("--route-id") + 1]
        if route == "1711" and len(calls) == 1:
            _write_marker(tmp_path, command)
            return 139, False
        return 0, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    assert not (tmp_path / "state").exists()
    assert series.run(_args(tmp_path)) == 0
    progress = json.loads((tmp_path / "state/closed_loop_series/series_test_v1/progress.json").read_text())
    assert [entry["status"] for entry in progress["routes"]["1711"]["attempts"]] == [
        "UE4_CRASH", "PASS"]
    assert len(progress["routes"]["24759"]["attempts"]) == 1
    assert len(calls) == 3
    retired = progress["routes"]["1711"]["attempts"][0]["retirement"]
    assert retired["experiment_retired"] is True
    assert retired["raw_fragment_retired"] is True
    assert retired["staging_fragments_retired"] == 1
    evidence = json.loads((tmp_path / retired["evidence_relpath"] / "evidence.json").read_text())
    assert len(evidence["retired_unfinalized_staging"]) == 1
    assert not (tmp_path / evidence["retired_unfinalized_staging"][0]).exists()
    assert not (tmp_path / progress["routes"]["1711"]["attempts"][0]["experiment_relpath"]).exists()
    assert (tmp_path / retired["evidence_relpath"] / "evidence.json").is_file()
    # A completed batch can be resumed without rerunning either route.
    assert series.run(_args(tmp_path, resume=True)) == 0
    assert len(calls) == 3
    assert request["routes"][0]["town"] == "Town12"


def test_agent_failure_is_not_retried_and_later_route_not_launched(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        return 2, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    with pytest.raises(RuntimeError, match="status=FAILED"):
        series.run(_args(tmp_path))
    progress = json.loads((tmp_path / "state/closed_loop_series/series_test_v1/progress.json").read_text())
    assert len(calls) == 1
    assert progress["routes"]["1711"]["status"] == "FAILED"
    assert progress["routes"]["24759"]["status"] == "PENDING"



def test_agent_exception_with_later_ue4_exit_is_not_retried(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        paths = _write_marker(tmp_path, command)
        result = paths.experiment_dir / "results/result.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps({
            "entry_status": "Finished",
            "_checkpoint": {"records": [{"status": "Failed - Agent crashed"}]},
        }), encoding="utf-8")
        return 2, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    with pytest.raises(RuntimeError, match="status=FAILED"):
        series.run(_args(tmp_path))
    progress = json.loads((tmp_path / "state/closed_loop_series/series_test_v1/progress.json").read_text())
    attempt = progress["routes"]["1711"]["attempts"][0]
    assert len(calls) == 1
    assert attempt["status"] == "FAILED"
    assert (tmp_path / attempt["experiment_relpath"] / "results/result.json").is_file()
    assert progress["routes"]["24759"]["status"] == "PENDING"


def test_invalid_crash_marker_never_triggers_retry(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "infrastructure_failure_v1.json").write_text(json.dumps({
        "schema_version": "closed_loop_infrastructure_failure_v1",
        "reason": "owned_carla_process_exited", "retryable": True,
        "route_id": "1711", "carla_port": 39171, "traffic_manager_port": 39172,
        "identity_evidence": "",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid task-owned UE4"):
        series._infra_marker(runtime, "1711", _request(tmp_path))


def test_dry_run_does_not_allocate_series_artifacts(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    assert series.run(_args(tmp_path, dry_run=True)) == 0
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "reports").exists()


def test_full_training_pool_can_pause_after_two_and_resume_without_replay(tmp_path, monkeypatch):
    request = _setup(monkeypatch, tmp_path)
    request["routes"].append({"route_id": "2509", "town": "Town12",
                              "scenario_families": ["ConstructionObstacle"]})
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        return 0, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    args = _args(tmp_path)
    args.pause_after = 2
    assert series.run(args) == 0
    progress = json.loads((tmp_path / "state/closed_loop_series/series_test_v1/progress.json").read_text())
    assert progress["status"] == "PAUSED"
    assert len(calls) == 2
    resumed = _args(tmp_path, resume=True)
    assert series.run(resumed) == 0
    assert len(calls) == 3
    assert request["routes"][2]["route_id"] == "2509"


def test_parent_interrupt_requests_owned_child_session_shutdown(tmp_path, monkeypatch):
    calls = []

    class Child:
        pid = 45123
        returncode = None
        def __init__(self, *unused, **kwargs):
            assert kwargs["start_new_session"] is True
        def wait(self, timeout=None):
            if timeout is None:
                raise KeyboardInterrupt()
            calls.append(("wait", timeout))
            self.returncode = 143
            return 143
        def poll(self):
            return self.returncode

    monkeypatch.setattr(series.subprocess, "Popen", Child)
    monkeypatch.setattr(series.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(series.os, "killpg",
                        lambda pid, sig: calls.append(("signal", pid, sig)))
    code, interrupted = series._run_child(tmp_path, ["owned-worker"], tmp_path / "attempt.log")
    assert interrupted is True and code == 143
    assert calls[0] == ("signal", 45123, series.signal.SIGTERM)
    assert calls[1] == ("wait", 90)


def test_task_carla_stopped_status_is_exit_one_not_zero(tmp_path, monkeypatch):
    root = tmp_path
    runtime = root / "runtime"
    (runtime / "carla").mkdir(parents=True)
    monkeypatch.setattr(series.subprocess, "run", lambda *unused, **kwargs:
                        subprocess.CompletedProcess([], 1, "HEADLESS_CARLA_STATUS=STOPPED port=39171 display=:40171"))
    series._assert_quiescent(root, runtime, 39171, 39172, 0, seconds=1)
    monkeypatch.setattr(series.subprocess, "run", lambda *unused, **kwargs:
                        subprocess.CompletedProcess([], 2, "HEADLESS_CARLA_STATUS=PARTIAL carla_live=1"))
    with pytest.raises(RuntimeError, match="not conclusively stopped"):
        series._assert_quiescent(root, runtime, 39171, 39172, 0, seconds=1)


def test_finalized_raw_blocks_crash_fragment_retirement(tmp_path):
    from src.onsite_common.experiments.identity import RunIdentity, RunPaths
    identity = RunIdentity.create("stage1", "b2d", "b2d_uniad_1711_ParkingCutIn",
                                  "20260916T000000Z", "uniad", "series_gate_a0", 0,
                                  batch_id="series_gate")
    paths = RunPaths.for_identity(tmp_path, identity)
    paths.reserve("a" * 64, "b2d_proxy")
    (paths.active_dir / "infrastructure_failure_v1.json").write_text("{}")
    paths.raw_episode_dir.mkdir(parents=True)
    (paths.raw_episode_dir / "manifest.json").write_text(
        json.dumps({"status": "complete", "episode_id": identity.experiment_id}))
    state = tmp_path / "state/closed_loop_series/series_gate"
    state.mkdir(parents=True)
    with pytest.raises(ValueError, match="finalized raw episode"):
        series._retire_crashed_attempt(tmp_path, state, paths, "1711", 0,
                                       "b2d_uniad_1711_ParkingCutIn")
    assert paths.experiment_dir.exists()
    assert paths.raw_episode_dir.exists()


def test_owned_carla_shutdown_is_waited_before_classifying_cleanup_failure(
        tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    (runtime / "carla").mkdir(parents=True)
    statuses = iter((
        subprocess.CompletedProcess([], 0, "HEADLESS_CARLA_STATUS=RUNNING pid=42 "),
        subprocess.CompletedProcess([], 1, "HEADLESS_CARLA_STATUS=STOPPED port=39171 "),
    ))
    monkeypatch.setattr(series.subprocess, "run", lambda *unused, **kwargs: next(statuses))
    monkeypatch.setattr(series, "_port_free", lambda port: True)
    monkeypatch.setattr(series.time, "sleep", lambda seconds: None)
    series._assert_quiescent(tmp_path, runtime, 39171, 39172, 0, seconds=2)


def test_owned_xvfb_partial_shutdown_is_reconciled(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    (runtime / "carla").mkdir(parents=True)
    calls = []

    statuses = iter((
        "HEADLESS_CARLA_STATUS=PARTIAL carla_live=0 xvfb_live=1 "
        "stale_pid=1 port=39171 display=:40171",
        "HEADLESS_CARLA_STATUS=STOPPED port=39171 display=:40171",
    ))

    def fake_run(command, *unused, **kwargs):
        calls.append(command[2])
        if command[2] == "status":
            return subprocess.CompletedProcess(command, 2 if len(calls) == 1 else 1, next(statuses))
        if command[2] == "stop":
            return subprocess.CompletedProcess(
                command, 0, "HEADLESS_CARLA_STOP=PASS port=39171")
        raise AssertionError(command)

    monkeypatch.setattr(series.subprocess, "run", fake_run)
    monkeypatch.setattr(series, "_port_free", lambda port: True)
    monkeypatch.setattr(series.time, "sleep", lambda seconds: None)
    series._assert_quiescent(tmp_path, runtime, 39171, 39172, 0, seconds=2)
    assert calls == ["status", "stop", "status"]


def test_owned_rpc_disappearing_during_shutdown_is_waited(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    (runtime / "carla").mkdir(parents=True)
    statuses = iter((
        subprocess.CompletedProcess([], 2,
            "HEADLESS_CARLA_STATUS=DEGRADED reason=rpc_unreachable pid=42 port=39171 display=:40171"),
        subprocess.CompletedProcess([], 1, "HEADLESS_CARLA_STATUS=STOPPED port=39171 "),
    ))
    monkeypatch.setattr(series.subprocess, "run", lambda *unused, **kwargs: next(statuses))
    monkeypatch.setattr(series, "_port_free", lambda port: True)
    monkeypatch.setattr(series.time, "sleep", lambda seconds: None)
    series._assert_quiescent(tmp_path, runtime, 39171, 39172, 0, seconds=2)


def test_registered_failed_route_is_terminal_and_scored(tmp_path):
    run = tmp_path / "experiments/stage1/b2d/series_test/RouteScenario_1711/exp1"
    (run / "report/closed_loop_scores").mkdir(parents=True)
    (run / "results").mkdir()
    (run / "report/summary.json").write_text(json.dumps({
        "status": "PASS", "experiment_id": "exp1",
        "route_status": "Failed - Agent got blocked",
        "official_score_state": "evaluated_partial_route",
        "official_score": 42.0}))
    (run / "results/result.json").write_text(json.dumps({
        "entry_status": "Finished", "eligible": True,
        "_checkpoint": {"records": [{"status": "Failed - Agent got blocked",
                                     "scores": {"score_route": 70.0,
                                                "score_penalty": 0.8,
                                                "score_composed": 56.0}}]}}))
    for namespace, value in (("b2d_proxy", 56.0), ("competition_v1", 42.0)):
        (run / "report/closed_loop_scores" / (namespace + ".json")).write_text(json.dumps({
            "evaluator_namespace": namespace,
            "result_kind": "actual_closed_loop_partial",
            "score_status": "evaluated_partial_route",
            "total_score": value}))
    attempt = {"experiment_relpath": str(run.relative_to(tmp_path)),
               "experiment_id": "exp1"}
    assert series._verify_terminal(tmp_path, attempt, False) == "SCORED_FAILED"
    (run / "report/closed_loop_scores/competition_v1.json").write_text(json.dumps({
        "evaluator_namespace": "competition_v1",
        "result_kind": "actual_closed_loop_partial",
        "score_status": "evaluated_partial_route",
        "total_score": None}))
    with pytest.raises(ValueError, match="route scorecard"):
        series._verify_terminal(tmp_path, attempt, False)


def test_pending_infrastructure_marker_is_promoted_after_quiescence(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "infrastructure_failure_v1.pending.json").write_text(json.dumps({
        "schema_version": "closed_loop_infrastructure_failure_v1",
        "retryable": True, "reason": "carla_exited_after_scoring",
        "identity_evidence": "carla.log", "route_id": "1711",
        "carla_port": 39171, "traffic_manager_port": 39172}),
        encoding="utf-8")

    marker = series._infra_marker(runtime, "1711", _request(tmp_path))

    assert marker["reason"] == "carla_exited_after_scoring"
    assert (runtime / "infrastructure_failure_v1.json").is_file()
    assert not (runtime / "infrastructure_failure_v1.pending.json").exists()


def _progress(root):
    return json.loads((root / "state/closed_loop_series/series_test_v1/progress.json").read_text())


def _missing(root):
    return json.loads((root / "experiments/stage1/b2d/series_test_v1/missing_scenes.json").read_text())


def _report(root):
    return json.loads((root / "reports/closed_loop_series/stage1/b2d/series_test_v1/summary.json").read_text())


def test_exhausted_verified_crash_is_deferred_then_later_recovers_same_batch(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        route = command[command.index("--route-id") + 1]
        if route == "1711" and len(calls) <= 2:
            _write_marker(root, command)
            return 139, False
        return 0, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    assert series.run(_args(tmp_path)) == 0
    progress = _progress(tmp_path)
    assert progress["status"] == "PASS_WITH_DEFERRED"
    assert progress["deferred_route_count"] == 1
    assert progress["deferred_route_ids"] == ["1711"]
    assert progress["routes"]["1711"]["status"] == "DEFERRED_UE4_CRASH"
    assert progress["routes"]["24759"]["status"] == "PASS"
    assert [command[command.index("--route-id") + 1] for command in calls] == [
        "1711", "1711", "24759"]
    assert [attempt["status"] for attempt in progress["routes"]["1711"]["attempts"]] == [
        "UE4_CRASH", "UE4_CRASH_EXHAUSTED"]
    for attempt in progress["routes"]["1711"]["attempts"]:
        assert "/b2d_uniad_1711_ParkingCutIn/" in attempt["experiment_relpath"]
        assert not (tmp_path / attempt["experiment_relpath"]).exists()
        evidence_dir = tmp_path / attempt["retirement"]["evidence_relpath"]
        assert (evidence_dir / "infrastructure_failure_v1.json").is_file()
        evidence = json.loads((evidence_dir / "evidence.json").read_text())
        assert "/b2d_uniad_1711_ParkingCutIn/episodes/" in evidence["retired_unfinalized_raw"]
    missing = _missing(tmp_path)
    assert missing["batch_id"] == "series_test_v1"
    assert missing["request_sha256"] == progress["request_sha256"]
    assert missing["missing_scenes"] == [{
        "route_id": "1711", "scene": "b2d_uniad_1711_ParkingCutIn", "town": "Town12",
        "attempt_ids": [attempt["experiment_id"] for attempt in progress["routes"]["1711"]["attempts"]],
        "reason": "owned_carla_process_exited", "data_status": "no_data",
        "last_marker_sha256": progress["routes"]["1711"]["attempts"][-1]["infrastructure_marker_sha256"],
    }]
    assert _report(tmp_path)["deferred_route_ids"] == ["1711"]
    assert _report(tmp_path)["routes"][0]["scene"] == "b2d_uniad_1711_ParkingCutIn"
    assert series.run(_args(tmp_path, resume=True)) == 0
    assert len(calls) == 3

    retry = _args(tmp_path, resume=True)
    retry.retry_deferred = True
    assert series.run(retry) == 0
    progress = _progress(tmp_path)
    assert progress["status"] == "PASS"
    assert progress["deferred_route_count"] == 0
    assert progress["routes"]["1711"]["status"] == "PASS"
    assert [attempt["index"] for attempt in progress["routes"]["1711"]["attempts"]] == [0, 1, 2]
    assert progress["routes"]["1711"]["attempts"][2]["experiment_id"] not in {
        attempt["experiment_id"] for attempt in progress["routes"]["1711"]["attempts"][:2]}
    assert calls[3][calls[3].index("--batch-id") + 1] == "series_test_v1"
    assert calls[3][calls[3].index("--repeat") + 1] == "0"
    assert len(calls) == 4
    assert _missing(tmp_path)["missing_scenes"] == []
    assert _report(tmp_path)["status"] == "PASS"
    assert _report(tmp_path)["request_sha256"] == progress["request_sha256"]


def test_repeated_crashes_stay_queued_with_one_immediate_retry_per_window(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        route = command[command.index("--route-id") + 1]
        if route == "1711":
            _write_marker(root, command)
            return 139, False
        return 0, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    assert series.run(_args(tmp_path)) == 0
    retry = _args(tmp_path, resume=True)
    retry.retry_deferred = True
    assert series.run(retry) == 0
    progress = _progress(tmp_path)
    assert progress["status"] == "PASS_WITH_DEFERRED"
    assert progress["deferred_route_ids"] == ["1711"]
    assert len(progress["routes"]["1711"]["attempts"]) == 4
    assert [attempt["status"] for attempt in progress["routes"]["1711"]["attempts"]] == [
        "UE4_CRASH", "UE4_CRASH_EXHAUSTED", "UE4_CRASH", "UE4_CRASH_EXHAUSTED"]
    assert len(progress["routes"]["24759"]["attempts"]) == 1
    assert len(calls) == 5
    assert len(_missing(tmp_path)["missing_scenes"][0]["attempt_ids"]) == 4
    assert _report(tmp_path)["deferred_route_count"] == 1


def test_targeted_deferred_retry_rejects_wrong_target_and_leaves_others_queued(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []
    crashed_initially = {"1711", "24759"}

    def fake_child(root, command, log):
        calls.append(command)
        route = command[command.index("--route-id") + 1]
        attempt = int(command[command.index("--purpose") + 1].rsplit("_a", 1)[1])
        if route in crashed_initially and attempt < 2:
            _write_marker(root, command)
            return 139, False
        return 0, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    assert series.run(_args(tmp_path)) == 0
    assert _progress(tmp_path)["deferred_route_ids"] == ["1711", "24759"]
    wrong = _args(tmp_path, resume=True)
    wrong.retry_deferred = True
    wrong.deferred_route_ids = ["not_in_batch"]
    with pytest.raises(ValueError, match="not queued"):
        series.run(wrong)
    assert len(calls) == 4
    without_retry = _args(tmp_path, resume=True)
    without_retry.deferred_route_ids = ["1711"]
    with pytest.raises(ValueError, match="requires --retry-deferred"):
        series.run(without_retry)
    selected = _args(tmp_path, resume=True)
    selected.retry_deferred = True
    selected.deferred_route_ids = ["1711"]
    assert series.run(selected) == 0
    assert len(calls) == 5
    assert _progress(tmp_path)["deferred_route_ids"] == ["24759"]
    assert [row["route_id"] for row in _missing(tmp_path)["missing_scenes"]] == ["24759"]
    stale_target = _args(tmp_path, resume=True)
    stale_target.retry_deferred = True
    stale_target.deferred_route_ids = ["1711"]
    with pytest.raises(ValueError, match="not queued"):
        series.run(stale_target)


def test_resume_rejects_tampered_existing_report_before_retry(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        if command[command.index("--route-id") + 1] == "1711":
            _write_marker(root, command)
            return 139, False
        return 0, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    assert series.run(_args(tmp_path)) == 0
    path = tmp_path / "reports/closed_loop_series/stage1/b2d/series_test_v1/summary.json"
    payload = json.loads(path.read_text())
    payload["request_sha256"] = "f" * 64
    path.write_text(json.dumps(payload))
    retry = _args(tmp_path, resume=True)
    retry.retry_deferred = True
    with pytest.raises(ValueError, match="report identity/request SHA"):
        series.run(retry)
    assert len(calls) == 3


def test_zero_immediate_retries_defers_after_one_verified_crash(tmp_path, monkeypatch):
    request = _setup(monkeypatch, tmp_path)
    request["infra_retries"] = 0
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        if command[command.index("--route-id") + 1] == "1711" and len(calls) == 1:
            _write_marker(root, command)
            return 139, False
        return 0, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    assert series.run(_args(tmp_path)) == 0
    assert [attempt["status"] for attempt in _progress(tmp_path)["routes"]["1711"]["attempts"]] == [
        "UE4_CRASH_EXHAUSTED"]
    assert len(calls) == 2
    retry = _args(tmp_path, resume=True)
    retry.retry_deferred = True
    assert series.run(retry) == 0
    assert len(calls) == 3
    assert _progress(tmp_path)["status"] == "PASS"


def test_wrong_owner_marker_stops_batch_and_is_never_queued(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []

    def fake_child(root, command, log):
        calls.append(command)
        _write_marker(root, command)
        flags = dict(zip(command[2::2], command[3::2]))
        from src.onsite_common.experiments.identity import RunIdentity, RunPaths
        identity = RunIdentity.create("stage1", "b2d", "b2d_uniad_1711_ParkingCutIn",
                                      flags["--timestamp"], "uniad", flags["--purpose"], 0,
                                      batch_id=flags["--batch-id"])
        marker = RunPaths.for_identity(root, identity).active_dir / "infrastructure_failure_v1.json"
        payload = json.loads(marker.read_text())
        payload["route_id"] = "not_this_route"
        marker.write_text(json.dumps(payload))
        return 139, False

    monkeypatch.setattr(series, "_run_child", fake_child)
    with pytest.raises(ValueError, match="invalid task-owned UE4"):
        series.run(_args(tmp_path))
    progress = _progress(tmp_path)
    assert len(calls) == 1
    assert progress["routes"]["1711"]["status"] == "FAILED"
    assert progress["routes"]["24759"]["status"] == "PENDING"
    assert progress["deferred_route_count"] == 0
    assert _missing(tmp_path)["missing_scenes"] == []


def test_cleanup_failure_after_verified_crash_stops_before_defer_or_next_route(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    calls = []
    quiescent_calls = []

    def fake_child(root, command, log):
        calls.append(command)
        _write_marker(root, command)
        return 139, False

    def fake_quiescent(*unused, **kwargs):
        quiescent_calls.append(1)
        if len(quiescent_calls) == 2:
            raise RuntimeError("owned CARLA port still occupied")

    monkeypatch.setattr(series, "_run_child", fake_child)
    monkeypatch.setattr(series, "_assert_quiescent", fake_quiescent)
    with pytest.raises(RuntimeError, match="owned CARLA port still occupied"):
        series.run(_args(tmp_path))
    progress = _progress(tmp_path)
    assert len(calls) == 1
    assert progress["routes"]["1711"]["status"] == "CLEANUP_FAILED"
    assert progress["routes"]["24759"]["status"] == "PENDING"
    assert progress["deferred_route_count"] == 0
    attempt = progress["routes"]["1711"]["attempts"][0]
    assert (tmp_path / attempt["experiment_relpath"]).exists()


def test_semantic_scene_components_use_frozen_route_family_and_source_model():
    route = {"route_id": "1711", "town": "Town12",
             "scenario_families": ["ParkingCutIn"]}
    request = {"source": "b2d", "drive_mode": "shadow",
               "route_pool_model": "uniad"}
    assert series._scene_component(route, request) == "b2d_uniad_1711_ParkingCutIn"
    request["route_pool_model"] = "vad"
    assert series._scene_component(route, request) == "b2d_uniad_1711_ParkingCutIn"
    request["source"] = "a"
    request["route_pool_model"] = None
    route["scenario_families"] = ["T_Junction"]
    assert series._scene_component(route, request) == "a_uniad_1711_T_Junction"
    request["source"] = "b"
    request["drive_mode"] = "teacher"
    assert series._scene_component(route, request) == "b_teacher_1711_T_Junction"
    request["drive_mode"] = "shadow"
    route["scenario_families"] = ["HighwayExit", "ParkedObstacle"]
    assert series._scene_component(route, request) == "b_uniad_1711_HighwayExit_ParkedObstacle"
    route["scenario_families"] = []
    with pytest.raises(ValueError, match="no scenario family"):
        series._scene_component(route, request)
    route["scenario_families"] = ["?" * 120]
    with pytest.raises(ValueError, match="cannot form"):
        series._scene_component(route, request)


def test_default_series_batch_id_is_utc_timestamp_only(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    _setup(monkeypatch, tmp_path)
    class FrozenDateTime:
        @staticmethod
        def now(tz):
            assert tz == timezone.utc
            return datetime(2026, 9, 16, 0, 1, 2, tzinfo=timezone.utc)

    monkeypatch.setattr(series, "datetime", FrozenDateTime)
    monkeypatch.setattr(series, "_run_child", lambda *unused: (0, False))
    args = _args(tmp_path)
    args.series_id = None
    assert series.run(args) == 0
    batch = "20260916T000102Z"
    assert (tmp_path / "state/closed_loop_series" / batch / "request.json").is_file()
    assert (tmp_path / "experiments/stage1/b2d" / batch / "missing_scenes.json").is_file()
    assert (tmp_path / "reports/closed_loop_series/stage1/b2d" / batch / "summary.json").is_file()


def test_invalid_semantic_family_rejected_before_batch_artifact(tmp_path, monkeypatch):
    request = _setup(monkeypatch, tmp_path)
    request["routes"][0]["scenario_families"] = ["?"]
    with pytest.raises(ValueError, match="cannot form a scene component"):
        series.run(_args(tmp_path))
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "experiments").exists()


def test_complete_staging_blocks_ue4_crash_retirement(tmp_path):
    from src.onsite_common.experiments.identity import RunIdentity, RunPaths
    identity = RunIdentity.create("stage1", "b2d", "b2d_uniad_1711_ParkingCutIn",
                                  "20260916T000001Z", "uniad", "series_gate_a1", 0,
                                  batch_id="series_gate")
    paths = RunPaths.for_identity(tmp_path, identity)
    paths.reserve("a" * 64, "b2d_proxy")
    (paths.active_dir / "infrastructure_failure_v1.json").write_text("{}")
    stage = paths.raw_root / ".collecting" / (identity.experiment_id + ".partial")
    stage.mkdir(parents=True)
    (stage / "manifest.json").write_text(json.dumps({"status": "complete"}))
    state = tmp_path / "state/closed_loop_series/series_gate"
    state.mkdir(parents=True)
    with pytest.raises(ValueError, match="finalized staging episode"):
        series._retire_crashed_attempt(tmp_path, state, paths, "1711", 1,
                                       "b2d_uniad_1711_ParkingCutIn")
    assert stage.exists() and paths.experiment_dir.exists()


def test_takeover_series_uses_generic_child_command(tmp_path):
    from src.onsite_common.experiments.identity import RunIdentity

    args = series.build_parser().parse_args([
        "--source", "b2d", "--route-id", "25318",
        "--drive-mode", "shadow", "--takeover-mode", "teacher_2s",
        "--collect-data"])
    assert args.takeover_mode == "teacher_2s"
    request = _request(tmp_path)
    request.update({
        "routes": [{"route_id": "25318"}],
        "takeover_mode": "teacher_2s",
        "variant": "optimized_tf32",
        "teacher_version": "teacher_v4_multimodal",
        "collect_data": True,
        "collect_supervision": True,
        "blocked_policy_rules_by_route": {
            "25318": {"rule_kind": "collection_default",
                      "agent_blocked_game_seconds": 40}},
    })
    identity = RunIdentity.create(
        "stage1", "b2d", "RouteScenario_25318",
        "20260923T000000Z", "uniad", "capture", 0,
        batch_id="two_scene_pilot")
    command = series._command(tmp_path, request, "25318", identity)
    assert command.count("--takeover-mode") == 1
    assert command[command.index("--takeover-mode") + 1] == "teacher_2s"
    assert command[command.index("--collect-data")] == "--collect-data"
    assert command.count("--collect-supervision") == 1
    assert series._batch_status(request, {
        "routes": {"25318": {"status": "CAPTURED_BLOCKED"}},
    }) == "PASS_WITH_CENSORED"


@pytest.mark.parametrize("status", ["Completed", "Failed - Agent got blocked"])
def test_finished_drive_is_preserved_when_postprocessing_fails(tmp_path, monkeypatch, status):
    _setup(monkeypatch, tmp_path)
    calls, attempts = [], []

    def fake_child(root, command, log):
        calls.append(command)
        paths = _write_marker(root, command)
        attempts.append(paths)
        paths.results_dir.mkdir(exist_ok=True)
        (paths.results_dir / "result.json").write_text(json.dumps({
            "entry_status": "Finished", "eligible": True,
            "_checkpoint": {"records": [{"status": status}]}}))
        return 1, False  # e.g. raw annotation finalizer raises after scoring

    monkeypatch.setattr(series, "_run_child", fake_child)
    with pytest.raises(RuntimeError, match="failed"):
        series.run(_args(tmp_path))
    assert len(calls) == 1
    assert attempts[0].experiment_dir.is_dir()
    assert attempts[0].raw_episode_dir.is_dir()
    assert _progress(tmp_path)["routes"]["1711"]["status"] == "FAILED"
    with pytest.raises(ValueError, match="finished driving evidence"):
        series._retire_crashed_attempt(
            tmp_path, tmp_path / "state/closed_loop_series/series_test_v1",
            attempts[0], "1711", 0, attempts[0].identity.scene)
