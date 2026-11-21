"""Dashboard reads the frozen batch ledger and never averages censored scores."""
from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path

import pytest

from src.onsite_common.experiments.identity import RunIdentity, RunPaths
from src.onsite_common.runtime.series_dashboard import (
    _require_launch_ports, _series_id, _size_bytes, render, snapshot, watch,
)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _run(root: Path, series: str, route_id: str, stamp: str) -> tuple[str, str]:
    identity = RunIdentity.create("stage1", "b2d", "RouteScenario_" + route_id,
                                  stamp, "uniad", "collect", 0, batch_id=series)
    paths = RunPaths.for_identity(root, identity)
    paths.reserve("0" * 64, "b2d_proxy")
    return str(paths.experiment_dir.relative_to(root)), identity.experiment_id


def test_dashboard_size_tolerates_verified_retirement_race(tmp_path: Path, monkeypatch) -> None:
    stream = tmp_path / "sensor_stream_v1/rgb/CAM_BACK"
    stream.mkdir(parents=True)
    stable = stream / "00000001.jpg"
    stable.write_bytes(b"123456")
    retired = stream / "00000002.jpg"
    retired.write_bytes(b"verified-and-retired")
    original_stat = Path.stat

    def stat_after_file_vanishes(path, *args, **kwargs):
        if path == retired:
            path.unlink()
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_after_file_vanishes)
    assert _size_bytes(stream) == 6

    denied = stream / "00000003.jpg"
    denied.write_bytes(b"permission-error")

    def denied_stat(path, *args, **kwargs):
        if path == denied:
            raise PermissionError("denied by test")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied_stat)
    with pytest.raises(PermissionError, match="denied by test"):
        _size_bytes(stream)


@pytest.mark.parametrize("censored_status,result_kind", [
    ("CAPTURED_BLOCKED", "censored_closed_loop"),
])
def test_dashboard_mean_uses_only_completed_numeric_scorecards(
        tmp_path: Path, censored_status: str, result_kind: str) -> None:
    series = "stage1_test"
    pass_run, pass_id = _run(tmp_path, series, "101", "20260915T120000Z")
    censored_run, censored_id = _run(tmp_path, series, "102", "20260915T120100Z")
    for run, score in ((pass_run, {"b2d_proxy": 51.0, "competition_v1": 62.0}),
                       (censored_run, {"b2d_proxy": None, "competition_v1": None})):
        for namespace, total in score.items():
            _write(tmp_path / run / "report/closed_loop_scores" / (namespace + ".json"),
                   {"evaluator_namespace": namespace, "total_score": total,
                    "experiment_id": pass_id if run == pass_run else censored_id,
                    "control_authority": "uniad",
                    "result_kind": "actual_closed_loop" if run == pass_run
                                   else result_kind})
    request = {"stage": "stage1", "source": "b2d", "drive_mode": "shadow",
               "route_pool": "uniad_27_train", "route_pool_model": "uniad",
               "checkpoint": "/checkpoint/official.pth", "checkpoint_sha256": "a" * 64,
               "collect_data": True, "teacher_version": None, "variant": None,
               "routes": [{"route_id": "101"}, {"route_id": "102"}]}
    progress = {"schema_version": "closed_loop_series_v2", "git_commit": "b" * 40,
                "status": "PASS_WITH_CENSORED", "routes": {
                    "101": {"status": "PASS", "attempts": [{"status": "PASS",
                        "experiment_relpath": pass_run, "experiment_id": pass_id}]},
                    "102": {"status": censored_status, "attempts": [{"status": censored_status,
                        "experiment_relpath": censored_run, "experiment_id": censored_id}]},
                }}
    state = tmp_path / "state/closed_loop_series" / series
    _write(state / "request.json", request)
    _write(state / "progress.json", progress)
    episode = RunPaths.from_active_dir(tmp_path, tmp_path / pass_run / "runtime").raw_episode_dir
    episode.mkdir(parents=True)
    (episode / "bytes.bin").write_bytes(b"12345678901")
    _write(episode / "manifest.json", {"status": "complete",
            "files": [{"file": "bytes.bin", "size": 11}]})
    other = RunPaths.from_active_dir(tmp_path, tmp_path / censored_run / "runtime").raw_episode_dir
    other.mkdir(parents=True)
    _write(other / "manifest.json", {"status": "complete", "files": []})
    data = snapshot(tmp_path, series)
    assert data["routes_complete"] == 2 and data["routes_censored"] == 1
    assert data["scored_routes"] == 1
    assert data["b2d_mean"] == 51.0 and data["onsite_mean"] == 62.0
    expected = sum(path.stat().st_blocks * 512 for path in (
        episode / "bytes.bin", episode / "manifest.json", other / "manifest.json"))
    assert data["raw_bytes"] == expected
    assert "OnSite 均分 62.00" in render(data)
    jobs = tmp_path / "state/job_logs"
    jobs.mkdir(parents=True)
    (jobs / (series + ".exit")).write_text("1\n", encoding="utf-8")
    (jobs / (series + ".log")).write_text(
        "RuntimeError: post-report process exit\n", encoding="utf-8")
    failed = snapshot(tmp_path, series)
    assert failed["status"] == "FAILED_PROCESS_EXIT"
    assert failed["routes_complete"] == 2 and failed["scored_routes"] == 1


def test_dashboard_counts_deferred_crash_without_score_or_missing_run(tmp_path: Path) -> None:
    series = "stage1_deferred"
    state = tmp_path / "state/closed_loop_series" / series
    request = {"stage": "stage1", "source": "b2d", "drive_mode": "shadow",
               "route_pool": "uniad_27_train", "route_pool_model": "uniad",
               "checkpoint": "/checkpoint/official.pth", "checkpoint_sha256": "a" * 64,
               "collect_data": True, "teacher_version": None, "variant": None,
               "routes": [{"route_id": "101", "town": "Town12",
                           "scenario_families": ["HighwayExit"]}]}
    evidence = state / "crash_evidence/101_a1/evidence.json"
    _write(evidence, {"route_id": "101", "attempt_index": 1})
    checksum = hashlib.sha256(evidence.read_bytes()).hexdigest()
    attempt = {"status": "UE4_CRASH_EXHAUSTED", "experiment_id": "retired-id",
               "experiment_relpath": "experiments/stage1/b2d/stage1_deferred/b2d_uniad_101_HighwayExit/retired-id",
               "infrastructure_reason": "owned_carla_process_exited",
               "infrastructure_marker_sha256": "c" * 64,
               "retirement": {"experiment_retired": True,
                              "evidence_relpath": str(evidence.parent.relative_to(tmp_path)),
                              "evidence_sha256": checksum}}
    _write(state / "request.json", request)
    progress = {
        "schema_version": "closed_loop_series_v2", "git_commit": "b" * 40,
        "request_sha256": "d" * 64, "status": "PASS_WITH_DEFERRED",
        "routes": {"101": {"status": "DEFERRED_UE4_CRASH", "attempts": [attempt]}}}
    _write(state / "progress.json", progress)
    from src.onsite_common.runtime.closed_loop_series import _missing_scenes
    missing = (tmp_path / "experiments/stage1/b2d" / series / "missing_scenes.json")
    _write(missing, _missing_scenes(tmp_path, state, request, progress))
    data = snapshot(tmp_path, series)
    assert data["status"] == "PASS_WITH_DEFERRED"
    assert data["routes_deferred"] == 1 and data["deferred_route_ids"] == ["101"]
    assert data["routes_complete"] == data["routes_failed"] == data["scored_routes"] == 0
    assert data["carla_crashes"] == 1
    assert "待补采 1" in render(data) and "待补采路线 101" in render(data)
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="missing-scenes ledger"):
        snapshot(tmp_path, series)
    _write(missing, _missing_scenes(tmp_path, state, request, progress))
    evidence.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum differs"):
        snapshot(tmp_path, series)


def test_dashboard_rejects_missing_scorecard_and_duplicate_series_id(tmp_path: Path) -> None:
    series = "stage1_test"
    run, experiment_id = _run(tmp_path, series, "101", "20260915T120000Z")
    state = tmp_path / "state/closed_loop_series" / series
    _write(state / "request.json", {"stage": "stage1", "source": "b2d",
            "drive_mode": "shadow", "route_pool": "uniad_27_train",
            "route_pool_model": "uniad", "checkpoint": "/checkpoint/official.pth",
            "checkpoint_sha256": "a" * 64, "collect_data": True,
            "teacher_version": None, "variant": None, "routes": [{"route_id": "101"}]})
    _write(state / "progress.json", {"schema_version": "closed_loop_series_v2",
            "routes": {"101": {"status": "PASS", "attempts": [{"status": "PASS",
                "experiment_relpath": run, "experiment_id": experiment_id}]}}})
    with pytest.raises(FileNotFoundError):
        snapshot(tmp_path, series)
    with pytest.raises(ValueError, match="only one"):
        _series_id(["--series-id", "a", "--series-id=b"])


def test_dashboard_shows_pending_claim_during_startup(tmp_path: Path) -> None:
    series = "stage1_test"
    state = tmp_path / "state/closed_loop_series" / series
    _write(state / "request.json", {"stage": "stage1", "source": "b2d",
            "drive_mode": "teacher", "route_pool": "uniad_27_train",
            "route_pool_model": "uniad", "checkpoint": None,
            "checkpoint_sha256": None, "collect_data": False,
            "teacher_version": "teacher_v4_multimodal", "variant": None,
            "routes": [{"route_id": "101"}]})
    _write(state / "progress.json", {"schema_version": "closed_loop_series_v2",
            "routes": {"101": {"status": "RUNNING", "attempts": [{"status": "RUNNING",
                "experiment_relpath": "experiments/stage1/b2d/batch/RouteScenario_101/id",
                "experiment_id": "id"}]}}})
    data = snapshot(tmp_path, series)
    assert data["current_route"] == "101"
    assert "无需学生权重" in render(data)


def test_dashboard_marks_failed_batch_before_first_route(tmp_path: Path, capsys) -> None:
    series = "stage1_failed_at_start"
    state = tmp_path / "state/closed_loop_series" / series
    _write(state / "request.json", {"stage": "stage1", "source": "b2d",
            "drive_mode": "shadow", "route_pool": "uniad_27_train",
            "route_pool_model": "uniad", "checkpoint": "/checkpoint/official.pth",
            "checkpoint_sha256": "a" * 64, "collect_data": True,
            "teacher_version": "teacher_v4_multimodal", "variant": None,
            "routes": [{"route_id": "101"}]})
    _write(state / "progress.json", {"schema_version": "closed_loop_series_v2",
            "status": "RUNNING",
            "routes": {"101": {"status": "PENDING", "attempts": []}}})
    jobs = tmp_path / "state/job_logs"
    jobs.mkdir(parents=True)
    (jobs / (series + ".exit")).write_text("1\n", encoding="utf-8")
    (jobs / (series + ".log")).write_text(
        "Traceback (most recent call last):\n"
        "RuntimeError: CARLA RPC/TM port remains occupied: 3719, 8719\n",
        encoding="utf-8",
    )
    data = snapshot(tmp_path, series)
    assert data["status"] == "FAILED_AT_START"
    assert data["batch_exit_code"] == 1
    assert data["routes_complete"] == data["scored_routes"] == 0
    assert data["b2d_mean"] is None and data["onsite_mean"] is None
    assert "批次错误：RuntimeError: CARLA RPC/TM port remains occupied" in render(data)
    assert watch(tmp_path, series, once=True) == 1
    assert "FAILED_AT_START" in capsys.readouterr().out


def test_launch_port_gate_rejects_occupied_owner() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match="port occupied"):
            _require_launch_ports(port, port + 1)
    _require_launch_ports(port, port + 1)


def test_resume_launch_rotates_only_owned_success_marker(tmp_path: Path, monkeypatch) -> None:
    """A deferred batch can be relaunched without reading its stale exit code."""
    from types import SimpleNamespace
    from src.onsite_common.runtime import series_dashboard as dashboard
    from src.onsite_common.runtime import closed_loop

    series = "stage1_deferred"
    (tmp_path / "state/closed_loop_series" / series).mkdir(parents=True)
    jobs = tmp_path / "state/job_logs"
    jobs.mkdir(parents=True)
    log = jobs / (series + ".log")
    exit_file = jobs / (series + ".exit")
    log.write_text("old invocation finished", encoding="utf-8")
    exit_file.write_text("0\n", encoding="utf-8")
    preview = {"series_id": series, "request_sha256": "a" * 64, "request": {
        "stage": "stage1", "source": "b2d", "root": str(tmp_path),
        "runtime": {"carla": 3719, "traffic_manager": 8719},
        "drive_mode": "shadow", "collect_data": True,
        "workers": 1,
        "worker_tuples": [{"worker_id": "worker0", "carla_port": 3719,
                           "traffic_manager_port": 8719, "carla_gpu": 0,
                           "model_gpu": 1, "display_num": 9998}],
        "routes": [{"route_id": "101"}]}}
    called = []

    def fake_run(command, **kwargs):
        called.append(command)
        if command[0] == "bash":
            assert "--dry-run" in command
            return SimpleNamespace(returncode=0, stdout=json.dumps(preview))
        if command[:2] == ["tmux", "has-session"]:
            return SimpleNamespace(returncode=1)
        if command[:2] == ["tmux", "new-session"]:
            assert not log.exists() and not exit_file.exists()
            return SimpleNamespace(returncode=0)
        raise AssertionError(command)

    monkeypatch.setattr(dashboard.subprocess, "run", fake_run)
    monkeypatch.setattr(dashboard.subprocess, "check_output", lambda *args, **kwargs: "123\n")
    monkeypatch.setattr(closed_loop, "_require_clean_git_snapshot", lambda root: "b" * 40)
    from src.onsite_common.configuration.project import ProjectConfig
    monkeypatch.setattr(ProjectConfig, "load", lambda root: SimpleNamespace(
        collection_storage={"min_free_bytes": 1}))
    monkeypatch.setattr(dashboard, "_require_launch_ports", lambda carla, tm: None)
    from src.onsite_common.runtime.series import capacity
    monkeypatch.setattr(capacity, "validate_capacity", lambda *args, **kwargs: {})
    monkeypatch.setattr(dashboard, "watch", lambda *args, **kwargs: 0)
    assert dashboard.launch_collection(tmp_path, ["--model", "uniad", "--stage", "stage1",
        "--source", "b2d", "--drive-mode", "shadow", "--series-id", series,
        "--resume", "--retry-deferred"]) == 0
    assert any(command[:2] == ["tmux", "new-session"] for command in called)
