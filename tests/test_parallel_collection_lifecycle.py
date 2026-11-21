"""Parallel queue, worker tuple, and active-series lifecycle contracts."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.onsite_common.runtime import closed_loop_series as serial
from src.onsite_common.runtime.series import parallel
from src.onsite_common.runtime.series.contracts import (
    WorkerTuple, resolve_worker_tuples, validate_worker_tuples,
)
from src.onsite_common.runtime.series.control import (
    active_entries, ensure_profile_available, register_active_series, stop_series,
    reclaim_active_series_for_resume, _reclaim_stale_runtime_tuples,
)
from src.onsite_common.runtime.series.scheduler import RouteScheduler


def _worker(worker_id: str, port: int, tm_port: int, display: int) -> WorkerTuple:
    return WorkerTuple(worker_id, port, tm_port, 0, 1, display)


def test_worker_defaults_are_explicit_and_never_silently_reduced():
    config = SimpleNamespace(parallel={
        "max_workers": 4,
        "defaults": {"shadow": 2, "uniad": 2, "vad": 2, "teacher": 4},
        "tuples": [
            dict(_worker("worker0", 3719, 8719, 3819).as_dict()),
            dict(_worker("worker1", 3729, 8729, 3829).as_dict()),
            dict(_worker("worker2", 3739, 8739, 3839).as_dict()),
            dict(_worker("worker3", 3749, 8749, 3849).as_dict()),
        ],
    })
    assert len(resolve_worker_tuples(config, "shadow")) == 2
    assert len(resolve_worker_tuples(config, "uniad")) == 2
    assert len(resolve_worker_tuples(config, "vad")) == 2
    assert len(resolve_worker_tuples(config, "teacher")) == 4
    assert len(resolve_worker_tuples(config, "teacher", 1)) == 1
    with pytest.raises(ValueError, match="max_workers"):
        resolve_worker_tuples(config, "shadow", 5)


def test_worker_tuple_collisions_fail_before_launch():
    one = _worker("worker0", 3719, 8719, 3819)
    with pytest.raises(ValueError, match="IDs"):
        validate_worker_tuples((one, _worker("worker0", 3729, 8729, 3829)))
    with pytest.raises(ValueError, match="ports"):
        validate_worker_tuples((one, _worker("worker1", 3719, 8729, 3829)))
    with pytest.raises(ValueError, match="overlap"):
        validate_worker_tuples((one, _worker("worker1", 8729, 3719, 3829)))


def test_scheduler_is_manifest_ordered_work_conserving_and_pause_safe():
    scheduler = RouteScheduler(("r1", "r2", "r3"), ("w0", "w1"), pause_after=2)
    assert scheduler.claim_next("w0").route_id == "r1"
    assert scheduler.claim_next("w1").route_id == "r2"
    scheduler.finish("r2", "PASS")
    # pause_after bounds terminal + in-flight routes, so no third route starts.
    assert scheduler.claim_next("w1") is None
    scheduler.finish("r1", "PASS")
    assert scheduler.claim_next("w0") is None
    assert scheduler.should_pause is True
    assert scheduler.active == {}
    assert scheduler.pending == ["r3"]


def test_nonprimary_worker_runtime_validates_its_own_crash_marker(tmp_path, monkeypatch):
    worker = _worker("worker1", 3729, 8729, 3829)
    request = {
        "infra_retries": 1,
        "collect_data": True,
        "runtime": {"carla": 3719, "traffic_manager": 8719,
                    "carla_gpu": 0, "model_gpu": 1, "timeout_seconds": 1800},
        "scene_components": {"101": "b2d_uniad_101_HighwayExit"},
    }
    attempt = {"index": 0, "status": "RUNNING"}
    paths = SimpleNamespace(active_dir=tmp_path)

    monkeypatch.setattr(serial, "_run_child", lambda *args: (139, False))
    monkeypatch.setattr(serial, "_assert_quiescent", lambda *args, **kwargs: None)

    def marker(runtime, route_id, marker_request):
        assert route_id == "101"
        assert marker_request["runtime"]["carla"] == 3729
        assert marker_request["runtime"]["traffic_manager"] == 8729
        return {"reason": "owned_carla_process_exited"}

    monkeypatch.setattr(serial, "_infra_marker", marker)
    monkeypatch.setattr(serial, "_retire_crashed_attempt", lambda *args: {
        "evidence_relpath": "state/crash/evidence",
        "evidence_sha256": "a" * 64,
    })
    monkeypatch.setattr(
        "src.onsite_common.posttraining.engine.checkpoints.sha256_file", lambda path: "b" * 64)
    outcome = parallel._run_attempt(
        tmp_path, tmp_path, request, {"route_id": "101"}, worker,
        attempt, paths, ["worker"], {},
    )
    assert outcome["kind"] == "retry"
    assert outcome["attempt"]["status"] == "UE4_CRASH"


def test_default_stop_auto_detects_one_series_and_keeps_resume_evidence(tmp_path):
    state = tmp_path / "state/closed_loop_series/series_a"
    state.mkdir(parents=True)
    (state / "progress.json").write_text(json.dumps({
        "schema_version": "closed_loop_series_v3",
        "status": "RUNNING",
        "routes": {"101": {"status": "RUNNING", "attempts": [
            {"status": "RUNNING", "experiment_id": "attempt_a"}
        ]}},
    }), encoding="utf-8")
    registry = register_active_series(
        tmp_path, model="uniad", stage="stage1", source="b2d",
        series_id="series_a", request_sha256="a" * 64, git_commit="b" * 40,
        tmux_session="not-a-live-tmux", launcher_pid=None, workers=[],
    )
    assert len(active_entries(tmp_path)) == 1
    assert stop_series(tmp_path) == 0
    assert not registry.exists()
    progress = json.loads((state / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "USER_STOPPED"
    assert progress["routes"]["101"]["status"] == "PENDING"
    assert progress["routes"]["101"]["attempts"][-1]["status"] == "INTERRUPTED_BY_USER_STOP"


def test_resume_reclaims_dead_same_series_registry(tmp_path):
    state = tmp_path / "state/closed_loop_series/series_resume"
    state.mkdir(parents=True)
    (state / "progress.json").write_text(json.dumps({
        "status": "FAILED_PROCESS_EXIT", "routes": {}
    }), encoding="utf-8")
    registry = register_active_series(
        tmp_path, model="uniad", stage="stage1", source="b2d",
        series_id="series_resume", request_sha256="a" * 64, git_commit="b" * 40,
        tmux_session="not-a-live-tmux", launcher_pid=None, workers=[],
    )
    reclaim_active_series_for_resume(
        tmp_path, "uniad", "stage1", "b2d", "series_resume")
    assert not registry.exists()


def test_resume_reclaims_only_owned_stale_xvfb_tuple(tmp_path, monkeypatch):
    series_id = "series_resume_tuple"
    owner = (tmp_path / "experiments/stage1/b2d" / series_id /
             "scene/attempt/runtime/carla")
    owner.mkdir(parents=True)
    (owner / "runtime_tuple_v1.json").write_text(json.dumps({
        "root": str(tmp_path), "run_dir": str(owner), "rpc_port": 3729,
        "carla_gpu": 1, "display": ":3829",
    }), encoding="utf-8")
    lock = tmp_path / "state/carla_display/.carla-display-3829.lock"
    lock.mkdir(parents=True)
    (lock / "owner").write_text(str(owner) + "\n", encoding="utf-8")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        if argv[2] == "status":
            return SimpleNamespace(
                returncode=2,
                stdout="HEADLESS_CARLA_STATUS=PARTIAL carla_live=0 xvfb_live=1 stale_pid=1")
        return SimpleNamespace(returncode=0, stdout="HEADLESS_CARLA_STOP=PASS")

    monkeypatch.setattr(
        "src.onsite_common.runtime.series.control.subprocess.run", fake_run)
    _reclaim_stale_runtime_tuples(tmp_path, {
        "series_id": series_id,
        "workers": [{"display_num": 3829, "carla_port": 3729, "carla_gpu": 1}],
    })
    assert [item[2] for item in calls] == ["status", "stop"]


def test_default_stop_refuses_ambiguous_active_series(tmp_path):
    for model, source, series_id in (("uniad", "b2d", "series_a"),
                                     ("uniad", "a", "series_b")):
        register_active_series(
            tmp_path, model=model, stage="stage1", source=source,
            series_id=series_id, request_sha256="a" * 64, git_commit="b" * 40,
            tmux_session="missing_" + series_id, launcher_pid=None, workers=[],
        )
    with pytest.raises(RuntimeError, match="multiple active owned series"):
        stop_series(tmp_path)


def test_completed_registry_is_retired_before_next_profile_launch(tmp_path):
    state = tmp_path / "state/closed_loop_series/series_done"
    state.mkdir(parents=True)
    (state / "progress.json").write_text(json.dumps({
        "status": "PASS", "routes": {}
    }), encoding="utf-8")
    registry = register_active_series(
        tmp_path, model="uniad", stage="stage1", source="b2d",
        series_id="series_done", request_sha256="a" * 64, git_commit="b" * 40,
        tmux_session="not-a-live-tmux", launcher_pid=None, workers=[],
    )
    ensure_profile_available(tmp_path, "uniad", "stage1", "b2d")
    assert not registry.exists()
