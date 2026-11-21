"""Execute the worker's shutdown contract without starting CARLA."""

import json
import pathlib
import subprocess

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKER = ROOT / "src/onsite_uniad/runtime/worker/closed_loop.sh"


def _worker_functions():
    source = WORKER.read_text(encoding="utf-8")
    start = source.index("# The launcher records PID + /proc starttime")
    end = source.index("trap 'exit 143' INT TERM")
    return source[start:end]


@pytest.mark.parametrize(
    "stop_status,leave_lock,expected_status",
    [(0, False, 0), (7, False, 2), (0, True, 2)],
)
def test_cleanup_requires_successful_stop_and_resource_release(
    tmp_path, stop_status, leave_lock, expected_status
):
    run = tmp_path / "runtime"
    carla_run = run / "carla"
    log_dir = run / "logs"
    carla_run.mkdir(parents=True)
    log_dir.mkdir()
    launcher = tmp_path / "fake_stop.sh"
    launcher.write_text("#!/bin/bash\nexit {}\n".format(stop_status), encoding="utf-8")
    launcher.chmod(0o700)
    if leave_lock:
        (carla_run / ".carla-runtime.lock").mkdir()
    script = """set -Eeuo pipefail
ROOT={root}
RUN={run}
CARLA_RUN={carla_run}
CARLA_LAUNCHER={launcher}
LOG_DIR={log_dir}
PY=python3
PORT=39171
TM_PORT=39172
CARLA_GPU_RANK=0
ROUTE=6504
CARLA_DISPLAY_LOCK=
{functions}
CARLA_STARTED=1
sleep() {{ :; }}
exit 0
""".format(
        root=ROOT,
        run=run,
        carla_run=carla_run,
        launcher=launcher,
        log_dir=log_dir,
        functions=_worker_functions(),
    )
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
    assert result.returncode == expected_status, result.stderr
    assert (run / "exit.code").read_text(encoding="utf-8").strip() == str(expected_status)
    if stop_status:
        assert "task-owned CARLA stop failed status=7" in result.stderr
    if leave_lock:
        assert "runtime lock/PID remains" in result.stderr


def test_confirmed_carla_process_exit_is_distinct_from_pid_reuse(tmp_path):
    run = tmp_path / "runtime"
    run.mkdir()
    script = """set -Eeuo pipefail
ROOT={root}
RUN={run}
PY=python3
PORT=39171
TM_PORT=39172
ROUTE=6504
{functions}
trap - EXIT
sleep 30 &
CARLA_PID=$!
CARLA_STARTTIME=$(proc_starttime "$CARLA_PID")
carla_process_state
recorded_starttime=$CARLA_STARTTIME
CARLA_STARTTIME=$((CARLA_STARTTIME + 1))
if carla_process_state; then exit 53; else status=$?; fi
[[ "$status" == 2 ]] || exit 54
CARLA_STARTTIME=$recorded_starttime
kill "$CARLA_PID"
wait "$CARLA_PID" 2>/dev/null || true
if carla_process_state; then exit 51; else status=$?; fi
[[ "$status" == 1 ]] || exit 52
write_infrastructure_marker owned_carla_process_exited "$RUN/carla.pid.identity"
""".format(root=ROOT, run=run, functions=_worker_functions())
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert not (run / "infrastructure_failure_v1.json").exists()
    marker = json.loads((run / "infrastructure_failure_v1.pending.json").read_text())
    assert marker["schema_version"] == "closed_loop_infrastructure_failure_v1"
    assert marker["reason"] == "owned_carla_process_exited"
    assert marker["carla_port"] == 39171
    assert marker["traffic_manager_port"] == 39172
    assert marker["retryable"] is True


@pytest.mark.parametrize("stop_status,publish", [(0, True), (7, False)])
def test_retry_marker_is_published_only_after_clean_shutdown(tmp_path, stop_status, publish):
    run = tmp_path / "runtime"
    carla_run = run / "carla"
    log_dir = run / "logs"
    carla_run.mkdir(parents=True)
    log_dir.mkdir()
    launcher = tmp_path / "fake_stop.sh"
    launcher.write_text("#!/bin/bash\nexit {}\n".format(stop_status), encoding="utf-8")
    launcher.chmod(0o700)
    script = """set -Eeuo pipefail
ROOT={root}
RUN={run}
CARLA_RUN={carla_run}
CARLA_LAUNCHER={launcher}
LOG_DIR={log_dir}
PY=python3
PORT=39171
TM_PORT=39172
CARLA_GPU_RANK=0
ROUTE=6504
CARLA_DISPLAY_LOCK=
{functions}
CARLA_STARTED=1
CARLA_START_ATTEMPTED=1
write_infrastructure_marker owned_carla_process_exited "$CARLA_RUN/carla.pid.identity"
sleep() {{ :; }}
exit 2
""".format(
        root=ROOT, run=run, carla_run=carla_run, launcher=launcher,
        log_dir=log_dir, functions=_worker_functions(),
    )
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
    assert result.returncode == 2
    assert (run / "infrastructure_failure_v1.json").exists() is publish
    assert (run / "infrastructure_failure_v1.pending.json").exists() is (not publish)


def test_game_time_watchdog_refreshes_only_on_new_simulation_time(tmp_path):
    worker = WORKER.read_text(encoding="utf-8")
    functions = worker[worker.index("latest_evaluator_game_time() {"):
                       worker.index("last_game_time=\ndeadline=")]
    log = tmp_path / "evaluator.log"
    log.write_text("=== [Agent] -- Game time = 1.000 -- Ratio = 0.04x\n")
    script = """set -Eeuo pipefail
LOG_DIR={directory}
WORKER_TIMEOUT_SECONDS=10
{functions}
last_game_time=1.000
deadline=42
refresh_evaluator_deadline
[[ "$deadline" == 42 ]] || exit 51
printf '%s\\n' '=== [Agent] -- Game time = 1.050 -- Ratio = 0.04x' >> "$LOG_DIR/evaluator.log"
refresh_evaluator_deadline
[[ "$last_game_time" == 1.050 && "$deadline" != 42 ]] || exit 52
deadline=43
printf '%s\\n' '=== [Agent] -- Game time = 1.000 -- Ratio = 0.04x' >> "$LOG_DIR/evaluator.log"
refresh_evaluator_deadline
[[ "$deadline" == 43 ]] || exit 53
""".format(directory=tmp_path, functions=functions)
    result = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_worker_error_cannot_be_misclassified_as_verified_blocked_stop(tmp_path):
    from src.onsite_common.collection.base import CollectionRequest
    from src.onsite_common.collection.closed_loop import ClosedLoopCollector, WorkerInvocation

    class FailedWorker(ClosedLoopCollector):
        def worker_invocation(self, request, result_dir):
            return WorkerInvocation(("bash", "-c", "exit 2"), {}, result_dir / "metric.jsonl")

        def build_episode(self, request, metric, raw_root):
            raise AssertionError("invalid worker cannot finalize raw")

    run = tmp_path / "runtime"
    run.mkdir()
    request = CollectionRequest(
        root=tmp_path, output_dir=run, route_id="23670", repeat=0,
        profile=None, controller="uniad", teacher_shadow_mode="observe",
        collect_data=True, results_dir=tmp_path / "results",
    )
    with pytest.raises(RuntimeError, match="no verified blocked-stop reason"):
        FailedWorker().collect(request, {})
    assert json.loads((run / "worker_exit.json").read_text())["returncode"] == 2
    assert not (tmp_path / "recovery").exists()
