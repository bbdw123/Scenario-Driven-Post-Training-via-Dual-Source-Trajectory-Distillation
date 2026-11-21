"""A port used by another listener never becomes a 'successful owned stop'."""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_stop_rejects_external_port_without_waiting_or_killing():
    state = ROOT / "state"
    state.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(state), prefix="test_carla_stop_") as temporary:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            listener.listen()
            started = time.monotonic()
            result = subprocess.run(
                ["bash", str(ROOT / "scripts/carla_runtime.sh"), str(ROOT),
                 "stop", str(port), "0", temporary],
                capture_output=True, text=True, timeout=5,
            )
            assert result.returncode != 0
            assert "RPC port occupied without a task-owned PID" in result.stderr
            assert time.monotonic() - started < 5
            assert listener.fileno() >= 0


def _starttick(pid: int) -> str:
    rest = Path("/proc/{}/stat".format(pid)).read_text().rsplit(") ", 1)[1]
    return rest.split()[19]


def test_stop_uses_project_state_identity_when_experiment_run_is_moved():
    state = ROOT / "state"
    state.mkdir(exist_ok=True)
    (state / "carla_display").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(state), prefix="test_carla_moved_run_") as temporary:
        run = Path(temporary) / "experiment_runtime"
        run.mkdir()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        display = 50000 + port % 10000
        lock = state / "carla_display" / ".carla-display-{}.lock".format(display)
        lock.mkdir()
        (lock / "owner").write_text(str(run) + "\n", encoding="utf-8")
        engine = str(ROOT / "third_party/runtime/carla/source/UnrealEngine_4.26/Engine/Binaries/Linux/UE4Editor")
        project = str(ROOT / "third_party/runtime/carla/source/CARLA_0.9.15/Unreal/CarlaUE4/CarlaUE4.uproject")
        children = [
            subprocess.Popen(["setsid", sys.executable, "-c", "import time; time.sleep(60)",
                              engine, project, "-carla-rpc-port={}".format(port)]),
            subprocess.Popen(["setsid", sys.executable, "-c", "import time; time.sleep(60)",
                              "/usr/bin/Xvfb", ":{}".format(display)]),
        ]
        try:
            for kind, child in zip(("carla", "xvfb"), children):
                (lock / (kind + ".pid.identity")).write_text(
                    "pid={}\nstarttime={}\n".format(child.pid, _starttick(child.pid)),
                    encoding="utf-8",
                )
            shutil.rmtree(run)
            result = subprocess.run(
                ["bash", str(ROOT / "scripts/carla_runtime.sh"), str(ROOT),
                 "stop", str(port), "0", str(run)],
                capture_output=True, text=True, timeout=10,
                env={**os.environ, "CARLA_DISPLAY_NUM": str(display)},
            )
            assert result.returncode == 0, result.stderr
            assert "HEADLESS_CARLA_STOP=PASS" in result.stdout
            assert not lock.exists()
            for child in children:
                assert child.wait(timeout=5) != 0
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)
            if lock.exists():
                shutil.rmtree(lock)


def test_stop_rejects_reused_pid_even_when_tuple_text_matches():
    state = ROOT / "state"
    (state / "carla_display").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(state), prefix="test_carla_forged_identity_") as temporary:
        run = Path(temporary) / "runtime"
        run.mkdir()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        display = 50000 + port % 10000
        lock = state / "carla_display" / ".carla-display-{}.lock".format(display)
        lock.mkdir()
        (lock / "owner").write_text(str(run) + "\n", encoding="utf-8")
        engine = str(ROOT / "third_party/runtime/carla/source/UnrealEngine_4.26/Engine/Binaries/Linux/UE4Editor")
        project = str(ROOT / "third_party/runtime/carla/source/CARLA_0.9.15/Unreal/CarlaUE4/CarlaUE4.uproject")
        child = subprocess.Popen(["setsid", sys.executable, "-c",
                                  "import time; time.sleep(60)", engine, project,
                                  "-carla-rpc-port={}".format(port)])
        try:
            (lock / "carla.pid.identity").write_text(
                "pid={}\nstarttime={}\n".format(child.pid, int(_starttick(child.pid)) + 1),
                encoding="utf-8",
            )
            shutil.rmtree(run)
            result = subprocess.run(
                ["bash", str(ROOT / "scripts/carla_runtime.sh"), str(ROOT),
                 "stop", str(port), "0", str(run)],
                capture_output=True, text=True, timeout=5,
                env={**os.environ, "CARLA_DISPLAY_NUM": str(display)},
            )
            assert result.returncode != 0
            assert "PID ownership mismatch" in result.stderr
            assert child.poll() is None
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)
            if lock.exists():
                shutil.rmtree(lock)
