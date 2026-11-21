"""Ownership-checked active-series registry and safe stop operation."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from src.onsite_common.experiments.identity import validate_id

_TERMINAL = frozenset((
    "PASS", "PASS_WITH_CENSORED", "PASS_WITH_SCORED_FAILURES",
    "PASS_WITH_DEFERRED", "PAUSED", "USER_STOPPED",
))


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(dict(payload), stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(str(temporary), str(path))


def registry_path(root: Path, model: str, stage: str, source: str) -> Path:
    for value, name in ((model, "model"), (stage, "stage"), (source, "source")):
        validate_id(value)
        if "/" in value:
            raise ValueError("{} cannot contain a path separator".format(name))
    return Path(root).resolve() / "state/active_series" / model / stage / (source + ".json")


def _read(path: Path) -> Dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("active-series registry is not a regular file: {}".format(path))
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("active-series registry must contain an object: {}".format(path))
    return value


def _pid_alive(pid: Any) -> bool:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def _tmux_alive(session: Any) -> bool:
    if not isinstance(session, str) or not session:
        return False
    return subprocess.run(
        ["tmux", "has-session", "-t", session],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0


def iter_active_registries(root: Path) -> Iterable[Path]:
    directory = Path(root).resolve() / "state/active_series"
    if not directory.is_dir():
        return ()
    return tuple(sorted(path for path in directory.glob("*/*/*.json")
                       if path.is_file() and not path.is_symlink()))


def active_entries(root: Path) -> List[Mapping[str, Any]]:
    entries = []
    for path in iter_active_registries(root):
        value = _read(path)
        value["_registry_path"] = str(path)
        if value.get("status") in ("ACTIVE", "STOPPING"):
            entries.append(value)
    return entries


def ensure_profile_available(root: Path, model: str, stage: str, source: str) -> None:
    path = registry_path(root, model, stage, source)
    if not path.exists():
        return
    entry = _read(path)
    if entry.get("status") in _TERMINAL:
        raise RuntimeError("active-series registry is stale and must be inspected: {}".format(path))
    if entry.get("status") in ("ACTIVE", "STOPPING"):
        series_id = entry.get("series_id")
        progress_path = Path(root).resolve() / "state/closed_loop_series" / str(series_id) / "progress.json"
        if not _tmux_alive(entry.get("tmux_session")):
            exit_marker = Path(root).resolve() / "state/job_logs" / (str(series_id) + ".exit")
            if exit_marker.is_file():
                # Detached job wrote its immutable exit code; the batch is done.
                path.unlink()
                return
            if progress_path.is_file():
                progress = _read(progress_path)
                if progress.get("status") in _TERMINAL:
                    path.unlink()
                    return
        raise RuntimeError("an owned series is already active for {}: {}".format(
            "{}/{}/{}".format(model, stage, source), series_id))
    raise RuntimeError("active-series registry has unknown status: {}".format(path))


def _reclaim_stale_runtime_tuples(root: Path, entry: Mapping[str, Any]) -> None:
    """Stop only exact, project-owned CARLA tuples left by a dead series.

    The active-series registry proves which batch owns a worker, while the
    display-lock owner and runtime tuple prove which concrete CARLA runtime
    directory may be stopped.  A live CARLA process, a foreign owner, a
    missing tuple, or an unrecognised status remains a hard error.
    """
    root = Path(root).resolve()
    series_id = validate_id(str(entry.get("series_id")))
    runtime_script = root / "scripts/carla_runtime.sh"
    for worker in entry.get("workers", []):
        try:
            display_num = int(worker["display_num"])
            rpc_port = int(worker["carla_port"])
            carla_gpu = int(worker["carla_gpu"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("active-series worker tuple is incomplete: {}".format(worker)) from exc
        lock_root = root / "state/carla_display" / (".carla-display-{}.lock".format(display_num))
        owner_file = lock_root / "owner"
        if not lock_root.exists() and not owner_file.exists():
            continue
        if owner_file.is_symlink() or not owner_file.is_file():
            raise RuntimeError("display lock owner is not a regular file: {}".format(owner_file))
        owner = Path(owner_file.read_text(encoding="utf-8").strip()).resolve()
        try:
            owner.relative_to(root)
        except ValueError as exc:
            raise RuntimeError("display lock owner escapes project root: {}".format(owner)) from exc
        if series_id not in owner.parts:
            raise RuntimeError(
                "display {} is owned by another batch/runtime: {}".format(display_num, owner))
        tuple_file = owner / "runtime_tuple_v1.json"
        if tuple_file.is_symlink() or not tuple_file.is_file():
            raise RuntimeError("owned display lacks runtime tuple evidence: {}".format(tuple_file))
        try:
            runtime_tuple = json.loads(tuple_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("owned runtime tuple is unreadable: {}".format(tuple_file)) from exc
        expected = {
            "root": str(root), "run_dir": str(owner), "rpc_port": rpc_port,
            "carla_gpu": carla_gpu, "display": ":{}".format(display_num),
        }
        for key, value in expected.items():
            if runtime_tuple.get(key) != value:
                raise RuntimeError(
                    "owned runtime tuple mismatch for display {}: {}={!r} expected={!r}".format(
                        display_num, key, runtime_tuple.get(key), value))
        status = subprocess.run(
            [str(runtime_script), str(root), "status", str(rpc_port), str(carla_gpu), str(owner)],
            cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, check=False)
        output = status.stdout or ""
        if status.returncode == 0:
            raise RuntimeError(
                "cannot reclaim display {} while its CARLA tuple is still running: {}".format(
                    display_num, output.strip()))
        stale_partial = ("HEADLESS_CARLA_STATUS=STALE_LOCK" in output or
                         ("HEADLESS_CARLA_STATUS=PARTIAL" in output and
                          "carla_live=0" in output))
        if not stale_partial:
            raise RuntimeError(
                "cannot reclaim display {}; ownership/status is inconclusive: {}".format(
                    display_num, output.strip()))
        stopped = subprocess.run(
            [str(runtime_script), str(root), "stop", str(rpc_port), str(carla_gpu), str(owner)],
            cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, check=False)
        if stopped.returncode != 0:
            raise RuntimeError(
                "owned stale CARLA tuple cleanup failed for display {}: {}".format(
                    display_num, (stopped.stdout or "").strip()))
        print("SERIES_INFO: reclaimed owned stale CARLA tuple display={} run={}".format(
            display_num, owner), flush=True)


def reclaim_active_series_for_resume(root: Path, model: str, stage: str,
                                      source: str, series_id: str) -> None:
    """Remove only a dead registry for the exact series being resumed.

    A failed detached launcher leaves an ACTIVE registry so a new batch cannot
    accidentally overlap it. Resume is the explicit operation that may
    reclaim that registry, after proving the recorded launcher/tmux/workers and
    any stale CARLA display tuple are owned by this exact series.
    """
    path = registry_path(root, model, stage, source)
    if not path.exists():
        return
    entry = _read(path)
    if entry.get("series_id") != validate_id(series_id):
        raise RuntimeError(
            "active-series registry belongs to another series: {}".format(
                entry.get("series_id")))
    if entry.get("status") not in ("ACTIVE", "STOPPING"):
        raise RuntimeError("active-series registry has unexpected status: {}".format(
            entry.get("status")))
    if _owned_processes(root, entry):
        raise RuntimeError(
            "cannot reclaim active-series registry while owned processes remain: {}".format(
                series_id))
    _reclaim_stale_runtime_tuples(root, entry)
    path.unlink()


def register_active_series(root: Path, *, model: str, stage: str, source: str,
                           series_id: str, request_sha256: str, git_commit: str,
                           tmux_session: str, launcher_pid: Optional[int],
                           workers: Sequence[Mapping[str, Any]]) -> Path:
    path = registry_path(root, model, stage, source)
    ensure_profile_available(root, model, stage, source)
    payload = {
        "schema_version": "active_series_v1",
        "status": "ACTIVE",
        "model": model,
        "stage": stage,
        "source": source,
        "series_id": validate_id(series_id),
        "request_sha256": request_sha256,
        "git_commit": git_commit,
        "tmux_session": tmux_session,
        "launcher_pid": launcher_pid,
        "launcher_starttime": _starttime(launcher_pid),
        "workers": [dict(worker) for worker in workers],
        "registered_at_epoch": time.time(),
    }
    if path.exists() or path.is_symlink():
        raise FileExistsError("active-series registry already exists: {}".format(path))
    _atomic_json(path, payload)
    return path


def _starttime(pid: Optional[int]) -> Optional[int]:
    if pid is None or not _pid_alive(pid):
        return None
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8").split()
        return int(fields[21])
    except (FileNotFoundError, ValueError, IndexError):
        return None


def _verify_launcher(entry: Mapping[str, Any]) -> None:
    pid = entry.get("launcher_pid")
    expected = entry.get("launcher_starttime")
    if pid is None:
        return
    current = _starttime(pid)
    if current is not None and expected is not None and current != expected:
        raise RuntimeError("active-series launcher PID identity changed: {}".format(pid))


def resolve_series(root: Path, series_id: Optional[str] = None) -> Mapping[str, Any]:
    entries = active_entries(root)
    if series_id is not None:
        validate_id(series_id)
        matches = [entry for entry in entries if entry.get("series_id") == series_id]
        if len(matches) != 1:
            raise RuntimeError("owned active series ID not found or ambiguous: {}".format(series_id))
        _verify_launcher(matches[0])
        return matches[0]
    if len(entries) == 0:
        return {}
    if len(entries) != 1:
        raise RuntimeError("multiple active owned series; pass --series-id: {}".format(
            sorted(str(entry.get("series_id")) for entry in entries)))
    _verify_launcher(entries[0])
    return entries[0]


def _update_status(path: Path, status: str) -> None:
    payload = _read(path)
    payload["status"] = status
    payload["updated_at_epoch"] = time.time()
    _atomic_json(path, payload)


def retire_series(root: Path, series_id: str) -> None:
    """Remove only a registry that names this completed series."""
    validate_id(series_id)
    for path in iter_active_registries(root):
        payload = _read(path)
        if payload.get("series_id") != series_id:
            continue
        if payload.get("status") in ("ACTIVE", "STOPPING"):
            state = Path(root).resolve() / "state/closed_loop_series" / series_id
            progress = state / "progress.json"
            if progress.is_file():
                value = json.loads(progress.read_text(encoding="utf-8"))
                if value.get("status") not in _TERMINAL:
                    raise RuntimeError("cannot retire a live active-series registry: {}".format(path))
        path.unlink()
        return


def _send_interrupt(entry: Mapping[str, Any]) -> None:
    session = entry.get("tmux_session")
    if _tmux_alive(session):
        subprocess.run(["tmux", "send-keys", "-t", str(session), "C-c"], check=True)
        return
    pid = entry.get("launcher_pid")
    if _pid_alive(pid):
        _verify_launcher(entry)
        os.kill(int(pid), signal.SIGINT)


def _owned_processes(root: Path, entry: Mapping[str, Any]) -> bool:
    if _tmux_alive(entry.get("tmux_session")):
        return True
    if _pid_alive(entry.get("launcher_pid")):
        return True
    for worker in entry.get("workers", []):
        if _pid_alive(worker.get("evaluator_pid")) or _pid_alive(worker.get("carla_pid")):
            return True
    return False


def _normalize_stopped_progress(progress: Dict[str, Any]) -> None:
    """Make an interrupted route rerunnable after all owned processes exited."""
    routes = progress.get("routes")
    if not isinstance(routes, dict):
        return
    for record in routes.values():
        if not isinstance(record, dict):
            continue
        if record.get("status") in ("RUNNING", "INFRA_RETRY", "INTERRUPTED"):
            attempts = record.get("attempts") or []
            if attempts and isinstance(attempts[-1], dict) and attempts[-1].get("status") == "RUNNING":
                attempts[-1]["status"] = "INTERRUPTED_BY_USER_STOP"
                attempts[-1]["stop_reason"] = "explicit_series_stop"
            record["status"] = "PENDING"


def stop_series(root: Path, series_id: Optional[str] = None, timeout: int = 120) -> int:
    root = Path(root).resolve()
    entry = resolve_series(root, series_id)
    if not entry:
        print("没有活动批次；无需终止。")
        return 0
    path = Path(str(entry["_registry_path"]))
    existing_progress = root / "state/closed_loop_series" / str(entry["series_id"]) / "progress.json"
    if existing_progress.is_file() and _read(existing_progress).get("status") in _TERMINAL:
        retire_series(root, str(entry["series_id"]))
        print("批次 {} 已是终态；活动登记已清理。".format(entry["series_id"]))
        return 0
    _update_status(path, "STOPPING")
    try:
        _send_interrupt(entry)
        deadline = time.monotonic() + timeout
        while _owned_processes(root, entry) and time.monotonic() < deadline:
            time.sleep(1)
        if _owned_processes(root, entry):
            session = entry.get("tmux_session")
            if _tmux_alive(session):
                subprocess.run(["tmux", "kill-session", "-t", str(session)], check=True)
            pid = entry.get("launcher_pid")
            if _pid_alive(pid):
                _verify_launcher(entry)
                os.kill(int(pid), signal.SIGTERM)
            deadline = time.monotonic() + 15
            while _owned_processes(root, entry) and time.monotonic() < deadline:
                time.sleep(1)
        if _owned_processes(root, entry):
            raise RuntimeError("owned series did not stop before deadline: {}".format(
                entry.get("series_id")))
        state = root / "state/closed_loop_series" / str(entry["series_id"])
        progress_path = state / "progress.json"
        if progress_path.is_file():
            progress = _read(progress_path)
            _normalize_stopped_progress(progress)
            progress["status"] = "USER_STOPPED"
            progress["stop_reason"] = "explicit_series_stop"
            _atomic_json(progress_path, progress)
        _update_status(path, "USER_STOPPED")
        # The active registry is only a live ownership lock. The immutable
        # series ledger keeps USER_STOPPED evidence and remains resumable.
        retire_series(root, str(entry["series_id"]))
        print("已安全终止批次 {}。未生成虚假分数，未 finalize 活跃 raw。".format(
            entry["series_id"]))
        return 0
    except BaseException:
        # Keep STOPPING evidence for a later explicit inspection; never delete
        # an entry while ownership or cleanup is uncertain.
        raise


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    from src.onsite_common.runtime.closed_loop import ROOT
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--series-id")
    parser.add_argument("--timeout", type=int, default=120)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    return stop_series(args.root, args.series_id, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
