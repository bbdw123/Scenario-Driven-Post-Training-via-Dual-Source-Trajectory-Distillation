"""Read-only closed-loop series dashboard and detached workflow launcher.

One frozen series ID owns a route pool, state ledger and physical raw batch.
The display reads only existing records; only the selected CARLA controller's
completed routes enter B2D/OnSite means. A censored route has no score.
"""
from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
import json
import math
import os
import re
import unicodedata
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from src.onsite_common.experiments.identity import RunPaths, validate_id
from src.onsite_common.runtime.closed_loop import ROOT

_SCORE_NAMES = ("b2d_proxy", "competition_v1")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_GAME = re.compile(r"Game time = ([0-9.]+).*Ratio = ([0-9.]+)x")
_TERMINAL = frozenset(("PASS", "PASS_WITH_CENSORED", "PASS_WITH_SCORED_FAILURES",
                       "PASS_WITH_DEFERRED", "PAUSED", "RECOVERED_POSTRUN", "USER_STOPPED"))


def _json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("dashboard expected a JSON object: {}".format(path))
    return value


def _owned_run(root: Path, attempt: Mapping[str, Any],
               allow_pending: bool = False) -> Path:
    relative = Path(str(attempt["experiment_relpath"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("series attempt has invalid experiment path")
    run = (root / relative).resolve()
    try:
        run.relative_to(root / "experiments")
    except ValueError as exc:
        raise ValueError("series attempt escapes project experiments") from exc
    if allow_pending and not (run / "claim.json").is_file():
        return run
    paths = RunPaths.from_active_dir(root, run / "runtime")
    if paths.experiment_dir != run or paths.identity.experiment_id != attempt["experiment_id"]:
        raise ValueError("series attempt and experiment claim disagree")
    return run


def _verify_deferred_evidence(root: Path, state: Path,
                              attempt: Mapping[str, Any]) -> None:
    """A deferred route must have a retired crash fragment and bound evidence."""
    if attempt.get("status") != "UE4_CRASH_EXHAUSTED":
        raise ValueError("deferred route lacks an exhausted verified crash")
    retirement = attempt.get("retirement")
    if not isinstance(retirement, dict) or retirement.get("experiment_retired") is not True:
        raise ValueError("deferred crash attempt lacks retirement evidence")
    relative = Path(str(retirement.get("evidence_relpath", "")))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("deferred crash evidence path is invalid")
    evidence = root / relative / "evidence.json"
    if evidence.is_symlink() or not evidence.is_file():
        raise FileNotFoundError("deferred crash evidence missing: {}".format(evidence))
    try:
        evidence.resolve().relative_to(state / "crash_evidence")
    except ValueError as exc:
        raise ValueError("deferred crash evidence escapes this series") from exc
    digest = hashlib.sha256(evidence.read_bytes()).hexdigest()
    if digest != retirement.get("evidence_sha256"):
        raise ValueError("deferred crash evidence checksum differs")


def _size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("dashboard data directory is not an owned directory: {}".format(directory))
    total = 0
    for base, dirs, files in os.walk(str(directory), followlinks=False):
        dirs[:] = [name for name in dirs if not (Path(base) / name).is_symlink()]
        for name in files:
            path = Path(base) / name
            if path.is_symlink():
                continue
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                # Active capture is a mutable observation: verified retirement or an
                # atomic rename can remove any enumerated child before this stat.
                continue
    return total


@lru_cache(maxsize=256)
def _manifest_bytes(path: str, mtime_ns: int, manifest_size: int) -> int:
    """Count allocated bytes once per immutable episode, deduplicating hardlinks."""
    manifest_path = Path(path)
    manifest = _json(manifest_path)
    if manifest.get("status") != "complete":
        raise ValueError("dashboard cannot count unfinished raw episode")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("raw manifest lacks a file inventory")
    seen = set()
    allocated = 0
    for item in files:
        relative = Path(str(item.get("file", "")))
        expected = item.get("size")
        if (relative.is_absolute() or not relative.parts or ".." in relative.parts or
                not isinstance(expected, int) or expected < 0):
            raise ValueError("raw manifest has an invalid file path/size")
        file = manifest_path.parent / relative
        if file.is_symlink():
            raise ValueError("raw episode contains a symlinked manifest asset")
        stat = file.stat()
        if stat.st_size != expected:
            raise ValueError("raw file size differs from immutable manifest: {}".format(file))
        inode = (stat.st_dev, stat.st_ino)
        if inode not in seen:
            allocated += stat.st_blocks * 512
            seen.add(inode)
    allocated += manifest_path.stat().st_blocks * 512
    return allocated


def _last_log(path: Path) -> tuple[str, ...]:
    if not path.is_file():
        return ("leaderboard 尚未生成日志",)
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        tail = stream.read().decode("utf-8", errors="replace")
    lines = [_ANSI.sub("", line).strip() for line in tail.splitlines()]
    useful = [line for line in lines if line and not (
        "Warning" in line or line.startswith(("warnings.warn(", "features =",
                                            "improvement from the last ten iterations.")))]
    return tuple(useful[-4:]) or ("leaderboard 日志暂未有有效状态行",)


def _game_progress(log: Path) -> tuple[Optional[float], Optional[float]]:
    if not log.is_file():
        return None, None
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 65536))
        tail = stream.read().decode("utf-8", errors="replace")
    matches = list(_GAME.finditer(tail))
    if not matches:
        return None, None
    match = matches[-1]
    return float(match.group(1)), float(match.group(2))


def _carla_process_state(run: Optional[Path], root: Path) -> str:
    if run is None:
        return "未启动"
    file = run / "runtime/carla/carla.pid"
    if not file.is_file():
        return "启动中/已停止"
    try:
        pid = int(file.read_text(encoding="utf-8").strip())
        command = (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", errors="replace")
    except (ValueError, FileNotFoundError, ProcessLookupError):
        return "进程已退出，等待调度器判定"
    if "UE4Editor" not in command or str(root) not in command:
        return "PID 与本项目 CARLA 身份不符"
    return "运行中"


def _batch_exit(root: Path, series_id: str) -> tuple[Optional[int], Optional[str]]:
    """Read a detached job's immutable exit marker and final error line."""
    jobs = root / "state/job_logs"
    exit_file = jobs / (series_id + ".exit")
    if not exit_file.is_file():
        return None, None
    code = int(exit_file.read_text(encoding="utf-8").strip())
    if code == 0:
        return 0, None
    log = jobs / (series_id + ".log")
    if not log.is_file():
        raise FileNotFoundError("failed batch lacks its job log: {}".format(log))
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 65536))
        lines = stream.read().decode("utf-8", errors="replace").splitlines()
    errors = [line.strip() for line in lines if line.startswith((
        "RuntimeError:", "ValueError:", "FileNotFoundError:",
        "HEADLESS_CARLA_ERROR:", "CLOSED_LOOP_WORKER_ERROR:"))]
    return code, errors[-1] if errors else "批次失败；请查看 {}".format(log)


def _require_launch_ports(carla_port: int, tm_port: int) -> None:
    """Refuse a new detached batch before it allocates state or a tmux session."""
    from src.onsite_common.runtime.closed_loop_series import _port_free
    occupied = [port for port in (carla_port, tm_port) if not _port_free(port)]
    if occupied:
        raise RuntimeError(
            "Stage-1 launch refused: CARLA/TM port occupied {}; inspect the owner before retry".format(
                occupied))


def snapshot(root: Path, series_id: str) -> Dict[str, Any]:
    root = Path(root).resolve()
    series_id = validate_id(series_id)
    state = root / "state/closed_loop_series" / series_id
    from src.onsite_common.runtime.closed_loop_series import (
        _series_state_lock, _verify_missing_scenes,
    )
    # progress.json and missing_scenes.json are separate atomic files.  Read
    # and validate them under the same shared lock used by _write_progress,
    # otherwise a dashboard tick can observe the writer between replacements.
    with _series_state_lock(state, shared=True):
        request = _json(state / "request.json")
        progress = _json(state / "progress.json")
        if progress.get("schema_version") not in ("closed_loop_series_v2", "closed_loop_series_v3"):
            raise ValueError("dashboard does not support this series ledger schema")
        routes = progress.get("routes")
        if not isinstance(routes, dict) or len(routes) != len(request["routes"]):
            raise ValueError("series route ledger and frozen request disagree")
        missing_file = (root / "experiments" / request["stage"] / request["source"] /
                        series_id / "missing_scenes.json")
        if (any(record.get("status") == "DEFERRED_UE4_CRASH"
                for record in routes.values()) or missing_file.exists()):
            _verify_missing_scenes(root, state, request, progress)
    complete = 0
    censored = 0
    scored_failed = 0
    deferred_ids = []
    failures = 0
    pending_routes = 0
    crash_count = 0
    recovered_routes = 0
    score_values = {name: [] for name in _SCORE_NAMES}
    finalized_raw_bytes = 0
    collect_data = (request["collect_data"] if request["collect_data"] is not None
                    else request["drive_mode"] == "shadow")
    current_route = None
    current_run = None
    latest_run = None
    for route in request["routes"]:
        route_id = str(route["route_id"])
        record = routes[route_id]
        status = record["status"]
        attempts = record["attempts"]
        if status == "FAILED" and attempts:
            # The experiment directory may have been cleaned up after a failed
            # attempt (e.g. teacher mode crash retirement). In that case the
            # runtime directory no longer exists and we skip the recovery check.
            try:
                run = _owned_run(root, attempts[-1])
            except ValueError:
                # Runtime directory missing - experiment was cleaned up
                run = None
            if run is not None:
                summary_file = run / "report/summary.json"
                if summary_file.is_file():
                    summary = _json(summary_file)
                    if summary.get("finalization") == "offline_recovery_from_verified_completed_worker":
                        from src.onsite_common.runtime.closed_loop_series import _verify_terminal
                        if _verify_terminal(root, attempts[-1], collect_data) != "PASS":
                            raise ValueError("post-run recovery did not validate a completed route")
                        status = "PASS"
                    recovered_routes += 1
        crash_count += sum(item["status"] in ("UE4_CRASH", "UE4_CRASH_EXHAUSTED")
                           for item in attempts)
        if status in ("PASS", "SCORED_FAILED", "CAPTURED_BLOCKED"):
            complete += 1
            censored += status in ("CAPTURED_BLOCKED",)
            scored_failed += status == "SCORED_FAILED"
            run = _owned_run(root, attempts[-1])
            latest_run = run
            if collect_data:
                episode = RunPaths.from_active_dir(root, run / "runtime").raw_episode_dir
                manifest = episode / "manifest.json"
                stat = manifest.stat()
                finalized_raw_bytes += _manifest_bytes(
                    str(manifest), stat.st_mtime_ns, stat.st_size)
            for name in _SCORE_NAMES:
                card = _json(run / "report/closed_loop_scores" / (name + ".json"))
                if (card.get("evaluator_namespace") != name or
                        card.get("experiment_id") != attempts[-1]["experiment_id"] or
                        card.get("control_authority") != (
                            "teacher" if request["drive_mode"] == "teacher" else "uniad")):
                    raise ValueError("scorecard identity/authority mismatch in {}".format(run))
                expected_kind = ("censored_closed_loop" if status == "CAPTURED_BLOCKED"
                                 else "actual_closed_loop_partial" if status == "SCORED_FAILED"
                                 else "actual_closed_loop")
                if card.get("result_kind") != expected_kind:
                    raise ValueError("scorecard result kind disagrees with series status")
                value = card.get("total_score")
                if status == "CAPTURED_BLOCKED":
                    if value is not None:
                        raise ValueError("censored route had a numeric score")
                elif (not isinstance(value, (int, float)) or isinstance(value, bool)
                      or not math.isfinite(value)):
                    raise ValueError("completed route lacked a finite {} score".format(name))
                else:
                    score_values[name].append(float(value))
        elif status == "DEFERRED_UE4_CRASH":
            if not attempts:
                raise ValueError("deferred route has no crashed attempt")
            _verify_deferred_evidence(root, state, attempts[-1])
            deferred_ids.append(route_id)
        elif status in ("RUNNING", "INFRA_RETRY"):
            current_route = route_id
            current_run = _owned_run(root, attempts[-1], allow_pending=True) if attempts else None
        elif status == "PENDING":
            pending_routes += 1
        else:
            failures += 1
            if attempts:
                current_route = route_id
                try:
                    current_run = _owned_run(root, attempts[-1])
                except ValueError:
                    # Runtime directory missing - experiment was cleaned up
                    current_run = None
    display_run = current_run or latest_run
    resolved = (_json(display_run / "resolved_config.json")
                if display_run is not None and (display_run / "resolved_config.json").is_file()
                else None)
    raw = root / "data/raw/posttraining_v1/batches" / request["stage"] / request["source"] / series_id
    active_sensor = current_run / "results/sensor_stream_v1" if current_run else None
    leaderboard = display_run / "logs/evaluator.log" if display_run else None
    sim_seconds, ratio = _game_progress(leaderboard) if leaderboard else (None, None)
    means = {name: (statistics.mean(values) if values else None)
             for name, values in score_values.items()}
    batch_exit_code, batch_error = _batch_exit(root, series_id)
    state_name = ("RECOVERED_POSTRUN" if recovered_routes and not failures
                  else progress.get("status") or ("FAILED" if failures else "RUNNING"))
    if batch_exit_code not in (None, 0):
        state_name = ("USER_STOPPED" if progress.get("status") == "USER_STOPPED" else
                      "FAILED_AT_START" if not any(record["attempts"] for record in routes.values())
                      else "FAILED_PROCESS_EXIT")
    if batch_exit_code == 0 and state_name not in _TERMINAL:
        raise ValueError("batch process exited zero without a terminal route ledger")
    return {
        "series_id": series_id, "status": state_name,
        "batch_exit_code": batch_exit_code, "batch_error": batch_error,
        "routes_total": len(request["routes"]), "routes_complete": complete,
        "routes_censored": censored, "routes_failed": failures,
        "routes_pending": pending_routes,
        "routes_deferred": len(deferred_ids), "deferred_route_ids": deferred_ids,
        "routes_recovered": recovered_routes,
        "current_route": current_route, "current_run": str(current_run) if current_run else None,
        "display_run": str(display_run) if display_run else None,
        "drive_mode": request["drive_mode"], "model": (
            "teacher" if request["drive_mode"] == "teacher" else "uniad"),
        "workers": int(request.get("workers", 1)),
        "worker_state": progress.get("worker_state", {}),
        "worker_leaderboards": _worker_leaderboards(root, progress, request),
        "route_pool": request["route_pool"], "checkpoint": request["checkpoint"],
        "checkpoint_sha256": request["checkpoint_sha256"],
        "collect_data": collect_data,
        "teacher_version": resolved.get("teacher_version") if resolved else request["teacher_version"],
        "runner_variant": resolved.get("runner_variant") if resolved else request["variant"],
        "carla_state": _carla_process_state(current_run, root), "carla_crashes": crash_count,
        "b2d_mean": means["b2d_proxy"], "onsite_mean": means["competition_v1"],
        "scored_routes": len(score_values["b2d_proxy"]),
        "scored_failed_routes": scored_failed,
        "raw_dir": str(raw), "raw_bytes": finalized_raw_bytes,
        "active_capture_bytes": _size_bytes(active_sensor) if active_sensor else 0,
        "leaderboard_log": str(leaderboard) if leaderboard else None,
        "leaderboard_tail": _last_log(leaderboard) if leaderboard else ("等待首条路线",),
        "sim_seconds": sim_seconds, "sim_ratio": ratio,
        "series_git_commit": progress.get("git_commit"),
    }


def _worker_leaderboards(root: Path, progress: Mapping[str, Any],
                         request: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Per-worker leaderboard tail lines for running routes."""
    result = {}
    worker_state = progress.get("worker_state", {})
    routes = progress.get("routes", {})
    for wid, ws in worker_state.items():
        route_id = ws.get("current_route")
        if not route_id or ws.get("status") != "RUNNING":
            continue
        record = routes.get(str(route_id))
        if not record or not record.get("attempts"):
            continue
        attempt = record["attempts"][-1]
        rel = attempt.get("experiment_relpath")
        if not rel:
            continue
        run = root / rel
        lb = run / "logs" / "evaluator.log"
        result[wid] = _last_log(lb) if lb.is_file() else ("等待日志",)
    return result


def _format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return "{:.1f} {}".format(amount, unit)
        amount /= 1024
    raise AssertionError("unreachable")


def _format_mean(value: Optional[float], count: int) -> str:
    return "暂无可用分数" if value is None else "{:.2f}（{} 条已评分路线）".format(value, count)


def render(data: Mapping[str, Any]) -> str:
    workers = data.get("workers", 1)
    is_parallel = workers > 1
    if not is_parallel:
        return _render_single(data)
    return _render_parallel(data)


def _render_single(data: Mapping[str, Any]) -> str:
    """Single-worker layout: all info in one column."""
    lines = []
    lines.append("OnSite | 连续闭环批次  {}".format(data["status"]))
    lines.append("批次 {}  |  已评分 {}/{}  待运行 {}".format(
        data["series_id"], data["routes_complete"], data["routes_total"],
        data["routes_pending"]))
    lines.append("官方失败(有分) {}  UE4待补采 {}  运行/基础设施错误 {}".format(
        data["scored_failed_routes"], data["routes_deferred"], data["routes_failed"]))
    if data["deferred_route_ids"]:
        shown = ", ".join(data["deferred_route_ids"][:8])
        if len(data["deferred_route_ids"]) > 8:
            shown += " ..."
        lines.append("待补采路线 {}".format(shown))
    lines.append("模式 {}  模型 {}  路线池 {}  raw {}  加速 {}  并发 {}".format(
        data["drive_mode"], data["model"], data["route_pool"],
        "是" if data["collect_data"] else "否",
        data["runner_variant"] or "-", data.get("workers", 1)))
    checkpoint_name = ("无需学生权重" if data["checkpoint"] is None
                       else Path(data["checkpoint"]).name)
    checkpoint_sha = ("-" if data["checkpoint"] is None
                      else (data["checkpoint_sha256"][:12]
                            if data["checkpoint_sha256"] else "-"))
    lines.append("Teacher {}  |  起点 {}  SHA {}".format(
        data["teacher_version"] or "无", checkpoint_name, checkpoint_sha))
    if data["current_route"]:
        sim = ("等待启动" if data["sim_seconds"] is None else
               "{:.1f}s / {:.2f}x".format(data["sim_seconds"], data["sim_ratio"]))
        lines.append("当前路线 {}  |  仿真 {}  |  CARLA {}  崩溃 {}".format(
            data["current_route"], sim, data["carla_state"], data["carla_crashes"]))
    lines.append("")
    lines.append("B2D 均分 {}  |  OnSite 均分 {}".format(
        _format_mean(data["b2d_mean"], data["scored_routes"]),
        _format_mean(data["onsite_mean"], data["scored_routes"])))
    lines.append("raw {}  |  暂存 {}".format(
        _format_bytes(data["raw_bytes"]), _format_bytes(data["active_capture_bytes"])))
    if data["leaderboard_tail"]:
        lines.append("")
        for line in data["leaderboard_tail"]:
            lines.append("  " + line)
    if data["batch_error"]:
        lines.append("")
        lines.append("批次错误：" + data["batch_error"])
    return "\n".join(lines)


def _render_parallel(data: Mapping[str, Any]) -> str:
    """Parallel layout: left = batch status, right = per-worker leaderboard panels."""
    # --- Left column: batch status ---
    left = []
    left.append("OnSite | 连续闭环批次  {}".format(data["status"]))
    left.append("批次 {}  |  已评分 {}/{}  待运行 {}".format(
        data["series_id"], data["routes_complete"], data["routes_total"],
        data["routes_pending"]))
    left.append("官方失败(有分) {}  UE4待补采 {}  运行/基础设施错误 {}".format(
        data["scored_failed_routes"], data["routes_deferred"], data["routes_failed"]))
    if data["deferred_route_ids"]:
        shown = ", ".join(data["deferred_route_ids"][:6])
        if len(data["deferred_route_ids"]) > 6:
            shown += " ..."
        left.append("补采路线: {}".format(shown))
    left.append("")
    left.append("模式 {}  模型 {}  加速 {}  并发 {}".format(
        data["drive_mode"], data["model"],
        data["runner_variant"] or "-", data.get("workers", 1)))
    left.append("Teacher {}".format(data["teacher_version"] or "无"))
    checkpoint_name = ("无需学生权重" if data["checkpoint"] is None
                       else Path(data["checkpoint"]).name)
    checkpoint_sha = ("-" if data["checkpoint"] is None
                      else (data["checkpoint_sha256"][:12]
                            if data["checkpoint_sha256"] else "-"))
    left.append("起点 {}  SHA {}".format(checkpoint_name, checkpoint_sha))
    left.append("")
    left.append("B2D 均分 {}".format(
        _format_mean(data["b2d_mean"], data["scored_routes"])))
    left.append("OnSite 均分 {}".format(
        _format_mean(data["onsite_mean"], data["scored_routes"])))
    left.append("raw {}  |  暂存 {}  |  崩溃 {}".format(
        _format_bytes(data["raw_bytes"]),
        _format_bytes(data["active_capture_bytes"]),
        data["carla_crashes"]))
    left.append("")
    left.append("--- Workers ---")
    worker_state = data.get("worker_state", {})
    for wid in sorted(worker_state):
        ws = worker_state[wid]
        route = ws.get("current_route") or "-"
        status = ws.get("status", "IDLE")
        left.append("  [{}] {}  路线 {}".format(wid, status, route))
    if data["batch_error"]:
        left.append("")
        left.append("错误：" + data["batch_error"][:60])

    # --- Right column: per-worker leaderboard panels ---
    right = []
    right.append("--- Leaderboard ---")
    wlb_map = data.get("worker_leaderboards", {})
    n_running = sum(1 for ws in worker_state.values() if ws.get("status") == "RUNNING")
    # Adaptive lines per worker: fewer workers get more lines each
    max_lines_per_worker = max(2, min(6, 20 // max(1, n_running)))
    for wid in sorted(worker_state):
        ws = worker_state[wid]
        route = ws.get("current_route") or "-"
        wlb = wlb_map.get(wid)
        right.append("")
        right.append("[{}] 路线 {}".format(wid, route))
        if wlb:
            for line in wlb[-max_lines_per_worker:]:
                right.append("  " + line)
        else:
            right.append("  等待日志...")
    if not wlb_map and not any(ws.get("status") == "RUNNING" for ws in worker_state.values()):
        right.append("")
        right.append("等待 worker 启动...")

    # --- Join columns ---
    try:
        cols = os.get_terminal_size().columns
    except OSError:
        cols = 160
    lw = max(min(cols // 3, 50), 30)
    rw = max(cols - lw - 3, 40)
    output = []
    max_rows = max(len(left), len(right))
    for i in range(max_rows):
        l = left[i] if i < len(left) else ""
        r = right[i] if i < len(right) else ""
        l_vis = _visible_len(l)
        l_pad = l + " " * max(0, lw - l_vis)
        # Truncate right column by display width, not character count
        r_trunc = _truncate_display(r, rw)
        output.append(l_pad + " | " + r_trunc)
    return "\n".join(output)


def _truncate_display(text: str, max_width: int) -> str:
    """Truncate text to fit within max_width display columns."""
    clean = _ANSI.sub("", text)
    width = 0
    result = []
    for c in clean:
        w = 2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
        if width + w > max_width:
            break
        result.append(c)
        width += w
    return "".join(result)


def _visible_len(text: str) -> int:
    """Terminal display width: CJK chars count as 2 columns."""
    clean = _ANSI.sub("", text)
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
               for c in clean)


def _series_id(options: Sequence[str]) -> Optional[str]:
    values = []
    for index, token in enumerate(options):
        if token == "--series-id":
            if index + 1 == len(options):
                raise ValueError("--series-id requires a value")
            values.append(options[index + 1])
        elif token.startswith("--series-id="):
            values.append(token.partition("=")[2])
    if len(values) > 1:
        raise ValueError("only one --series-id is allowed")
    return validate_id(values[0]) if values else None


def _option_value(options: Sequence[str], flag: str) -> Optional[str]:
    values = []
    for index, token in enumerate(options):
        if token == flag:
            if index + 1 == len(options):
                raise ValueError("{} requires a value".format(flag))
            values.append(options[index + 1])
        elif token.startswith(flag + "="):
            values.append(token.partition("=")[2])
    return values[-1] if values else None


SERIES_PROVIDERS = {"uniad": "closed-loop-series"}


def _collection_dispatch(options: Sequence[str]) -> tuple[str, list[str]]:
    # Select a registered model provider before any batch state is created.
    forwarded = []
    models = []
    index = 0
    while index < len(options):
        token = options[index]
        if token == "--model":
            if index + 1 == len(options):
                raise ValueError("--model requires uniad or vad")
            models.append(options[index + 1])
            index += 2
            continue
        if token.startswith("--model="):
            models.append(token.partition("=")[2])
        else:
            forwarded.append(token)
        index += 1
    if len(models) != 1 or models[0] not in ("uniad", "vad"):
        raise ValueError("collection requires exactly one --model uniad|vad")
    model = models[0]
    for flag in ("--stage", "--source", "--drive-mode"):
        if _option_value(forwarded, flag) is None:
            raise ValueError("collection requires explicit {}".format(flag))
    if model not in SERIES_PROVIDERS:
        raise RuntimeError("{} closed-loop series adapter is not registered; do not run UniAD as {}".format(
            model.upper(), model.upper()))
    return model, forwarded


def launch_collection(root: Path, options: Sequence[str], interval: int = 15) -> int:
    root = Path(root).resolve()
    options = list(options)
    if "--help" in options or "-h" in options:
        print("usage: collect.sh --model uniad|vad --stage <stage> --source b2d|a|b "
              "--drive-mode uniad|teacher|shadow [model-specific options]")
        return 0
    model, forwarded = _collection_dispatch(options)
    command = ["bash", str(root / "scripts/onsite.sh"), SERIES_PROVIDERS[model]]
    user_id = _series_id(forwarded)
    if "--resume" in forwarded and user_id is None:
        raise ValueError("--resume requires --series-id")
    series_id = user_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    resolved = forwarded if user_id else ["--series-id", series_id, *forwarded]
    if "--dry-run" in forwarded:
        return subprocess.run(command + resolved, cwd=str(root)).returncode
    preflight = subprocess.run(command + resolved + ["--dry-run"], cwd=str(root),
                              check=True, text=True, stdout=subprocess.PIPE)
    preview = json.loads(preflight.stdout)
    request = preview["request"]
    if (preview["series_id"] != series_id or
            request["stage"] != _option_value(forwarded, "--stage") or
            request["source"] != _option_value(forwarded, "--source") or
            request["drive_mode"] != _option_value(forwarded, "--drive-mode") or
            Path(request["root"]).resolve() != root):
        raise ValueError("collection launcher preview identity/options disagree with request")
    state = root / "state/closed_loop_series" / series_id
    if "--resume" in forwarded and not state.is_dir():
        raise FileNotFoundError("requested series resume state is absent: {}".format(state))
    if "--resume" not in forwarded and state.exists():
        raise FileExistsError("series ID already exists: {}".format(state))
    from src.onsite_common.runtime.closed_loop import _require_clean_git_snapshot
    commit = _require_clean_git_snapshot(root)
    from src.onsite_common.runtime.series.capacity import validate_capacity
    from src.onsite_common.runtime.series.contracts import WorkerTuple
    from src.onsite_common.runtime.series.control import (
        active_entries, ensure_profile_available, register_active_series,
        reclaim_active_series_for_resume)
    tuples = tuple(WorkerTuple.from_mapping(item, index)
                   for index, item in enumerate(request.get("worker_tuples", [])))
    if not tuples:
        raise ValueError("collection request resolved no worker tuples")
    if "--resume" in forwarded:
        # Reclaim the exact dead series, including any task-owned CARLA/Xvfb
        # tuple left by a shutdown race, before checking global capacity.
        reclaim_active_series_for_resume(
            root, model, request["stage"], request["source"], series_id)
    if "--resume" not in forwarded:
        try:
            ensure_profile_available(root, model, request["stage"], request["source"])
        except RuntimeError as exc:
            # If a series is already active for this profile, switch to watch mode
            if "already active" in str(exc):
                from src.onsite_common.runtime.series.control import active_entries
                entries = [e for e in active_entries(root)
                           if e.get("model") == model and
                              e.get("stage") == request["stage"] and
                              e.get("source") == request["source"]]
                if entries:
                    active_id = entries[0]["series_id"]
                    print("批次 {} 已在运行，进入监视模式。Ctrl-C 退出。".format(active_id),
                          flush=True)
                    return watch(root, active_id, interval=15)
            raise
    else:
        conflicts = [entry for entry in active_entries(root)
                     if entry.get("series_id") != series_id]
        if conflicts:
            raise RuntimeError("another owned series is active; resume requires exclusive profile: {}".format(
                sorted(str(entry.get("series_id")) for entry in conflicts)))
    validate_capacity(root, tuples, int(__import__(
        "src.onsite_common.configuration.project", fromlist=["ProjectConfig"]
    ).ProjectConfig.load(root).collection_storage["min_free_bytes"]),
                      lambda port: __import__(
                          "src.onsite_common.runtime.closed_loop_series",
                          fromlist=["_port_free"]
                      )._port_free(port))
    rt = request["runtime"]
    _require_launch_ports(rt["carla"], rt["traffic_manager"])
    session = "onsite_collect_" + hashlib.sha256(series_id.encode()).hexdigest()[:12]
    if subprocess.run(["tmux", "has-session", "-t", session], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError("series tmux session is already active: {}".format(session))
    jobs = root / "state/job_logs"
    jobs.mkdir(parents=True, exist_ok=True)
    log = jobs / (series_id + ".log")
    exit_file = jobs / (series_id + ".exit")
    if "--resume" in forwarded:
        if log.exists() != exit_file.exists():
            raise RuntimeError("prior series launcher log/exit pair is incomplete")
        if exit_file.exists():
            if log.is_symlink() or exit_file.is_symlink() or not (
                    log.is_file() and exit_file.is_file()):
                raise ValueError("prior series launcher output is not an owned file pair")
            try:
                prior_exit = int(exit_file.read_text(encoding="utf-8").strip())
            except ValueError as exc:
                raise ValueError("prior series launcher exit code is invalid") from exc
            if prior_exit != 0:
                # Allow resume if progress.json exists with route data;
                # the exit code only reflects the last batch process, not data validity.
                progress_file = root / "state/closed_loop_series" / series_id / "progress.json"
                if not progress_file.is_file():
                    raise RuntimeError("failed prior batch has no progress ledger: {}".format(series_id))
                import json as _json
                prog = _json.loads(progress_file.read_text(encoding="utf-8"))
                if not prog.get("routes"):
                    raise RuntimeError("failed prior batch has empty route ledger: {}".format(series_id))
            # Per-route attempt logs and the ledger retain evidence. These two
            # launcher files are transient, and a fresh invocation needs a
            # fresh exit marker so the dashboard never reads stale success.
            log.unlink()
            exit_file.unlink()
    elif log.exists() or exit_file.exists():
        raise FileExistsError("series job output already exists")
    quoted = " ".join(shlex.quote(part) for part in command + resolved)
    shell = "cd {} && {} > {} 2>&1; rc=$?; printf '%s\\n' \"$rc\" > {}".format(
        shlex.quote(str(root)), quoted, shlex.quote(str(log)), shlex.quote(str(exit_file)))
    subprocess.run(["tmux", "new-session", "-d", "-s", session, "bash", "-lc", shell],
                   check=True)
    try:
        pane = subprocess.check_output(
            ["tmux", "display-message", "-p", "-t", session, "#{pane_pid}"],
            text=True).strip()
        launcher_pid = int(pane)
        register_active_series(
            root, model=model, stage=request["stage"], source=request["source"],
            series_id=series_id, request_sha256=preview["request_sha256"],
            git_commit=commit, tmux_session=session, launcher_pid=launcher_pid,
            workers=[dict(item.as_dict()) for item in tuples])
    except Exception:
        subprocess.run(["tmux", "kill-session", "-t", session], check=False)
        raise
    print("已启动批次 {}：模型 {}，来源 {}，{} 条路线，模式 {}，raw采集 {}，并发 {}。".format(
        series_id, model, request["source"], len(request["routes"]), request["drive_mode"],
        request["collect_data"], len(tuples)), flush=True)
    print("采集在 tmux {} 中继续；Ctrl-C 只退出监视界面。".format(session), flush=True)
    try:
        return watch(root, series_id, interval=interval, exit_file=exit_file)
    except KeyboardInterrupt:
        print("\n监视界面已退出；后台批次继续。用 series-status --series-id {} 可再查看。".format(
            series_id), flush=True)
        return 130


def watch(root: Path, series_id: str, interval: int = 15,
          exit_file: Optional[Path] = None, once: bool = False) -> int:
    if interval < 5 or interval > 60:
        raise ValueError("dashboard interval must be 5..60 seconds")
    if once:
        data = snapshot(root, series_id)
        print(render(data), flush=True)
        return data["batch_exit_code"] or 0
    started = time.monotonic()
    last_non_tty_key = None
    while True:
        try:
            data = snapshot(root, series_id)
        except FileNotFoundError:
            if exit_file is not None and exit_file.is_file():
                code = int(exit_file.read_text(encoding="utf-8").strip())
                print("批次在状态账本建立前退出；请检查 {}".format(
                    exit_file.with_suffix(".log")), flush=True)
                return code or 1
            if time.monotonic() - started > 90:
                raise
            time.sleep(2)
            continue
        display = render(data)
        if sys.stdout.isatty():
            sys.stdout.write("\033[H\033[2J")
            print(display, flush=True)
        else:
            key = (data["status"], data["current_route"], data["routes_complete"],
                   data["routes_failed"], data["routes_censored"],
                   data["batch_exit_code"], int((data["sim_seconds"] or 0) / 5))
            if key != last_non_tty_key:
                print(display, flush=True)
                last_non_tty_key = key
        if exit_file is not None and exit_file.is_file():
            code = int(exit_file.read_text(encoding="utf-8").strip())
            print("\n批次进程结束：exit={}，状态={}".format(code, data["status"]), flush=True)
            if code == 0 or data["status"] in _TERMINAL:
                from src.onsite_common.runtime.series.control import retire_series
                retire_series(root, series_id)
            return code
        if data["status"] in _TERMINAL and exit_file is None:
            from src.onsite_common.runtime.series.control import retire_series
            retire_series(root, series_id)
            return 0
        if data["status"] in ("FAILED", "FAILED_AT_START", "FAILED_PROCESS_EXIT") and exit_file is None:
            return 1
        time.sleep(interval)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "launch":
        options = args[1:]
        if options and options[0] == "--":
            options.pop(0)
        return launch_collection(ROOT, options)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--series-id", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=15)
    options = parser.parse_args(args)
    return watch(options.root, options.series_id, options.interval, once=options.once)


if __name__ == "__main__":
    raise SystemExit(main())
