"""Terminal monitor for reproducible post-training runs.

This module reads only the atomic training-progress contract and process/GPU
telemetry. It never imports UniAD and never changes a running job.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]


def _progress_path(run_dir: Optional[Path]) -> Optional[Path]:
    if run_dir:
        candidate = run_dir / "training_progress_v1.json"
        if candidate.exists():
            return candidate
        # An explicit run directory must never silently display another run.
        return None
    candidates = sorted(
        ROOT.glob("experiments/**/posttraining_*/**/results/training_progress_v1.json"),
        key=lambda path: path.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def _read_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _trace_count(run_dir: Optional[Path]) -> int:
    if not run_dir:
        return 0
    path = run_dir / "replay_trace_v1.jsonl"
    if not path.exists():
        return 0
    try:
        with path.open("rb") as stream:
            return sum(1 for _ in stream)
    except OSError:
        return 0


def _process_alive(run_dir: Optional[Path]) -> bool:
    token = run_dir.name if run_dir else ""
    if not token:
        return False
    try:
        output = subprocess.check_output(["ps", "-eo", "args="], text=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return any(token in line and ("posttraining --mode" in line or
                                  "src.onsite_common.cli posttraining" in line or
                                  "src.onsite_uniad.training.posttraining_v1" in line)
               for line in output.splitlines())


def _gpu_rows() -> Iterable[str]:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [row.strip() for row in output.splitlines() if row.strip()]


def _fmt_seconds(value: Any) -> str:
    if value is None:
        return "--"
    seconds = max(0, int(float(value)))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def snapshot(run_dir: Optional[Path], total_steps: Optional[int]) -> Dict[str, Any]:
    path = _progress_path(run_dir)
    data = _read_json(path)
    if not data and run_dir:
        completed = _trace_count(run_dir)
        alive = _process_alive(run_dir)
        data = {"status": "RUNNING" if alive else ("STOPPED" if completed else "UNKNOWN"),
                "completed_steps": completed, "total_steps": total_steps}
    if total_steps is not None and not data.get("total_steps"):
        data["total_steps"] = total_steps
    if data.get("status") in {"RUNNING", "INITIALIZING", "SAVING"} and data.get("pid"):
        try:
            os.kill(int(data["pid"]), 0)
        except ProcessLookupError:
            data["status"] = "INTERRUPTED"
            data["error"] = "recorded training process exited before completion"
    data["progress_path"] = str(path) if path else None
    data["gpu"] = list(_gpu_rows())
    return data


def _render(data: Dict[str, Any], run_dir: Optional[Path]) -> str:
    completed = int(data.get("completed_steps") or 0)
    total = int(data.get("total_steps") or 0)
    ratio = (completed / total) if total else 0.0
    width = 32
    filled = min(width, int(width * ratio))
    bar = "#" * filled + "." * (width - filled)
    status = str(data.get("status", "UNKNOWN"))
    lines = [
        f"OnSite training | {status:<7} [{bar}] {completed}/{total or '?'} ({ratio:.1%})",
        f"mode={data.get('mode', '--')} stage={data.get('stage', '--')} "
        f"speed={float(data.get('steps_per_second') or 0):.3f} step/s "
        f"elapsed={_fmt_seconds(data.get('elapsed_seconds'))} "
        f"eta={_fmt_seconds(data.get('eta_seconds'))}",
        f"loss={data.get('last_loss', '--')} grad_l1={data.get('gradient_l1', '--')}",
        f"run_dir={run_dir or '--'}",
    ]
    metrics = data.get("metrics") or {}
    if metrics:
        selected = [key for key in ("mse_xy", "ade_m") if key in metrics]
        if selected:
            lines.append("metrics: " + " | ".join("{}={}".format(key, metrics[key]) for key in selected))
    gpus = data.get("gpu") or []
    if gpus:
        lines.append("GPU: " + " | ".join(gpus))
    if data.get("checkpoint"):
        lines.append(f"checkpoint={data['checkpoint']}")
    if data.get("error"):
        lines.append(f"error={data['error']}")
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, help="posttraining output directory")
    p.add_argument("--total-steps", type=int, help="fallback total for runs created before progress_v1")
    p.add_argument("--watch", action="store_true", help="refresh until PASS/FAIL or Ctrl-C")
    p.add_argument("--interval", type=float, default=5.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    run_dir = args.run_dir.resolve() if args.run_dir else None
    while True:
        data = snapshot(run_dir, args.total_steps)
        print("\033[2J\033[H" + _render(data, run_dir), flush=True)
        if not args.watch or str(data.get("status")) in {"PASS", "FAIL", "FAILED", "INTERRUPTED"}:
            return 0 if str(data.get("status")) in {"PASS", "RUNNING"} else 1
        time.sleep(max(0.5, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
