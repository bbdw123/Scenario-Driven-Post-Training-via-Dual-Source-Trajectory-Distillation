"""Audit and align a bounded writer tail after a verified blocked-route stop.

This is an explicit censored-episode transformation. It never fills missing
Teacher/world observations, changes retained JSONL bytes, or assigns a score.
Interior gaps, mismatched frames, incomplete CARLA cleanup and a tail loss
above five callbacks fail instead of producing raw data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class AlignedEarlyStop:
    metric: Path
    shadow: Path
    world: Path
    v4: Path
    reason: Path
    manifest: Path


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> Tuple[List[bytes], List[Dict[str, Any]]]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError("early-stop source missing or linked: {}".format(path))
    lines = path.read_bytes().splitlines(keepends=True)
    values: List[Dict[str, Any]] = []
    for number, line in enumerate(lines, 1):
        if not line.endswith(b"\n"):
            raise ValueError("unflushed JSONL tail at {}:{}".format(path, number))
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("non-object JSONL row at {}:{}".format(path, number))
        values.append(value)
    if not values:
        raise ValueError("empty early-stop source: {}".format(path))
    return lines, values


def _step(row: Dict[str, Any], source: str) -> int:
    value = row.get("agent_step")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("{} row lacks integer agent_step".format(source))
    return value


def _frame(row: Dict[str, Any], source: str) -> int:
    value = row.get("carla_world_frame") if source == "metric" else row.get("world_frame")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("{} row lacks integer CARLA world frame".format(source))
    return value


def align_blocked_stop(run_dir: Path, results_dir: Path, *, teacher_version: str = "teacher_v4_multimodal", max_tail_loss: int = 5) -> AlignedEarlyStop:
    """Create exact-byte common-prefix streams with a SHA/count ledger."""
    run_dir, results_dir = Path(run_dir).resolve(), Path(results_dir).resolve()
    reason = results_dir / "early_stop_reason.json"
    if not reason.is_file() or reason.is_symlink():
        raise FileNotFoundError("verified blocked-stop reason missing")
    terminal = json.loads(reason.read_text(encoding="utf-8"))
    if terminal.get("status") != "EARLY_STOP_BLOCKED" or terminal.get("reason") != "low_speed_and_no_displacement":
        raise ValueError("not a verified blocked-route stop")
    if not isinstance(terminal.get("carla_elapsed_seconds"), (int, float)):
        raise ValueError("blocked-stop elapsed time missing")
    if (run_dir / "infrastructure_failure_v1.json").exists():
        raise ValueError("UE4 infrastructure failure cannot be aligned as blocked driving")
    stop_log = run_dir.parent / "logs/carla_stop.log"
    if not stop_log.is_file() or "HEADLESS_CARLA_STOP=PASS" not in stop_log.read_text(encoding="utf-8"):
        raise ValueError("owned CARLA stop was not confirmed")
    sources = {
        "metric": results_dir / "metric_info_v1.jsonl",
        "shadow": run_dir / "{}_shadow_v1.jsonl".format(teacher_version),
        "world": run_dir / "carla_world_observer_v1.jsonl",
        "sensor": results_dir / "sensor_stream_v1/frames_v1.jsonl",
    }
    if teacher_version == "teacher_v4_multimodal":
        sources["v4"] = run_dir / "teacher_v4_live_scores_v1.jsonl"
    loaded = {name: _rows(path) for name, path in sources.items()}
    metric = loaded["metric"][1]
    if len(metric) < 20 or abs(float(metric[-1]["carla_elapsed_seconds"])
                               - float(terminal["carla_elapsed_seconds"])) > 0.25:
        raise ValueError("blocked-stop terminal does not match metric timeline")
    prefix = min(len(loaded[name][1]) for name in ("metric", "shadow", "world", "sensor"))
    if prefix < 20 or any(len(loaded[name][1]) - prefix > max_tail_loss
                          for name in ("metric", "shadow", "world", "sensor")):
        raise ValueError("early-stop writer tail exceeds bounded loss")
    start = _step(metric[0], "metric")
    for index in range(prefix):
        m = metric[index]
        if _step(m, "metric") != start + index:
            raise ValueError("metric agent steps are not contiguous")
        for name in ("shadow", "world", "sensor"):
            row = loaded[name][1][index]
            if _step(row, name) != _step(m, "metric"):
                raise ValueError("interior {} agent-step gap/mismatch".format(name))
            if name != "sensor" and _frame(row, name) != _frame(m, "metric"):
                raise ValueError("interior {} world-frame mismatch".format(name))
    if len(loaded["sensor"][1]) != prefix:
        raise ValueError("sensor stream has unmatched extra frames; do not guess RGB history")
    retained_v4 = []
    if "v4" in loaded:
        v4 = loaded["v4"][1]
        retained_v4 = [row for row in v4 if _step(row, "v4") < start + prefix]
        if len(v4) - len(retained_v4) > max_tail_loss or v4[:len(retained_v4)] != retained_v4:
            raise ValueError("v4 scores contain an interior or excessive tail mismatch")
        metric_by_step = {_step(row, "metric"): row for row in metric[:prefix]}
        seen = set()
        for row in retained_v4:
            step = _step(row, "v4")
            if step in seen or step not in metric_by_step or _frame(row, "v4") != _frame(metric_by_step[step], "metric"):
                raise ValueError("v4 score frame mismatch or duplicate")
            seen.add(step)
    events = results_dir / "event_timeline_v1.jsonl"
    if events.is_file():
        for line in events.read_bytes().splitlines():
            if line.strip():
                event = json.loads(line)
                if event.get("frame") not in {_frame(row, "metric") for row in metric[:prefix]}:
                    raise ValueError("event outside aligned metric prefix")
    destination = run_dir.parent / "recovery"
    destination.mkdir(exist_ok=True)
    targets = {name: destination / (name + "_aligned_prefix_v1.jsonl")
               for name in sources if name != "sensor"}
    retained = {"metric": prefix, "shadow": prefix, "world": prefix,
                "sensor": prefix}
    if "v4" in sources:
        retained["v4"] = len(retained_v4)
    for name, target in targets.items():
        payload = b"".join(loaded[name][0][:retained[name]])
        if target.exists():
            if target.is_symlink() or target.read_bytes() != payload:
                raise ValueError("existing aligned stream differs: {}".format(target))
        else:
            with target.open("xb") as out:
                out.write(payload)
    ledger = {
        "schema_version": "early_stop_alignment_v1",
        "terminal_status": "EARLY_STOP_BLOCKED",
        "terminal_reason_sha256": _sha(reason),
        "terminal_elapsed_seconds": terminal["carla_elapsed_seconds"],
        "retained_last_agent_step": _step(metric[prefix - 1], "metric"),
        "retained_last_world_frame": _frame(metric[prefix - 1], "metric"),
        "whole_route_completed": False,
        "formal_score_available": False,
        "max_tail_loss": max_tail_loss,
        "streams": {name: {"source_path": str(path), "source_sha256": _sha(path),
                           "source_rows": len(loaded[name][1]), "retained_rows": retained[name],
                           "dropped_tail_rows": len(loaded[name][1]) - retained[name],
                           "aligned_sha256": (_sha(targets[name]) if name in targets else _sha(path))}
                    for name, path in sources.items()},
    }
    manifest = destination / "alignment_manifest_v1.json"
    payload = json.dumps(ledger, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    if manifest.exists():
        if manifest.is_symlink() or manifest.read_bytes() != payload:
            raise ValueError("existing early-stop alignment ledger differs")
    else:
        with manifest.open("xb") as out:
            out.write(payload)
    return AlignedEarlyStop(targets["metric"], targets["shadow"], targets["world"],
                            targets.get("v4", run_dir / "teacher_v4_live_scores_v1.jsonl"),
                            reason, manifest)
