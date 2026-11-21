"""Model-neutral, fail-closed resource snapshot and disk admission gate."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _command(argv: Sequence[str]) -> str:
    result = subprocess.check_output(
        list(argv), text=True, stderr=subprocess.STDOUT, timeout=10,
    ).strip()
    if not result:
        raise RuntimeError("resource command returned empty output: {}".format(argv))
    return result


def _gpu_inventory() -> list[dict[str, Any]]:
    output = _command([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    rows = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise ValueError("nvidia-smi GPU row must have six fields: {}".format(line))
        rows.append({
            "index": int(fields[0]), "name": fields[1],
            "memory_total_mib": int(fields[2]),
            "memory_used_mib": int(fields[3]),
            "memory_free_mib": int(fields[4]),
            "utilization_gpu_pct": int(fields[5]),
        })
    if not rows:
        raise RuntimeError("nvidia-smi reported no GPUs")
    return rows


def _memory_inventory() -> dict[str, int]:
    values = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        name, raw = line.split(":", 1)
        values[name] = int(raw.strip().split()[0]) * 1024
    for required in ("MemTotal", "MemAvailable", "MemFree"):
        if required not in values:
            raise ValueError("/proc/meminfo missing {}".format(required))
    return values


def snapshot(root: Path) -> dict[str, Any]:
    root = Path(root).resolve(strict=True)
    disk = shutil.disk_usage(root)
    inodes = os.statvfs(root)
    memory = _memory_inventory()
    load1, load5, load15 = os.getloadavg()
    return {
        "timestamp": time.time(), "root": str(root),
        "disk": {
            "total_bytes": disk.total, "used_bytes": disk.used,
            "free_bytes": disk.free, "available_bytes": disk.free,
            "filesystem": _command(["findmnt", "-T", str(root), "-no", "FSTYPE"]),
            "inode_total": inodes.f_files, "inode_free": inodes.f_ffree,
            "inode_used": inodes.f_files - inodes.f_ffree,
        },
        "gpu": _gpu_inventory(),
        "cpu": {"core_count": os.cpu_count() or 1,
                "load_1m": load1, "load_5m": load5, "load_15m": load15},
        "ram": {
            "total_bytes": memory["MemTotal"],
            "available_bytes": memory["MemAvailable"],
            "free_bytes": memory["MemFree"],
            "used_bytes": memory["MemTotal"] - memory["MemAvailable"],
        },
    }


def enforce_disk(snapshot_obj: Mapping[str, Any],
                 policy: Mapping[str, Any]) -> dict[str, Any]:
    hard_gib = float(policy["hard_disk_low_watermark_gb"])
    soft_gib = float(policy["soft_disk_low_watermark_gb"])
    if not all(math.isfinite(value) for value in (hard_gib, soft_gib)):
        raise ValueError("disk watermarks must be finite")
    if not 0 < hard_gib <= soft_gib:
        raise ValueError("disk watermarks must satisfy 0 < hard <= soft")
    free = int(snapshot_obj["disk"]["free_bytes"])
    hard, soft = int(hard_gib * 1024 ** 3), int(soft_gib * 1024 ** 3)
    state = "UNSAFE" if free < hard else "TIGHT" if free < soft else "SAFE"
    return {
        "state": state, "free_bytes": free,
        "hard_watermark_bytes": hard, "soft_watermark_bytes": soft,
        "allow_new_collection": state != "UNSAFE", "fail_closed": True,
    }


def write_snapshot(path: Path, obj: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)
