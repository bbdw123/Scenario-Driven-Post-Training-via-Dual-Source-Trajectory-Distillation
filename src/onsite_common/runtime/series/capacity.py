"""Pre-launch validation for parallel worker tuples."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .contracts import WorkerTuple, validate_worker_tuples


def validate_capacity(root: Path, tuples: Sequence[WorkerTuple], min_free_bytes: int,
                      port_free: Callable[[int], bool], *, check_ports: bool = True) -> Mapping[str, Any]:
    """Validate every requested tuple before state/tmux allocation."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    validate_worker_tuples(tuples, len(tuples))
    free_bytes = shutil.disk_usage(str(root)).free
    if free_bytes < min_free_bytes:
        raise RuntimeError("disk low watermark before parallel launch: free={}".format(free_bytes))
    occupied = []
    if check_ports:
        for item in tuples:
            for port in (item.carla_port, item.traffic_manager_port):
                if not port_free(port):
                    occupied.append(port)
    if occupied:
        raise RuntimeError("parallel launch refused; owned tuple ports are occupied: {}".format(
            sorted(set(occupied))))
    displays = []
    for item in tuples:
        socket_path = Path("/tmp/.X11-unix/X{}".format(item.display_num))
        lock_path = Path("/tmp/.X{}-lock".format(item.display_num))
        if socket_path.exists() or lock_path.exists():
            displays.append(item.display_num)
    if displays:
        raise RuntimeError("parallel launch refused; X displays are occupied: {}".format(displays))
    return {
        "root": str(root),
        "workers": len(tuples),
        "free_bytes": free_bytes,
        "tuples": [item.as_dict() for item in tuples],
        "ports_checked": bool(check_ports),
    }
