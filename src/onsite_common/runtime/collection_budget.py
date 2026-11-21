#!/usr/bin/env python3
"""Hard/soft disk gate for collection launch; never deletes data."""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--estimated-bytes", type=int, required=True)
    ap.add_argument("--soft-free-bytes", type=int, required=True)
    ap.add_argument("--hard-free-bytes", type=int, required=True)
    a = ap.parse_args()
    free = shutil.disk_usage(Path(a.root)).free
    if a.hard_free_bytes <= 0 or a.soft_free_bytes < a.hard_free_bytes:
        raise SystemExit("invalid storage thresholds")
    if free - a.estimated_bytes < a.hard_free_bytes:
        raise SystemExit(f"STORAGE_HARD_STOP free={free} estimated={a.estimated_bytes}")
    if free - a.estimated_bytes < a.soft_free_bytes:
        raise SystemExit(f"STORAGE_SOFT_STOP free={free} estimated={a.estimated_bytes}")
    print(f"STORAGE_GATE=PASS free={free} estimated={a.estimated_bytes}")


if __name__ == "__main__":
    raise SystemExit(main())
