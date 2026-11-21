"""Compare native and derived UniAD sample descriptors without inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

PARITY_FIELDS = (
    "keys", "shape", "dtype", "mask", "trajectory", "command",
    "ego_state", "temporal_history",
)


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("sample descriptor must be a JSON object: {}".format(path))
    return value


def compare(native: Mapping[str, Any], derived: Mapping[str, Any]) -> dict[str, Any]:
    missing = [name for name in PARITY_FIELDS
               if name not in native or name not in derived]
    mismatches = [name for name in PARITY_FIELDS
                  if name not in missing and native[name] != derived[name]]
    return {
        "status": "FAIL" if missing or mismatches else "PASS",
        "missing": missing,
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(load(args.native), load(args.derived))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
