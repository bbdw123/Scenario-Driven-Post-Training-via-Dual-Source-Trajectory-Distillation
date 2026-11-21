"""Shared resource gate for a selected stage policy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.runtime.resource import enforce_disk, snapshot, write_snapshot

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-gpus", type=int, default=1)
    args = parser.parse_args()
    if args.require_gpus < 1:
        raise ValueError("--require-gpus must be positive")
    project = ProjectConfig.load(args.root)
    policy = project.collection_storage
    observed = snapshot(args.root)
    disk = enforce_disk(observed, policy)
    gpus = observed["gpu"]
    output = args.output.resolve()
    parent = output if output.exists() else output.parent
    checks = {
        "disk_free_above_hard_watermark": disk["allow_new_collection"],
        "inode_availability": observed["disk"]["inode_free"] > 0,
        "required_gpu_count": len(gpus) >= args.require_gpus,
        "gpu_free_vram_for_worker": len(gpus) >= args.require_gpus and all(
            int(gpu["memory_free_mib"]) >= 1024 for gpu in gpus[:args.require_gpus]),
        "output_permissions": os.access(parent, os.W_OK),
    }
    result = {
        "schema_version": "resource_preflight_v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks, "snapshot": observed,
        "disk_policy": disk, "policy": policy,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_snapshot(output / "resource_preflight.json", result)
    lines = ["# Resource Preflight", "", "Status: {}".format(result["status"]), ""]
    lines.extend("- [{}] {}".format("x" if passed else " ", name)
                 for name, passed in checks.items())
    lines.extend([
        "", "- disk free: {:.2f} GiB".format(observed["disk"]["free_bytes"] / 1024 ** 3),
        "- disk state: {}".format(disk["state"]),
        "- GPUs observed: {}".format(len(gpus)),
    ])
    (output / "RESOURCE_PREFLIGHT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
