"""Model-neutral offline input audit for future native observation replay.

The immutable episode records input completeness. Numerical model parity has
its own derived evidence and is never inferred from frame IDs or JPEG presence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ..data_contract.raw.episode import validate_episode_manifest

SCHEMA_VERSION = "observation_replay_audit_v1"
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def build_input_audit(episode: Path, derived_root: Path) -> Path:
    """Verify saved consumed frames without spending a model forward."""
    episode = Path(episode).resolve()
    derived_root = Path(derived_root).resolve()
    validate_episode_manifest(episode)
    metadata = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    refs_path = episode / "model_input_refs_v1.parquet"
    refs = pq.read_table(refs_path).to_pylist() if refs_path.is_file() else []
    forward_ids = []
    missing = []
    for row in refs:
        forward_id = row["model_forward_id"]
        if (isinstance(forward_id, bool) or not isinstance(forward_id, int)
                or forward_ids and forward_id <= forward_ids[-1]):
            raise ValueError("replay input forward IDs must strictly increase")
        history = row.get("history_forward_ids")
        if history != forward_ids + [forward_id] or row.get("history_length") != len(history):
            raise ValueError("replay input causal history is incomplete")
        forward_ids.append(forward_id)
        for camera in CAMERAS:
            frame = row[camera.lower() + "_frame_id"]
            path = episode / "rgb_sensor_frames" / camera / "{:08d}.jpg".format(frame)
            if not path.is_file():
                missing.append("{}:{}".format(camera, frame))
    inputs_complete = bool(refs) and not missing
    from src.onsite_common.data_contract.derived.derived_paths import derived_episode_path
    target = derived_episode_path(derived_root, episode, metadata) / SCHEMA_VERSION
    target.mkdir(parents=True, exist_ok=True)
    existing = target / "manifest.json"
    if existing.is_file():
        prior = json.loads(existing.read_text(encoding="utf-8"))
        if prior.get("parity_tested") is True:
            raise ValueError("input audit cannot overwrite measured numerical parity evidence")
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_episode_id": metadata["identity"]["episode_id"],
        "source_manifest_sha256": hashlib.sha256(
            (episode / "manifest.json").read_bytes()).hexdigest(),
        "source_code_commit": metadata.get("code", {}).get("root_git_commit"),
        "checkpoint_sha256": metadata.get("student", {}).get("checkpoint_sha256"),
        "forward_count": len(refs),
        "missing_sensor_frames": missing,
        "inputs_complete": inputs_complete,
        "parity_tested": False,
        "parity_pass": None,
        "parity_evidence_ref": None,
        "note": "input audit only; model preprocessing/forward/control parity not tested",
    }
    encoded = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode("utf-8")
    temporary = target / "manifest.json.tmp"
    temporary.write_bytes(encoded)
    os.replace(temporary, target / "manifest.json")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--derived-root", type=Path, default=Path("data/derived"))
    args = parser.parse_args()
    print(build_input_audit(args.episode, args.derived_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
