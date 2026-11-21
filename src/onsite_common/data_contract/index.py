"""Parquet index of immutable raw episodes; never modifies an episode.

Only explicit run_identity metadata earns a stage/source/scene/time label.
Older episodes remain legacy_unknown even when a route number looks familiar.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from src.onsite_common.experiments.identity import RunIdentity


def build_episode_index(raw_root: Path, output: Path) -> None:
    """Rebuild a derived Parquet lookup from frozen posttraining_v1 episodes."""
    if output.suffix != ".parquet":
        raise ValueError("posttraining episode index must be Parquet")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for frozen Parquet indexes") from exc

    raw_root, output = Path(raw_root), Path(output)
    schema = pa.schema([
        ("schema_version", pa.string()),
        ("episode_id", pa.string()),
        ("relative_path", pa.string()),
        ("stage", pa.string()),
        ("source", pa.string()),
        ("batch_id", pa.string()),
        ("scene", pa.string()),
        ("raw_layout", pa.string()),
        ("timestamp", pa.string()),
        ("model", pa.string()),
        ("experiment_id", pa.string()),
        ("scenario_family", pa.string()),
        ("route_id", pa.string()),
        ("split", pa.string()),
        ("size_bytes", pa.int64()),
        ("validity", pa.string()),
        ("checksum_manifest", pa.string()),
    ])
    rows: List[Dict[str, Any]] = []
    episodes_root = raw_root / "episodes"
    legacy = sorted(episodes_root.iterdir()) if episodes_root.exists() else []
    old_batches = sorted((raw_root / "batches").glob("*/*/*/episodes/*"))
    scene_batches = sorted((raw_root / "batches").glob("*/*/*/*/episodes/*"))
    for episode in legacy + old_batches + scene_batches:
        if not episode.is_dir() or episode.is_symlink():
            raise ValueError("non-directory entry in frozen episodes: {}".format(episode))
        metadata_path = episode / "episode.json"
        manifest_path = episode / "manifest.json"
        if not metadata_path.is_file():
            raise ValueError("raw episode missing episode.json: {}".format(episode))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        episode_id = metadata["identity"]["episode_id"]
        if episode_id != episode.name:
            raise ValueError("raw episode identity/path mismatch: {}".format(episode))
        run_data = metadata.get("run_identity")
        if run_data is None:
            identity = None
        else:
            identity = RunIdentity(**run_data)
            if identity.experiment_id != episode_id:
                raise ValueError("raw episode ID differs from run identity: {}".format(episode))
            if identity.batch_id is None:
                expected = raw_root / "episodes" / episode_id
                layout = "legacy_flat"
            else:
                batch_root = (raw_root / "batches" / identity.stage /
                              identity.source / identity.batch_id)
                old_path = batch_root / "episodes" / episode_id
                scene_path = batch_root / identity.scene / "episodes" / episode_id
                if episode == scene_path:
                    expected, layout = scene_path, "scene_v1"
                elif episode == old_path:
                    expected, layout = old_path, "legacy_batch_v1"
                else:
                    raise ValueError("raw episode is outside its recorded batch/scene: {}".format(episode))
            if episode != expected:
                raise ValueError("raw episode is outside its recorded batch: {}".format(episode))
        if identity is None and episode.parent != episodes_root:
            raise ValueError("batched raw episode requires explicit run identity")
        if identity is None:
            layout = "legacy_flat"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["episode_id"] != episode_id:
                raise ValueError("raw manifest identity mismatch: {}".format(manifest_path))
            validity = manifest["status"]
            size_bytes = sum(int(item["size"]) for item in manifest["files"])
            checksum_manifest = str(manifest_path.relative_to(raw_root))
        else:
            validity, size_bytes, checksum_manifest = "incomplete", 0, ""
        fields = {
            name: getattr(identity, name) if identity is not None else "legacy_unknown"
            for name in ("stage", "source", "scene", "timestamp", "model", "experiment_id")
        }
        fields["batch_id"] = (identity.batch_id if identity is not None and
                               identity.batch_id is not None else "legacy_flat")
        rows.append(dict(schema_version="posttraining_episode_index_v4",
                         raw_layout=layout,
                         episode_id=episode_id,
                         relative_path=str(episode.relative_to(raw_root)),
                         scenario_family=metadata["identity"]["scenario_family"],
                         route_id=str(metadata["identity"]["route_id"]),
                         split=metadata.get("split", "unspecified"),
                         size_bytes=size_bytes, validity=validity,
                         checksum_manifest=checksum_manifest, **fields))
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    with tempfile.NamedTemporaryFile(prefix=".episode-index-", suffix=".parquet",
                                     dir=str(output.parent), delete=False) as stream:
        temporary = Path(stream.name)
    try:
        pq.write_table(table, temporary, compression="zstd")
        os.replace(str(temporary), str(output))
    finally:
        if temporary.exists():
            temporary.unlink()
