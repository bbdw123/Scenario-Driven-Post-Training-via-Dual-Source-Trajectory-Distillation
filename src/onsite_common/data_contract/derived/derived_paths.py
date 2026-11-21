"""Locate a derived episode by its recorded identity, never by route or mtime."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.onsite_common.experiments.identity import RunIdentity, validate_id


def derived_episode_path(derived_root: Path, episode: Path,
                         metadata: Mapping[str, Any]) -> Path:
    """Place new batch data under stage/source/batch while preserving old flat data.

    This is a read-only identity check until the caller creates its derived
    output. A batch identity must match the physical raw path exactly.
    """
    episode, derived_root = Path(episode).resolve(), Path(derived_root).resolve()
    episode_id = validate_id(metadata["identity"]["episode_id"])
    if episode.name != episode_id or episode.parent.name != "episodes":
        raise ValueError("derived source is not an identity-matched raw episode")
    raw_data = metadata.get("run_identity")
    if raw_data is None:
        if len(episode.parts) >= 7 and (
                episode.parts[-6] == "batches" or episode.parts[-7] == "batches"):
            raise ValueError("batched raw requires explicit run_identity")
        frozen_root = episode.parents[1]
        relative = Path(episode_id)
    else:
        identity = RunIdentity(**raw_data)
        if identity.experiment_id != episode_id:
            raise ValueError("raw run_identity differs from episode ID")
        if identity.batch_id is None:
            if len(episode.parts) >= 7 and (
                episode.parts[-6] == "batches" or episode.parts[-7] == "batches"):
                raise ValueError("batched raw requires recorded batch_id")
            frozen_root = episode.parents[1]
            relative = Path(episode_id)
        else:
            batch = ("batches", identity.stage, identity.source,
                     identity.batch_id)
            old_suffix = batch + ("episodes", episode_id)
            scene_suffix = batch + (identity.scene, "episodes", episode_id)
            if episode.parts[-7:] == scene_suffix:
                frozen_root = episode.parents[6]
            elif episode.parts[-6:] == old_suffix:
                frozen_root = episode.parents[5]
            else:
                raise ValueError("batched raw path differs from run_identity")
            relative = Path(identity.stage) / identity.source / identity.batch_id / episode_id
    if derived_root == frozen_root or frozen_root in derived_root.parents:
        raise ValueError("derived output cannot write inside immutable raw root")
    return derived_root / relative
