"""Deterministic 3/1/1 B2D220 split from an explicit project seed.

This module does not own a seed. The caller supplies the single project seed
resolved from protocol/configs/project.yaml, and the frozen split manifest
records the value and source hash.
"""
from __future__ import annotations

import hashlib

ALGORITHM_VERSION = "stable_hash_sort_v1"


def assignment_order(route_ids: list[str], family: str, seed: int) -> list[str]:
    if not family or len(route_ids) != 5 or len(set(route_ids)) != 5:
        raise ValueError("family requires exactly five unique route IDs")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("split seed must be an explicit uint32 project seed")
    return sorted(
        route_ids,
        key=lambda rid: hashlib.sha256(f"{seed}|{family}|{rid}".encode()).hexdigest(),
    )


def assign_311(route_ids: list[str], family: str, seed: int) -> list[dict[str, str]]:
    ordered = assignment_order(route_ids, family, seed)
    splits = ("train_seed", "train_seed", "train_seed", "iterative_validation", "frozen_holdout")
    return [{"route_id": rid, "split": split} for rid, split in zip(ordered, splits)]
