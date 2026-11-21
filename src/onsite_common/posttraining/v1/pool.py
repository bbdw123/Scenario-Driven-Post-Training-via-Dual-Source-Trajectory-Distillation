"""Self-contained round directories for admitted B-route training episodes."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Callable, FrozenSet, Mapping, Optional

from ...data_contract.raw.map_provenance import require_episode_official_map
from .artifacts import load_json, sha256_file, write_json
from .data_preparation.manifest import _selection_indices


_SCHEMA = "takeover_round_pool_v2"
_ACCEPTED_SCHEMAS = frozenset(("takeover_round_pool_v1", _SCHEMA))
_ROLES = frozenset(("teacher_takeover", "m0_anchor"))
_POOL_SCENARIO_CONTROL_PROFILES = frozenset(("official_unmodified",))


def pool_dir(root: Path, round_index: int) -> Path:
    if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
        raise ValueError("round index must be a positive integer")
    return root / "data/posttraining/b" / ("round-%02d" % round_index)


def pool_path(root: Path, round_index: int) -> Path:
    return pool_dir(root, round_index) / "pool.json"


def _episode_path(root: Path, round_index: int, entry) -> Path:
    relative = Path(entry["raw_episode"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("pool episode path must be project-relative")
    episode = (root / relative).resolve(strict=True)
    episode.relative_to((pool_dir(root, round_index) / "episodes").resolve(strict=True))
    if sha256_file(episode / "manifest.json") != entry["raw_manifest_sha256"]:
        raise ValueError("pool raw manifest changed: " + str(episode))
    return episode



@dataclass(frozen=True)
class _ScoreSelection:
    scores: Mapping[str, float]
    include_route_ids: FrozenSet[str]


def _score_selection(root: Path, pool: Mapping[str, Any]) -> Optional[_ScoreSelection]:
    """Resolve the immutable official M0 score source for this active pool."""
    policy = pool.get("score_selection")
    if policy is None:
        return None
    if (not isinstance(policy, Mapping) or policy.get("total_score_lt") != 60
            or policy.get("sample_role") != "teacher_takeover"):
        raise ValueError("round pool score selection requires Teacher takeover and total_score < 60")
    relative = Path(policy.get("baseline_manifest", ""))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("round pool baseline manifest must be project-relative")
    path = root / relative
    path.resolve(strict=True).relative_to((root / "data/external/onsite/b").resolve(strict=True))
    if path.is_symlink() or sha256_file(path) != policy.get("baseline_manifest_sha256"):
        raise ValueError("round pool baseline manifest hash mismatch")
    manifest = load_json(path)
    rows = manifest.get("scores")
    if (manifest.get("evaluator_namespace") != "competition_v1"
            or manifest.get("scene_count") != 20 or not isinstance(rows, list) or len(rows) != 20):
        raise ValueError("round pool baseline requires twenty official OnSite scores")
    inventory = load_json(root / "protocol/manifests/sources/official_b_runtime.json").get("competition_maps")
    if not isinstance(inventory, Mapping) or len(inventory) != 20:
        raise ValueError("round pool baseline requires the registered official B route inventory")
    includes = policy.get("include_route_ids", [])
    if (not isinstance(includes, list)
            or any(not isinstance(route, str) or not route for route in includes)
            or len(includes) != len(set(includes)) or not set(includes).issubset(inventory)):
        raise ValueError("round pool explicit include routes must be unique registered route strings")
    scores = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("round pool baseline score must be an object")
        route = row.get("route_id")
        value = row.get("total_score")
        member = Path(row.get("member", ""))
        if (not isinstance(route, str) or not route or route in scores
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 100
                or member.is_absolute() or ".." in member.parts):
            raise ValueError("round pool baseline has an invalid or duplicate route score")
        card_path = path.parent / member
        card_path.resolve(strict=True).relative_to(path.parent.resolve(strict=True))
        if card_path.is_symlink() or sha256_file(card_path) != row.get("sha256"):
            raise ValueError("round pool baseline score file hash mismatch: " + route)
        card = load_json(card_path)
        card_score = card.get("total_score")
        if (isinstance(card_score, bool) or not isinstance(card_score, (int, float))
                or not math.isfinite(card_score) or not 0 <= card_score <= 100):
            raise ValueError("round pool baseline has an invalid official score: " + route)
        if (card.get("evaluator_namespace") != "competition_v1"
                or card.get("drive_mode") != "uniad" or card.get("control_authority") != "uniad"
                or card.get("score_status") not in ("evaluated", "evaluated_partial_route")
                or card.get("total_score") != value
                or member.name != "route_" + route + "_competition_v1.json"):
            raise ValueError("round pool baseline differs from its official score: " + route)
        scores[route] = float(value)
    if set(scores) != set(inventory):
        raise ValueError("round pool baseline route coverage differs from the official B inventory")
    return _ScoreSelection(scores, frozenset(includes))


def _require_score_selected(selection: Optional[_ScoreSelection], route_id: str,
                            sample_role: str) -> None:
    if selection is None:
        return
    if sample_role != "teacher_takeover":
        raise ValueError("score-selected round pool accepts only Teacher takeover episodes")
    if (route_id not in selection.scores
            or (selection.scores[route_id] >= 60 and route_id not in selection.include_route_ids)):
        raise ValueError("route is not below the M0 official score threshold or explicitly included: " + route_id)


def read_pool(root: Path, round_index: int):
    path = pool_path(root, round_index)
    pool = load_json(path)
    entries = pool.get("episodes")
    if (pool.get("schema_version") not in _ACCEPTED_SCHEMAS
            or pool.get("round_index") != round_index
            or not isinstance(entries, list) or not entries):
        raise ValueError("invalid or empty round pool: " + str(path))
    anchor = path.parent / "source.pth"
    if (pool.get("source_checkpoint") != str(anchor.relative_to(root))
            or sha256_file(anchor) != pool["source_checkpoint_sha256"]):
        raise ValueError("round pool source checkpoint hash mismatch")
    scores = _score_selection(root, pool)
    ids = [entry["episode_id"] for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate episode in round pool")
    for entry in entries:
        episode = _episode_path(root, round_index, entry)
        if episode.name != entry["episode_id"]:
            raise ValueError("pool episode identity mismatch")
        if entry["selected_sample_count"] <= 0:
            raise ValueError("pool episode has no training samples")
        if entry["source_checkpoint_sha256"] != pool["source_checkpoint_sha256"]:
            raise ValueError("round pool mixes source models")
        metadata = load_json(episode / "episode.json")
        scenario_profile = metadata.get("runtime", {}).get(
            "scenario_control_profile", "official_unmodified")
        if scenario_profile not in _POOL_SCENARIO_CONTROL_PROFILES:
            raise ValueError("pool episode uses an unsupported scenario control profile")
        if entry.get("scenario_control_profile", scenario_profile) != scenario_profile:
            raise ValueError("pool scenario control provenance differs from its raw episode")
        role = entry.get("sample_role", "teacher_takeover")
        route_id = str(entry["route_id"])
        if str(metadata.get("identity", {}).get("route_id")) != route_id:
            raise ValueError("pool route identity differs from its raw episode")
        _require_score_selected(scores, route_id, role)
        if role not in _ROLES:
            raise ValueError("pool episode has unknown sample role: " + str(role))
        if role == "m0_anchor":
            if (metadata.get("control_authority") != "student"
                    or metadata.get("identity", {}).get("episode_role") != "anchor"
                    or metadata.get("teacher", {}).get("teacher_version") != "not_applicable"
                    or entry.get("source_role") != "student_anchor"):
                raise ValueError("M0 anchor provenance differs from its raw episode")
            if entry.get("teacher_version") != "not_applicable":
                raise ValueError("M0 anchor must not claim a Teacher version")
        else:
            if (entry["teacher_version"] != metadata["teacher"]["teacher_version"]
                    or (metadata.get("control_authority") is not None
                        and metadata.get("control_authority") not in ("teacher_takeover", "teacher"))):
                raise ValueError("pool Teacher provenance differs from its raw episode")
        if entry["collector_git_commit"] != metadata["code"]["collector_git_commit"]:
            raise ValueError("pool collector provenance differs from its raw episode")
    return pool


def round_episodes(root: Path, round_index: int, checkpoint_sha256: str):
    """Return cumulative training episodes and current-round episodes."""
    all_episodes, current, snapshots = [], [], []
    seen = set()
    for index in range(1, round_index + 1):
        path = pool_path(root, index)
        pool = read_pool(root, index)
        if index == round_index and pool["source_checkpoint_sha256"] != checkpoint_sha256:
            raise ValueError("current pool anchor does not match the input checkpoint")
        for entry in pool["episodes"]:
            if entry["episode_id"] in seen:
                raise ValueError("episode appears in multiple training rounds: " + entry["episode_id"])
            seen.add(entry["episode_id"])
            episode = _episode_path(root, index, entry)
            require_episode_official_map(episode, project_root=root)
            all_episodes.append(episode)
            if index == round_index:
                current.append(episode)
        snapshots.append({"path": str(path.relative_to(root)), "sha256": sha256_file(path)})
    return all_episodes, current, snapshots


def load_episode_selection(root: Path, round_index: int, checkpoint_sha256: str,
                           selection_path: Path):
    """Load a frozen explicit episode subset for one reproducible dataset.

    A new preparation may select only current active pool members. Retired
    immutable copies remain available to previously frozen datasets, whose
    loader validates their own snapshots without reading the active pool.
    """
    root = root.resolve(strict=True)
    selection_path = selection_path.resolve(strict=True)
    selection_dir = (pool_dir(root, round_index) / "selections").resolve(strict=True)
    selection_path.relative_to(selection_dir)
    payload = load_json(selection_path)
    if payload.get("schema_version") != "posttraining_episode_selection_v1":
        raise ValueError("unsupported episode selection schema")
    if payload.get("round_index") != round_index:
        raise ValueError("episode selection round mismatch")
    if payload.get("source_checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("episode selection source checkpoint mismatch")
    entries = payload.get("episodes")
    if not isinstance(entries, list) or not entries:
        raise ValueError("episode selection must contain episodes")
    pool = read_pool(root, round_index)
    if pool["source_checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError("episode selection does not match the active pool anchor")
    active = {entry["episode_id"]: entry for entry in pool["episodes"]}
    selected_ids = []
    episodes = []
    expected_roles = {}
    episode_root = (pool_dir(root, round_index) / "episodes").resolve(strict=True)
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("episode selection entry must be an object")
        episode_id = entry.get("episode_id")
        relative = Path(entry.get("raw_episode", ""))
        role = entry.get("sample_role", "teacher_takeover")
        if (not isinstance(episode_id, str) or not episode_id
                or relative.is_absolute() or ".." in relative.parts
                or role not in _ROLES):
            raise ValueError("invalid episode selection entry")
        episode = (root / relative).resolve(strict=True)
        episode.relative_to(episode_root)
        if episode.name != episode_id:
            raise ValueError("episode selection identity mismatch")
        manifest = episode / "manifest.json"
        if sha256_file(manifest) != entry.get("raw_manifest_sha256"):
            raise ValueError("episode selection raw manifest hash mismatch: " + episode_id)
        if episode_id in selected_ids:
            raise ValueError("duplicate episode in selection: " + episode_id)
        admitted = active.get(episode_id)
        if admitted is None:
            raise ValueError("episode selection references a retired or inactive pool member: " + episode_id)
        if (admitted["raw_episode"] != str(relative)
                or admitted["raw_manifest_sha256"] != entry["raw_manifest_sha256"]
                or admitted.get("sample_role", "teacher_takeover") != role):
            raise ValueError("episode selection differs from its active pool member: " + episode_id)
        require_episode_official_map(episode, project_root=root)
        selected_ids.append(episode_id)
        episodes.append(episode)
        expected_roles[episode_id] = role
    current_ids = payload.get("current_episode_ids")
    if (not isinstance(current_ids, list) or not current_ids
            or len(current_ids) != len(set(current_ids))
            or not set(current_ids).issubset(selected_ids)):
        raise ValueError("episode selection current set is invalid")
    if payload.get("selected_episode_ids") not in (None, selected_ids):
        raise ValueError("episode selection order does not match selected_episode_ids")
    current_set = set(current_ids)
    return episodes, [episode for episode in episodes if episode.name in current_set], {
        "schema_version": payload["schema_version"],
        "source_path": str(selection_path.relative_to(root)),
        "source_sha256": sha256_file(selection_path),
        "selected_episode_ids": selected_ids,
        "current_episode_ids": list(current_ids),
        "expected_roles": expected_roles,
    }


def append_episode(root: Path, adapter, config, round_index: int, episode: Path,
                   video_renderer: Callable[[Path, Path, Path], Mapping[str, Any]],
                   *, dry_run: bool = False):
    """Validate and hardlink all immutable raw files into one round directory."""
    root = root.resolve(strict=True)
    episode = episode.resolve(strict=True)
    episode.relative_to(root / "data/raw/posttraining_v1")
    require_episode_official_map(episode, project_root=root)
    sample = adapter.read_episode(episode, config.data)
    selected = _selection_indices(sample)
    if not len(selected):
        raise ValueError("episode has no usable Teacher command targets")
    identity = sample.provenance["run_identity"]
    if identity["source"] != "b" or identity["stage"] != "stage1":
        raise ValueError("round pool requires a Stage-1 B-route episode")
    source_sha = sample.provenance["feature_checkpoint"]["checkpoint_sha256"]
    if source_sha != adapter.checkpoint_sha256:
        raise ValueError("episode was not collected by this round's source model")
    experiment = (root / "experiments" / identity["stage"] / identity["source"]
                  / identity["batch_id"] / identity["scene"] / identity["experiment_id"])
    result_path = experiment / "results/result.json"
    result = load_json(result_path)
    records = result.get("_checkpoint", {}).get("records", [])
    if (result.get("entry_status") != "Finished" or result.get("eligible") is not True
            or len(records) != 1 or records[0].get("status") != "Completed"):
        raise ValueError("pool admission requires one completed eligible route")
    score_path = experiment / "report/closed_loop_scores/competition_v1.json"
    score = load_json(score_path)
    if (score.get("evaluator_namespace") != "competition_v1"
            or score.get("route_outcome") != "Completed"
            or score.get("score_status") != "evaluated"):
        raise ValueError("pool admission requires completed OnSite score evidence")
    metadata = json.loads((episode / "episode.json").read_text())
    scenario_profile = metadata.get("runtime", {}).get(
        "scenario_control_profile", "official_unmodified")
    if scenario_profile not in _POOL_SCENARIO_CONTROL_PROFILES:
        raise ValueError("unsupported scenario control profile for active pool")
    sample_role = sample.provenance.get("sample_role", "teacher_takeover")
    if sample_role not in _ROLES:
        raise ValueError("unsupported post-training sample role: " + str(sample_role))
    if sample_role == "m0_anchor":
        if (metadata.get("control_authority") != "student"
                or metadata.get("identity", {}).get("episode_role") != "anchor"
                or metadata.get("teacher", {}).get("teacher_version") != "not_applicable"):
            raise ValueError("M0 anchor metadata is not an explicit student anchor")
    elif sample.provenance["teacher_version"] != metadata["teacher"]["teacher_version"]:
        raise ValueError("episode Teacher identity differs from raw metadata")
    path = pool_path(root, round_index)
    if path.exists():
        pool = read_pool(root, round_index)
        pool["schema_version"] = _SCHEMA
        if pool["source_checkpoint_sha256"] != source_sha:
            raise ValueError("round pool mixes source models")
        if any(e["episode_id"] == episode.name for e in pool["episodes"]):
            raise ValueError("episode is already in the round pool")
    else:
        pool = {"schema_version": _SCHEMA, "round_index": round_index,
                "source_checkpoint_sha256": source_sha,
                "source_checkpoint": str((path.parent / "source.pth").relative_to(root)),
                "episodes": []}
    _require_score_selected(_score_selection(root, pool), str(sample.provenance["route_id"]), sample_role)
    for earlier in range(1, round_index):
        if any(e["episode_id"] == episode.name for e in read_pool(root, earlier)["episodes"]):
            raise ValueError("episode was accepted in an earlier round")
    for item in episode.rglob("*"):
        if item.is_symlink() or not (item.is_file() or item.is_dir()):
            raise ValueError("raw episode contains an unsafe file: " + str(item))
    if dry_run:
        return {"status": "DRY_RUN", "pool": str(path),
                "episode": str(episode), "sample_role": sample_role,
                "source_role": "student_anchor" if sample_role == "m0_anchor" else "teacher_takeover",
                "source_checkpoint_sha256": source_sha,
                "raw_manifest_sha256": sample.provenance["input_sha256"]["manifest.json"],
                "selected_sample_count": len(selected),
                "episode_count_after_admission": len(pool["episodes"]) + 1}
    destination = pool_dir(root, round_index) / "episodes" / episode.name
    staging = destination.with_name("." + episode.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or staging.exists():
        raise FileExistsError(destination)
    anchor = path.parent / "source.pth"
    created_anchor = False
    try:
        if not anchor.exists():
            os.link(adapter.checkpoint, anchor)
            created_anchor = True
        if sha256_file(anchor) != source_sha:
            raise ValueError("round source checkpoint hash mismatch")
        shutil.copytree(episode, staging, copy_function=os.link)
        if sha256_file(staging / "manifest.json") != sample.provenance["input_sha256"]["manifest.json"]:
            raise ValueError("raw changed during pool admission")
        os.replace(staging, destination)
        entry = {
            "episode_id": episode.name,
            "raw_episode": str(destination.relative_to(root)),
            "collection_raw_episode": str(episode.relative_to(root)),
            "raw_manifest_sha256": sample.provenance["input_sha256"]["manifest.json"],
            "result_path": str(result_path.relative_to(root)),
            "result_sha256": sha256_file(result_path),
            "onsite_score_path": str(score_path.relative_to(root)),
            "onsite_score_sha256": sha256_file(score_path),
            "route_id": sample.provenance["route_id"],
            "collector_git_commit": metadata["code"]["collector_git_commit"],
            "teacher_version": sample.provenance["teacher_version"],
            "sample_role": sample_role,
            "source_role": "student_anchor" if sample_role == "m0_anchor" else "teacher_takeover",
            "control_authority": sample.provenance.get("control_authority"),
            "target_source": sample.provenance.get("target_source"),
            "source_checkpoint_sha256": source_sha,
            "selected_sample_count": len(selected),
        }
        if sample_role == "m0_anchor":
            video = {"status": "not_applicable",
                     "reason": "m0_anchor_has_no_teacher_control_stream"}
        else:
            recovery = metadata.get("runtime", {}).get("planning_cache_recovery", {})
            if (recovery.get("schema_version") == "completed_worker_planning_cache_recovery_v1"
                    and recovery.get("available_for") == "cached_planning_regression_v1"
                    and recovery.get("source_sha256")
                    and recovery.get("unavailable", {}).get("rgb")
                    and metadata.get("capture", {}).get("rgb_available") is False):
                video = {"status": "unavailable",
                         "reason": "verified planning-cache recovery has no restored RGB",
                         "recovery_schema": recovery["schema_version"]}
            else:
                video = video_renderer(root, destination, experiment)
        pool["episodes"].append(entry)
        write_json(path, pool, overwrite=True)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        if destination.exists():
            shutil.rmtree(destination)
        if created_anchor:
            anchor.unlink()
        raise
    return {"pool": str(path), "pool_sha256": sha256_file(path), "entry": entry,
            "episode_count": len(pool["episodes"]), "video": video}
