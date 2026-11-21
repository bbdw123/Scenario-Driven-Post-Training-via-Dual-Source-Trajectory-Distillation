"""Hierarchical experiment identity and immutable catalog."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.onsite_common.experiments.identity import RunCatalog, RunIdentity, RunPaths

SHA = "a" * 64


def _identity(**changes: object) -> RunIdentity:
    data = dict(stage="stage1", source="b2d", scene="RouteScenario_6502",
                timestamp="20260914T120000Z", model="uniad",
                purpose="shadow_collection", repeat=0, experiment_id="exp_6502_r0")
    data.update(changes)
    return RunIdentity(**data)


def test_new_run_hierarchy(tmp_path: Path) -> None:
    identity = _identity()
    paths = RunPaths.for_identity(tmp_path, identity)
    leaf = "20260914T120000Z__exp_6502_r0"
    experiment = tmp_path / "experiments/stage1/b2d/RouteScenario_6502" / leaf
    assert paths.experiment_dir == experiment
    assert paths.active_dir == experiment / "runtime"
    assert paths.results_dir == experiment / "results"
    assert paths.report_dir == experiment / "report"
    assert paths.logs_dir == experiment / "logs"
    assert paths.record_dir == experiment
    assert paths.checkpoint_dir == tmp_path / "weights/checkpoints/uniad/stage1/exp_6502_r0"


@pytest.mark.parametrize("change", [
    {"source": "A"}, {"source": "unknown"}, {"stage": "stage0"},
    {"scene": "../6502"}, {"model": "unknown"}, {"purpose": "collect/x"},
    {"repeat": -1}, {"repeat": True}, {"timestamp": "20261314T120000Z"},
    {"experiment_id": "../unsafe"},
])
def test_identity_rejects_invalid_fields(change: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        _identity(**change)


def test_deterministic_id_and_dry_run_are_pure(tmp_path: Path) -> None:
    identity = RunIdentity.create("stage1", "b2d", "6502",
                                  "20260914T120000Z", "uniad", "collect", 1)
    assert identity.experiment_id.endswith("__collect__r1")
    paths = RunPaths.for_identity(tmp_path, identity)
    claim = paths.reserve(SHA, "competition_v1", dry_run=True)
    assert claim["identity"]["repeat"] == 1
    assert claim["paths"]["results_dir"].startswith("experiments/stage1/b2d/20260914T120000Z/6502/")
    assert list(tmp_path.iterdir()) == []


def test_reserve_recreates_ignored_experiment_parent_from_empty_checkout(tmp_path: Path) -> None:
    identity = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                                  "20260915T160000Z", "uniad", "collect", 0,
                                  batch_id="fresh_stage1")
    paths = RunPaths.for_identity(tmp_path, identity)
    assert not (tmp_path / "experiments").exists()
    assert not (tmp_path / "data").exists()
    paths.reserve(SHA, "b2d_proxy")
    assert paths.claim_file.is_file()
    assert paths.active_dir.is_dir()
    assert paths.experiment_dir.parent.is_dir()
    # raw is created by the collector only when actual capture begins.
    assert not (tmp_path / "data").exists()


def test_reserve_is_atomic_and_rejects_duplicate_or_orphaned_output(tmp_path: Path) -> None:
    paths = RunPaths.for_identity(tmp_path, _identity())
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: _attempt(paths), range(2)))
    assert sorted(results) == ["claimed", "duplicate"]
    assert paths.claim_file.is_file()
    assert paths.active_dir.is_dir()
    with pytest.raises(FileExistsError):
        paths.reserve(SHA, "competition_v1")
    another = RunPaths.for_identity(tmp_path, _identity(experiment_id="exp_6502_r1"))
    another.results_dir.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        another.reserve(SHA, "competition_v1")
    assert not another.claim_file.exists()


def _attempt(paths: RunPaths) -> str:
    try:
        paths.reserve(SHA, "competition_v1")
        return "claimed"
    except FileExistsError:
        return "duplicate"


def test_finalize_and_catalog_preserve_provenance(tmp_path: Path) -> None:
    paths = RunPaths.for_identity(tmp_path, _identity())
    paths.reserve(SHA, "competition_v1")
    result = paths.results_dir / "score.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"score": 10}), encoding="utf-8")
    record_path = paths.finalize(
        code_commit="b" * 40, seed_manifest_sha256="c" * 64,
        source_checkpoint_sha256="d" * 64,
        output_checkpoint_sha256="e" * 64,
        raw_episode_ids=("episode_6502",),
        dataset_manifest_sha256="f" * 64,
        result_paths=(result,), status="pass")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["raw_episode_ids"] == ["episode_6502"]
    assert record["result_paths"] == ["score.json"]
    assert RunCatalog(tmp_path).list_records(stage="stage1", source="b2d",
                                                 scene="RouteScenario_6502") == [record]
    assert RunCatalog(tmp_path).list_records(source="a") == []
    with pytest.raises(FileExistsError):
        paths.finalize(code_commit="b" * 40, seed_manifest_sha256="c" * 64,
                       source_checkpoint_sha256="d" * 64,
                       output_checkpoint_sha256=None, raw_episode_ids=(),
                       dataset_manifest_sha256=None, result_paths=(result,),
                       status="fail")


def test_finalize_rejects_foreign_result(tmp_path: Path) -> None:
    paths = RunPaths.for_identity(tmp_path, _identity())
    paths.reserve(SHA, "competition_v1")
    foreign = tmp_path / "results/other.json"
    foreign.parent.mkdir()
    foreign.write_text("{}")
    with pytest.raises(ValueError, match="outside this run"):
        paths.finalize(code_commit="b" * 40, seed_manifest_sha256="c" * 64,
                       source_checkpoint_sha256="d" * 64,
                       output_checkpoint_sha256=None, raw_episode_ids=(),
                       dataset_manifest_sha256=None, result_paths=(foreign,),
                       status="fail")


def test_one_batch_id_locates_experiment_raw_and_derived_without_cross_batch_collision(tmp_path: Path):
    one = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                             "20260914T120000Z", "uniad", "collect", 0,
                             batch_id="pilot_a")
    two = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                             "20260914T120000Z", "uniad", "collect", 0,
                             batch_id="pilot_b")
    a, b = RunPaths.for_identity(tmp_path, one), RunPaths.for_identity(tmp_path, two)
    assert a.experiment_dir != b.experiment_dir
    assert a.raw_episode_dir != b.raw_episode_dir
    assert a.raw_episode_dir.relative_to(tmp_path).parts[:6] == (
        "data", "raw", "posttraining_v1", "batches", "stage1", "b2d")
    assert "pilot_a" in str(a.derived_dir)
    assert a.reserve(SHA, "b2d_proxy", dry_run=True)["identity"]["batch_id"] == "pilot_a"
    assert not (tmp_path / "experiments").exists()


def test_same_experiment_id_cannot_be_reused_across_physical_batches(tmp_path: Path):
    first = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                               "20260915T134000Z", "uniad", "collect", 0,
                               batch_id="batch_a")
    second = RunIdentity.create("stage1", "b2d", "RouteScenario_6502",
                                "20260915T134000Z", "uniad", "collect", 0,
                                batch_id="batch_b")
    assert first.experiment_id == second.experiment_id
    RunPaths.for_identity(tmp_path, first).reserve(SHA, "b2d_proxy")
    with pytest.raises(FileExistsError, match="another batch"):
        RunPaths.for_identity(tmp_path, second).reserve(SHA, "b2d_proxy", dry_run=True)


def test_new_raw_path_has_batch_and_scene_and_old_claim_stays_readable(tmp_path: Path):
    new = RunIdentity.create("stage1", "b2d", "b2d_uniad_6502_Junction",
                             "20260916T090000Z", "uniad", "collect", 0)
    paths = RunPaths.for_identity(tmp_path, new)
    assert new.batch_id == "20260916T090000Z"
    assert paths.raw_episode_dir == (
        tmp_path / "data/raw/posttraining_v1/batches/stage1/b2d/"
        "20260916T090000Z/b2d_uniad_6502_Junction/episodes" / new.experiment_id)
    paths.reserve(SHA, "b2d_proxy")
    assert RunPaths.from_active_dir(tmp_path, paths.active_dir).raw_episode_dir == paths.raw_episode_dir
    claim = json.loads(paths.claim_file.read_text())
    claim["paths"]["raw_episode_dir"] = str(
        paths.raw_root.relative_to(tmp_path) / "episodes" / new.experiment_id)
    paths.claim_file.write_text(json.dumps(claim))
    with pytest.raises(ValueError, match="claim disagree"):
        RunPaths.from_active_dir(tmp_path, paths.active_dir)

    old = _identity(batch_id="historical_batch")
    old_paths = RunPaths(tmp_path, old, "legacy_batch_v1")
    old_paths.reserve(SHA, "b2d_proxy")
    recovered = RunPaths.from_active_dir(tmp_path, old_paths.active_dir)
    assert recovered.raw_layout == "legacy_batch_v1"
    assert recovered.raw_episode_dir == (
        tmp_path / "data/raw/posttraining_v1/batches/stage1/b2d/"
        "historical_batch/episodes" / old.experiment_id)
    claim = json.loads(old_paths.claim_file.read_text())
    claim["paths"]["raw_episode_dir"] = "data/raw/posttraining_v1/episodes/forged"
    old_paths.claim_file.write_text(json.dumps(claim))
    with pytest.raises(ValueError, match="claim disagree"):
        RunPaths.from_active_dir(tmp_path, old_paths.active_dir)


def test_new_claim_rejects_reuse_of_old_batch_raw_id(tmp_path: Path):
    identity = _identity(batch_id="pilot_old")
    old_raw = tmp_path / "data/raw/posttraining_v1/batches/stage1/b2d/pilot_old/episodes" / identity.experiment_id
    old_raw.mkdir(parents=True)
    paths = RunPaths.for_identity(tmp_path, identity)
    with pytest.raises(FileExistsError, match="already has raw episode"):
        paths.reserve(SHA, "b2d_proxy", dry_run=True)
    assert not paths.claim_file.exists()
