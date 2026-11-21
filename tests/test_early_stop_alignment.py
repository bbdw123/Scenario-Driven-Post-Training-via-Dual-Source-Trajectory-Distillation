"""Blocked-stop recovery may discard only an audited writer tail."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.onsite_common.collection.early_stop_alignment import align_blocked_stop


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join((json.dumps(row, sort_keys=True) + "\n").encode()
                              for row in rows))


def _fixture(root: Path) -> tuple[Path, Path]:
    run, results = root / "runtime", root / "results"
    (root / "logs").mkdir(parents=True)
    (root / "logs/carla_stop.log").write_text("HEADLESS_CARLA_STOP=PASS port=3719\n")
    (results / "early_stop_reason.json").parent.mkdir(parents=True)
    (results / "early_stop_reason.json").write_text(json.dumps({
        "status": "EARLY_STOP_BLOCKED", "reason": "low_speed_and_no_displacement",
        "carla_elapsed_seconds": 1.25,
    }))
    metric = [{"agent_step": i, "carla_world_frame": 100 + i,
               "carla_elapsed_seconds": i * 0.05} for i in range(26)]
    shadow = [{"agent_step": i, "world_frame": 100 + i} for i in range(24)]
    world = [{"agent_step": i, "world_frame": 100 + i} for i in range(25)]
    sensor = [{"agent_step": i} for i in range(24)]
    v4 = [{"agent_step": i, "world_frame": 100 + i} for i in range(0, 26, 2)]
    _jsonl(results / "metric_info_v1.jsonl", metric)
    _jsonl(run / "teacher_v4_multimodal_shadow_v1.jsonl", shadow)
    _jsonl(run / "carla_world_observer_v1.jsonl", world)
    _jsonl(results / "sensor_stream_v1/frames_v1.jsonl", sensor)
    _jsonl(run / "teacher_v4_live_scores_v1.jsonl", v4)
    (results / "event_timeline_v1.jsonl").write_text("")
    return run, results


def test_verified_stop_preserves_exact_prefix_and_records_every_dropped_tail(tmp_path: Path):
    run, results = _fixture(tmp_path)
    original = (results / "metric_info_v1.jsonl").read_bytes()
    aligned = align_blocked_stop(run, results)
    ledger = json.loads(aligned.manifest.read_text())
    assert aligned.metric.read_bytes() == b"".join(original.splitlines(keepends=True)[:24])
    assert ledger["streams"]["metric"]["dropped_tail_rows"] == 2
    assert ledger["streams"]["world"]["dropped_tail_rows"] == 1
    assert ledger["streams"]["v4"]["dropped_tail_rows"] == 1
    assert ledger["formal_score_available"] is False
    assert (results / "metric_info_v1.jsonl").read_bytes() == original
    assert align_blocked_stop(run, results).manifest == aligned.manifest


def test_interior_missing_teacher_frame_is_not_truncated_into_success(tmp_path: Path):
    run, results = _fixture(tmp_path)
    path = run / "teacher_v4_multimodal_shadow_v1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[8]["world_frame"] = 999
    _jsonl(path, rows)
    with pytest.raises(ValueError, match="interior shadow world-frame mismatch"):
        align_blocked_stop(run, results)
    assert not (tmp_path / "recovery/alignment_manifest_v1.json").exists()
