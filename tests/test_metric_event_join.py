import json

import pytest

from src.onsite_uniad.collection.metric_adapter import (
    _join_events, _failure_evidence_source,
)


def _metrics():
    return [
        {"agent_step": 0, "carla_world_frame": 20, "carla_elapsed_seconds": 1.0},
        {"agent_step": 1, "carla_world_frame": 21, "carla_elapsed_seconds": 1.05},
    ]


def test_event_timeline_joins_by_world_frame_and_elapsed_time(tmp_path):
    path = tmp_path / "event_timeline_v1.jsonl"
    path.write_text(json.dumps({
        "frame": 21, "carla_elapsed_seconds": 1.05,
        "event_type": "TrafficEventType.MIN_SPEED_INFRACTION",
        "severity": 1.0,
    }) + "\n", encoding="utf-8")
    rows = _join_events(path, _metrics())
    assert set(rows) == {21}
    assert rows[21][0]["carla_world_frame"] == 21
    assert "frame" not in rows[21][0]


def test_event_timeline_rejects_unmatched_time(tmp_path):
    path = tmp_path / "event_timeline_v1.jsonl"
    path.write_text(json.dumps({
        "frame": 21, "carla_elapsed_seconds": 2.0, "event_type": "bad",
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="elapsed time differ"):
        _join_events(path, _metrics())


def test_failure_role_requires_event_or_verified_terminal():
    with pytest.raises(ValueError, match="joined runtime event or verified execution terminal"):
        _failure_evidence_source("failure", {}, None)
    assert _failure_evidence_source("failure", {21: [{"event_type": "collision"}]}, None) == "evaluator_event"
    assert _failure_evidence_source("failure", {}, {"status": "EARLY_STOP_BLOCKED"}) == "verified_blocked_stop"
    assert _failure_evidence_source("evaluation", {}, None) is None
    with pytest.raises(ValueError):
        _failure_evidence_source("failure", {}, {"status": "Agent crashed"})
