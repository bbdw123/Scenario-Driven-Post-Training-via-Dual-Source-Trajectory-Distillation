from pathlib import Path

from src.onsite_common.runtime.training_dashboard import _progress_path, _trace_count


def test_training_dashboard_reads_isolated_run_directory(tmp_path: Path):
    run = tmp_path / "experiments" / "run_one" / "results"
    run.mkdir(parents=True)
    progress = run / "training_progress_v1.json"
    progress.write_text("{}\n", encoding="utf-8")
    (run / "replay_trace_v1.jsonl").write_text("{}\n{}\n", encoding="utf-8")

    assert _progress_path(run) == progress
    assert _trace_count(run) == 2
    assert _progress_path(tmp_path / "experiments" / "other" / "results") is None


def test_dashboard_detects_interrupted_run_without_showing_success(tmp_path, monkeypatch):
    import json
    from src.onsite_common.runtime import training_dashboard as dashboard
    (tmp_path / "training_progress_v1.json").write_text(json.dumps({
        "status": "RUNNING", "pid": 123, "completed_steps": 1, "total_steps": 20}))
    def dead(*args):
        raise ProcessLookupError()
    monkeypatch.setattr(dashboard.os, "kill", dead)
    monkeypatch.setattr(dashboard, "_gpu_rows", lambda: [])
    assert dashboard.snapshot(tmp_path, None)["status"] == "INTERRUPTED"
