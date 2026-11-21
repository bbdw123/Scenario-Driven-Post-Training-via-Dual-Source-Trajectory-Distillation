"""Stage-1 quality gates reject mismatched descriptors and sensor evidence."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from src.onsite_uniad.native.loader_parity import PARITY_FIELDS, compare
from src.onsite_common.collection.sensor_audit import CAMERAS, audit_episode


def test_loader_parity_rejects_missing_and_mismatched_fields() -> None:
    native = {name: name for name in PARITY_FIELDS}
    assert compare(native, dict(native))["status"] == "PASS"
    mismatched = dict(native, trajectory="wrong")
    mismatched.pop("command")
    result = compare(native, mismatched)
    assert result == {"status": "FAIL", "missing": ["command"],
                      "mismatches": ["trajectory"]}


def _sensor_fixture(tmp_path: Path) -> tuple[Path, Path]:
    episode = tmp_path / "episode"
    sensor_stream = tmp_path / "sensor_stream"
    raw_rgb = episode / "rgb" / "00000001"
    raw_rgb.mkdir(parents=True)
    sensor_stream.mkdir()
    (sensor_stream / "calibration_v1.json").write_text("{}")
    (episode / "manifest.json").write_text("{}")
    (episode / "episode.json").write_text(json.dumps({
        "runtime": {}}))
    cameras = {}
    for camera in CAMERAS:
        filename = camera + ".jpg"
        Image.new("RGB", (64, 64)).save(raw_rgb / filename)
        Image.new("RGB", (64, 64)).save(sensor_stream / filename)
        cameras[camera] = {"path": filename, "frame_id": 42}
    frame = {"carla_frame_id": 42, "carla_elapsed_seconds": 1.0,
             "cameras": cameras}
    (sensor_stream / "frames_v1.jsonl").write_text(json.dumps(frame) + "\n")
    return episode, sensor_stream


def test_sensor_audit_requires_real_synchronized_images(tmp_path: Path) -> None:
    episode, sensor_stream = _sensor_fixture(tmp_path)
    good = audit_episode(episode, sensor_stream)
    assert good["status"] == "PASS"
    assert good["image_count"] == 6
    (sensor_stream / "CAM_FRONT.jpg").unlink()
    missing = audit_episode(episode, sensor_stream)
    assert missing["status"] == "FAIL"
    assert missing["checks"]["required_payload_files_present"] is False
    assert any(reason.startswith("missing:") for reason in missing["reasons"])


def test_sensor_audit_rejects_nonnumeric_elapsed_time(tmp_path: Path) -> None:
    episode, sensor_stream = _sensor_fixture(tmp_path)
    path = sensor_stream / "frames_v1.jsonl"
    row = json.loads(path.read_text())
    row["carla_elapsed_seconds"] = "nan"
    path.write_text(json.dumps(row) + "\n")
    result = audit_episode(episode, sensor_stream)
    assert result["status"] == "FAIL"
    assert result["checks"]["elapsed_time_monotonic"] is False


def test_sensor_integrity_does_not_require_teacher_promotion(tmp_path: Path) -> None:
    episode, sensor_stream = _sensor_fixture(tmp_path)
    result = audit_episode(episode, sensor_stream)
    assert result["status"] == "PASS"
    assert result["sensor_integrity_status"] == "PASS"
    assert "stage1_readiness_status" not in result
    assert result["reasons"] == []
