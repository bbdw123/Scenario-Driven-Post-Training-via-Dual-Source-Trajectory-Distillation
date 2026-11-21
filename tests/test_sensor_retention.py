"""Sensor retirement preserves raw and respects its RGB/depth selection."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from src.onsite_common.collection.base import CollectionRequest
from src.onsite_common.collection.closed_loop import ClosedLoopCollector, WorkerInvocation
from src.onsite_common.collection.observations.model_inputs import CAMERAS, capture_model_inputs
from src.onsite_common.collection.sensor_audit import audit_episode, main as audit_main
from src.onsite_common.collection.sensor_retention import (
    MARKER_NAME, retire_sensor_payloads,
)
from src.onsite_common.data_contract.raw.episode import (
    finalize_episode, sha256_file, validate_episode_manifest,
)
from src.onsite_common.configuration.profiles import get_stage_profile


def _metadata(episode_id: str, *, legacy: bool = False) -> dict:
    readiness = ({"forward_sensor_mapping_complete": True} if legacy else
                 {"observation_replay_inputs_complete": True})
    return {
        "identity": {"episode_id": episode_id, "route_id": "6504",
                     "scenario_family": "fixture", "town": "Town05", "map": "Town05", "seed": 7},
        "runtime": {"carla_version": "0.9.15", "map_version": "fixture",
                    "runtime_frequency": 20, "capture_frequency": 10,
                    "start_time": "start", "end_time": "end",
                    },
        "student": {"model_name": "uniad", "checkpoint_logical_name": "fixture",
                    "checkpoint_sha256": "a" * 64, "runner_variant": "optimized_tf32",
                    "runner_manifest_sha256": "b" * 64},
        "teacher": {"teacher_name": "fixture", "teacher_version": "v4",
                    "teacher_commit": "fixture", "proposal_generator_version": "fixture",
                    "scorer_namespace": "teacher_proxy", "scorer_version": "v4",
                    "selector_version": "fixture"},
        "evaluator": {"namespace": "b2d_proxy", "version": "fixture"},
        "code": {"root_git_commit": "fixture", "competition_commit": "fixture",
                 "bench2drive_commit": "fixture", "bench2drivezoo_commit": "fixture"},
        "schema": {"posttraining_schema": "posttraining_v1"},
        "readiness": readiness,
    }


def _fixture(tmp_path: Path, *, legacy: bool = False, refs: bool = True,
             depth: bool = False, takeover: bool = False):
    experiment = tmp_path / "experiment"
    sensor = experiment / "results" / "sensor_stream_v1"
    sensor.mkdir(parents=True)
    (sensor / "calibration_v1.json").write_text("{}\n", encoding="utf-8")
    records = []
    for frame_id in (100, 101, 102):
        cameras = {}
        for camera in CAMERAS:
            relative = "rgb/{}/{:08d}.jpg".format(camera, frame_id)
            path = sensor / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (frame_id % 255, 10, 20)).save(path, "JPEG")
            cameras[camera] = {"frame_id": frame_id, "path": relative}
        records.append({"agent_step": frame_id - 100, "carla_frame_id": frame_id,
                        "carla_elapsed_seconds": frame_id / 20.0, "cameras": cameras})
    (sensor / "frames_v1.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    raw_root = tmp_path / "raw"
    stage = raw_root / "collecting" / "fixture"
    stage.mkdir(parents=True)
    metrics = [{"agent_step": i, "student_prediction_source_step": i,
                "model_forward": True, "carla_world_frame": 200 + i,
                "carla_elapsed_seconds": 10.0 + i * 0.05,
                "sensor_frame_ids": {camera: 100 + i for camera in CAMERAS}}
               for i in range(2)]
    if refs:
        capture_model_inputs(stage, metrics, records, sensor, require_complete=True)
    heavy = stage / "rgb" / "00000000"
    heavy.mkdir(parents=True)
    for camera in CAMERAS:
        shutil.copyfile(sensor / records[0]["cameras"][camera]["path"],
                        heavy / (camera + ".jpg"))
    if depth:
        depth_rows = []
        for frame_id in (100, 101, 102):
            paths = {}
            for camera in CAMERAS:
                relative = "depth_sensor_frames/{}/{:08d}.png".format(camera, frame_id)
                source = sensor / "supervision_v1" / relative
                source.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64), (frame_id, 1, 2)).save(source, "PNG")
                paths[camera] = relative
                if frame_id < 102:
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
            depth_rows.append({"frame_id": frame_id, "depth_paths": paths})
        (sensor / "supervision_v1/frames.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in depth_rows))
    metadata = _metadata("retention_fixture", legacy=legacy)
    if takeover:
        metadata["control_authority"] = "teacher_takeover"
        metadata["runtime"]["sensor_stream"] = str(sensor.resolve())
    (stage / "episode.json").write_text(
        json.dumps(metadata) + "\n", encoding="utf-8")
    episode = finalize_episode(stage, raw_root)
    return episode, sensor, experiment


def test_retirement_prunes_only_exact_forward_jpegs_and_audit_reads_raw(tmp_path: Path):
    episode, sensor, _ = _fixture(tmp_path)
    raw_manifest_sha = sha256_file(episode / "manifest.json")
    report = retire_sensor_payloads(episode, sensor)
    assert report["status"] == "PASS"
    assert report["retired_now"] == 12
    assert report["retained_source_payload_count"] == 6
    assert len(list(sensor.rglob("*.jpg"))) == 6
    assert (sensor / "frames_v1.jsonl").is_file()
    assert (sensor / "calibration_v1.json").is_file()
    marker = json.loads((sensor / MARKER_NAME).read_text())
    assert marker["retired_payload_count"] == 12
    assert marker["integrity_basis"] == "finalized_raw_rgb_depth_selection"
    assert sha256_file(episode / "manifest.json") == raw_manifest_sha
    validate_episode_manifest(episode)
    audit = audit_episode(episode, sensor)
    assert audit["status"] == "PASS"
    assert audit["image_count"] == 18
    assert audit["retired_source_jpeg_count"] == 12
    assert retire_sensor_payloads(episode, sensor)["retired_now"] == 0


def test_interrupted_unlink_can_resume_only_after_marker_revalidation(tmp_path: Path):
    episode, sensor, _ = _fixture(tmp_path)
    retire_sensor_payloads(episode, sensor)
    source = sensor / "rgb/CAM_FRONT/00000100.jpg"
    shutil.copyfile(episode / "rgb_sensor_frames/CAM_FRONT/00000100.jpg", source)
    assert retire_sensor_payloads(episode, sensor)["retired_now"] == 1
    assert not source.exists()
    marker_path = sensor / MARKER_NAME
    marker = json.loads(marker_path.read_text())
    marker["entries"][0]["sha256"] = "0" * 64
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    failed = audit_episode(episode, sensor)
    assert failed["status"] == "FAIL"
    assert failed["checks"]["retirement_marker_valid"] is False
    assert failed["image_count"] == 0
    with pytest.raises(ValueError, match="marker does not match"):
        retire_sensor_payloads(episode, sensor)


def test_source_or_raw_tamper_never_deletes_jpegs(tmp_path: Path):
    episode, sensor, _ = _fixture(tmp_path)
    Image.new("RGB", (64, 64), (200, 0, 0)).save(
        sensor / "rgb/CAM_FRONT/00000100.jpg", "JPEG")
    with pytest.raises(ValueError, match="byte-identical"):
        retire_sensor_payloads(episode, sensor)
    assert not (sensor / MARKER_NAME).exists()
    assert len(list(sensor.rglob("*.jpg"))) == 18
    episode2, sensor2, _ = _fixture(tmp_path / "other")
    (episode2 / "rgb_sensor_frames/CAM_FRONT/00000100.jpg").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="manifest size/hash mismatch"):
        retire_sensor_payloads(episode2, sensor2)
    assert not (sensor2 / MARKER_NAME).exists()
    assert len(list(sensor2.rglob("*.jpg"))) == 18


def test_old_raw_without_forward_refs_cannot_be_retired(tmp_path: Path):
    episode, sensor, _ = _fixture(tmp_path, legacy=True, refs=False)
    with pytest.raises(ValueError, match="lacks exact model forward references"):
        retire_sensor_payloads(episode, sensor)
    assert not (sensor / MARKER_NAME).exists()
    assert len(list(sensor.rglob("*.jpg"))) == 18


def test_legacy_rich_raw_with_exact_forward_refs_is_explicitly_bound(tmp_path: Path):
    episode, sensor, _ = _fixture(tmp_path, legacy=True)
    report = retire_sensor_payloads(episode, sensor)
    assert report["status"] == "PASS"
    marker = json.loads((sensor / MARKER_NAME).read_text())
    assert marker["integrity_basis"] == "finalized_raw_rgb_depth_selection"


def test_pruning_failure_is_recoverable_without_falsifying_scientific_pass(
        tmp_path: Path, monkeypatch):
    episode, _, experiment = _fixture(tmp_path)
    result_dir = experiment / "results"
    (result_dir / "result.json").write_text(json.dumps({"entry_status": "Finished", "eligible": True, "_checkpoint": {"records": [
        {"status": "Completed", "meta": {"duration_game": 10,
                                          "duration_system": 20}}]}}), encoding="utf-8")
    metric = result_dir / "metric_info_v1.jsonl"
    metric.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr("src.onsite_common.collection.closed_loop.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0))
    monkeypatch.setattr("src.onsite_common.experiments.seeds.verify_process_seed_application",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr("src.onsite_common.collection.sensor_retention.retire_sensor_payloads",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            ValueError("verified storage marker failed")))

    class FixtureCollector(ClosedLoopCollector):
        def worker_invocation(self, request, result_dir):
            return WorkerInvocation(("fixture-worker",), {}, metric)

        def build_episode(self, request, metric, raw_root):
            return episode

    runtime = experiment / "runtime"
    runtime.mkdir()
    request = CollectionRequest(root=tmp_path, output_dir=runtime,
                                results_dir=result_dir, route_id="6504", repeat=0,
                                profile=get_stage_profile("validation"),
                                raw_root=episode.parent.parent, controller="uniad", collect_supervision=True)
    payload = FixtureCollector().collect(request, {})
    assert payload["status"] == "PASS"
    assert payload["sensor_retention"]["status"] == "FAIL"
    assert "verified storage marker failed" in payload["sensor_retention"]["error"]
    assert (runtime / "raw_episode.json").is_file()
    assert (runtime / "sensor_retention.json").is_file()
    assert validate_episode_manifest(episode)["status"] == "complete"


def test_common_collector_automatically_retires_only_same_experiment_jpegs(
        tmp_path: Path, monkeypatch):
    episode, sensor, experiment = _fixture(tmp_path)
    runtime = experiment / "runtime"
    runtime.mkdir()
    result_dir = experiment / "results"
    (result_dir / "result.json").write_text(json.dumps({"entry_status": "Finished", "eligible": True, "_checkpoint": {"records": [
        {"status": "Completed", "meta": {"duration_game": 10, "duration_system": 20}}]}}))
    metric = result_dir / "metric_info_v1.jsonl"
    metric.write_text("{}\n")
    monkeypatch.setattr("src.onsite_common.collection.closed_loop.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0))
    monkeypatch.setattr("src.onsite_common.experiments.seeds.verify_process_seed_application",
                        lambda *args, **kwargs: None)

    class FixtureCollector(ClosedLoopCollector):
        def worker_invocation(self, request, result_dir):
            return WorkerInvocation(("fixture-worker",), {}, metric)
        def build_episode(self, request, metric, raw_root):
            return episode

    request = CollectionRequest(root=tmp_path, output_dir=runtime,
                                results_dir=result_dir, route_id="6504", repeat=0,
                                profile=get_stage_profile("validation"),
                                raw_root=episode.parent.parent, controller="uniad", collect_supervision=True)
    payload = FixtureCollector().collect(request, {})
    assert payload["sensor_retention"]["status"] == "PASS"
    assert payload["sensor_retention"]["retired_now"] == 12
    assert len(list(sensor.rglob("*.jpg"))) == 6
    assert validate_episode_manifest(episode)["status"] == "complete"


def test_common_audit_cli_can_retry_retirement_without_a_special_script(
        tmp_path: Path, monkeypatch, capsys):
    episode, sensor, experiment = _fixture(tmp_path)
    output = experiment / "report" / "retirement.json"
    monkeypatch.setattr("sys.argv", ["audit", "--retire-sensors", "--episode",
                                  str(episode), "--sensor-stream", str(sensor),
                                  "--output", str(output)])
    assert audit_main() == 0
    assert json.loads(output.read_text())["retired_now"] == 12
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
    assert audit_main() == 0
    assert json.loads(output.read_text())["retired_now"] == 0


def test_takeover_retires_depth_and_unselected_rgb_without_changing_raw(tmp_path):
    episode, sensor, _ = _fixture(tmp_path, depth=True, takeover=True)
    before = sha256_file(episode / "manifest.json")
    report = retire_sensor_payloads(episode, sensor)
    assert report["retired_now"] == 36
    assert report["retained_source_payload_count"] == 0
    assert not list(sensor.rglob("*.jpg"))
    assert not list(sensor.rglob("*.png"))
    assert len(list((episode / "depth_sensor_frames").rglob("*.png"))) == 12
    assert sha256_file(episode / "manifest.json") == before
    assert validate_episode_manifest(episode)["status"] == "complete"
    audit = audit_episode(episode, sensor)
    assert audit["status"] == "PASS"
    assert audit["record_count"] == 2
    assert audit["image_count"] == 12
    assert retire_sensor_payloads(episode, sensor)["retired_now"] == 0


def test_full_stream_keeps_unselected_depth_but_retires_exact_copies(tmp_path):
    episode, sensor, _ = _fixture(tmp_path, depth=True)
    report = retire_sensor_payloads(episode, sensor)
    assert report["retired_now"] == 24
    assert report["retained_source_payload_count"] == 12
    assert len(list(sensor.rglob("*.jpg"))) == 6
    assert len(list(sensor.rglob("*.png"))) == 6


def test_changed_selected_depth_prevents_any_retirement(tmp_path):
    episode, sensor, _ = _fixture(tmp_path, depth=True, takeover=True)
    source = sensor / "supervision_v1/depth_sensor_frames/CAM_FRONT/00000100.png"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="byte-identical"):
        retire_sensor_payloads(episode, sensor)
    assert not (sensor / MARKER_NAME).exists()
    assert len(list(sensor.rglob("*.jpg"))) == 18
    assert len(list(sensor.rglob("*.png"))) == 18


def test_takeover_without_raw_depth_cannot_discard_unselected_images(tmp_path):
    episode, sensor, _ = _fixture(tmp_path, takeover=True)
    with pytest.raises(ValueError, match="RGB and depth selection"):
        retire_sensor_payloads(episode, sensor)
    assert len(list(sensor.rglob("*.jpg"))) == 18


def test_payload_symlink_is_never_followed_for_deletion(tmp_path):
    episode, sensor, _ = _fixture(tmp_path, depth=True, takeover=True)
    source = sensor / "supervision_v1/depth_sensor_frames/CAM_FRONT/00000102.png"
    external = tmp_path / "external.png"
    source.replace(external)
    source.symlink_to(external)
    with pytest.raises(ValueError, match="symlinks"):
        retire_sensor_payloads(episode, sensor)
    assert external.exists()
    assert len(list(sensor.rglob("*.jpg"))) == 18


def test_takeover_retirement_rejects_another_experiment_stream(tmp_path):
    episode, sensor, _ = _fixture(tmp_path, depth=True, takeover=True)
    foreign = tmp_path / "foreign_sensor_stream"
    shutil.copytree(sensor, foreign)
    with pytest.raises(ValueError, match="different experiment"):
        retire_sensor_payloads(episode, foreign)
    assert len(list(foreign.rglob("*.jpg"))) == 18


def test_disabled_supervision_skips_sensor_retirement(tmp_path: Path, monkeypatch):
    episode, sensor, experiment = _fixture(tmp_path, takeover=True)
    runtime = experiment / "runtime"
    runtime.mkdir()
    result_dir = experiment / "results"
    (result_dir / "result.json").write_text(json.dumps({"entry_status": "Finished", "eligible": True, "_checkpoint": {"records": [
        {"status": "Completed", "meta": {"duration_game": 10, "duration_system": 20}}]}}))
    metric = result_dir / "metric_info_v1.jsonl"
    metric.write_text("{}\n")
    monkeypatch.setattr("src.onsite_common.collection.closed_loop.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(returncode=0))
    monkeypatch.setattr("src.onsite_common.experiments.seeds.verify_process_seed_application",
                        lambda *args, **kwargs: None)

    class FixtureCollector(ClosedLoopCollector):
        def worker_invocation(self, request, result_dir):
            return WorkerInvocation(("fixture-worker",), {}, metric)
        def build_episode(self, request, metric, raw_root):
            return episode

    request = CollectionRequest(root=tmp_path, output_dir=runtime,
                                results_dir=result_dir, route_id="6504", repeat=0,
                                profile=get_stage_profile("validation"),
                                raw_root=episode.parent.parent, controller="uniad",
                                collect_supervision=False)
    payload = FixtureCollector().collect(request, {})
    assert payload["sensor_retention"]["status"] == "SKIPPED"
    assert "not applicable" in payload["sensor_retention"]["reason"]
    assert len(list(sensor.rglob("*.jpg"))) == 18
    assert not (sensor / MARKER_NAME).exists()
