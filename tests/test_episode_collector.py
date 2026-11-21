from pathlib import Path

import numpy as np
import pytest

from src.onsite_common.collection import EpisodeCollector
from src.onsite_common.data_contract.raw.episode import validate_episode_manifest


def _metadata():
    return {
        "identity": {"episode_id": "collector_test", "route_id": "0", "scenario_family": "smoke", "town": "Town12", "map": "Town12", "seed": 0},
        "runtime": {"carla_version": "0.9.15", "map_version": "test", "runtime_frequency": 20, "capture_frequency": 10, "start_time": "t0", "end_time": "t1"},
        "student": {"model_name": "uniad", "checkpoint_logical_name": "test", "checkpoint_sha256": "a", "runner_variant": "original_fp32", "runner_manifest_sha256": "b"},
        "teacher": {"teacher_name": "fixture_proxy_v1", "teacher_version": "0", "teacher_commit": "local", "proposal_generator_version": "0", "scorer_namespace": "fixture_proxy_v1", "scorer_version": "0", "selector_version": "0"},
        "evaluator": {"namespace": "b2d_proxy", "version": "0"},
        "code": {"root_git_commit": "a", "competition_commit": "b", "bench2drive_commit": "c", "bench2drivezoo_commit": "d"},
        "schema": {"posttraining_schema": "posttraining_v1"},
    }


def test_collector_finalizes_frozen_formats(tmp_path: Path):
    pytest.importorskip("pyarrow")
    raw_root = tmp_path / "data/raw/posttraining_v1/batches/stage1/b2d/fresh_batch"
    assert not raw_root.exists()
    collector = EpisodeCollector(raw_root, _metadata())
    assert (raw_root / ".collecting").is_dir()
    assert not any((collector.stage / name).exists()
                   for name in ("rgb", "gt", "teacher", "teacher_candidates", "student"))
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    for step in range(3):
        collector.observe(
            {"agent_step": step, "carla_elapsed_seconds": step / 20.0, "control": {"steer": 0.0}},
            images={"CAM_FRONT": image}, privileged_gt={"ego_xy": [step, 0]},
            teacher={"trajectory": [[step, 0], [step + 1, 0]], "scores": [1.0]},
        )
    target = collector.finalize()
    assert (target / "timeline.parquet").is_file()
    assert (target / "events.parquet").is_file()
    assert (target / "rgb/00000000/CAM_FRONT.jpg").is_file()
    assert (target / "manifest.json").is_file()


def test_collector_rejects_nonfinite_timestamp(tmp_path: Path):
    collector = EpisodeCollector(tmp_path, _metadata())
    with pytest.raises(ValueError, match="finite"):
        collector.observe({"agent_step": 0, "carla_elapsed_seconds": float("nan")}, images={"x": np.zeros((2, 2, 3), np.uint8)}, privileged_gt={"ego_xy": [0, 0]}, teacher={"trajectory": [[0, 0]], "scores": [1]})
    collector.abort()


def test_manifest_rejects_unlisted_file_after_finalize(tmp_path: Path):
    collector = EpisodeCollector(tmp_path, _metadata())
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 0.0},
        images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]},
        teacher={"trajectory": [[0.0, 0.0], [1.0, 0.0]], "scores": [1.0]},
    )
    target = collector.finalize()
    (target / "unlisted.txt").write_text("tamper", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest file set mismatch"):
        validate_episode_manifest(target)


def test_teacher_free_episode_is_recorded_without_legacy_gate(tmp_path: Path):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    frame = {"agent_step": 0, "carla_elapsed_seconds": 0.0}
    collector = EpisodeCollector(tmp_path / "raw", _metadata())
    collector.observe(
        frame, images={"CAM_FRONT": image}, privileged_gt={"ego_xy": [0.0, 0.0]},
        teacher=None,
    )
    target = collector.finalize()
    episode = __import__("json").loads((target / "episode.json").read_text())
    assert not list((target / "teacher").glob("*.npz"))
    assert "production_training_eligible" not in episode["runtime"]


@pytest.mark.parametrize("bad_value", [np.array(["not numeric"]), np.array([float("nan")])])
def test_collector_rejects_non_numeric_or_nonfinite_gt(tmp_path: Path, bad_value):
    collector = EpisodeCollector(tmp_path, _metadata())
    with pytest.raises(ValueError, match="finite numeric"):
        collector.observe(
            {"agent_step": 0, "carla_elapsed_seconds": 0.0},
            images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
            privileged_gt={"ego_xy": [0, 0], "bad": bad_value},
            teacher={"trajectory": [[0, 0]], "scores": [1]},
        )
    collector.abort()


def test_collector_rejects_non_numeric_student_output_and_untyped_event(tmp_path: Path):
    image = {"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)}
    teacher = {"trajectory": [[0, 0], [1, 0]], "scores": [1]}
    collector = EpisodeCollector(tmp_path / "student", _metadata())
    with pytest.raises(ValueError, match="finite numeric"):
        collector.observe(
            {"agent_step": 0, "carla_elapsed_seconds": 0.0}, images=image,
            privileged_gt={"ego_xy": [0, 0]}, teacher=teacher,
            reference_outputs={"planning_trajectory": np.zeros((2, 2), np.float32),
                               "bad": np.array(["not numeric"])},
        )
    collector.abort()
    collector = EpisodeCollector(tmp_path / "event", _metadata())
    with pytest.raises(ValueError, match="nonempty event_type"):
        collector.observe(
            {"agent_step": 0, "carla_elapsed_seconds": 0.0}, images=image,
            privileged_gt={"ego_xy": [0, 0]}, teacher=teacher, event={"source": "test"},
        )
    collector.abort()


def _diagnostic_candidates():
    """Nine actual ordered proposals, one rejected with an unknown total."""
    trajectories = np.stack([
        np.stack((np.linspace(0.0, float(index + 1), 31),
                  np.zeros(31)), axis=1)
        for index in range(9)
    ]).astype(np.float32)
    ids = ["candidate_%02d" % index for index in range(9)]
    records = [{
        "proposal_id": candidate_id,
        "total_score": float(80 - index) if index < 8 else None,
        "component_scores": {"safety": float(90 - index)} if index < 8 else {},
        "valid": index < 8,
        "hard_rejection_reason": None if index < 8 else "predicted_actor_overlap",
        "scorer_namespace": "teacher_candidate_proxy_v4", "scorer_version": "2",
        "diagnostics": {
            "geometry": "time_aligned_oriented_box_2d",
            "minimum_signed_clearance_m": float(index + 1) if index < 8 else -0.1,
            "blocking_actor_id": 42,
            "blocking_actor_semantic_class": "vehicle",
            "blocking_relative_time_s": 1.5,
        },
    } for index, candidate_id in enumerate(ids)]
    return {
        "candidate_trajectories": trajectories,
        "candidate_ids": ids,
        "candidate_score_records": records,
        "candidate_scores": [float(80 - index) if index < 8 else float("nan")
                             for index in range(9)],
        "candidate_score_audit": {
            "world_frame": 80, "agent_step": 0, "carla_elapsed_seconds": 4.0,
            "generator_version": "teacher_v4_multimodal",
            "input_context_sha256": "c" * 64,
            "proposal_config_sha256": "d" * 64,
            "candidate_seed": 17,
        },
    }


def _student_score():
    return {
        "world_frame": 80,
        "agent_step": 0,
        "carla_elapsed_seconds": 4.0,
        "trajectory_sha256": "a" * 64,
        "input_context_sha256": "b" * 64,
        "proposal_config_sha256": "d" * 64,
        "trajectory_adapter_version": "uniad_plan_adapter_v1",
        "score_total": 73.5,
        "component_scores": {
            "safety": 80.0, "efficiency": 70.0,
            "comfort": 90.0, "compliance": 100.0,
        },
        "diagnostics": {"geometry": "time_aligned_oriented_box_2d",
                        "minimum_signed_clearance_m": 2.0},
        "score_valid": True,
        "hard_rejection_reason": None,
        "scorer_namespace": "teacher_candidate_proxy_v4",
        "scorer_version": "2",
    }


def test_diagnostic_candidate_scores_are_aligned_without_formal_teacher_label(tmp_path: Path):
    import hashlib
    import json
    import pyarrow.parquet as pq
    import yaml

    metadata = _metadata()
    metadata["teacher"].update({
        "proposal_generator_version": "teacher_v4_multimodal",
        "scorer_namespace": "teacher_candidate_proxy_v4",
        "scorer_version": "2",
    })
    collector = EpisodeCollector(tmp_path / "raw", metadata)
    candidate = _diagnostic_candidates()
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 4.0, "carla_world_frame": 80},
        images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None,
        teacher_candidates=candidate,
    )
    target = collector.finalize()
    assert not list((target / "teacher").glob("*.npz"))
    with np.load(target / "teacher_candidates/00000000.npz", allow_pickle=False) as arrays:
        stored = arrays["candidate_trajectories"]
        assert stored.shape == (9, 31, 2)
    rows = pq.read_table(target / "teacher_candidate_scores_v1.parquet").to_pylist()
    assert len(rows) == 9
    schema = yaml.safe_load((Path(__file__).resolve().parents[1] / "protocol/schemas/posttraining_v1/teacher_candidate_scores.schema.yaml").read_text())
    assert set(schema["required"]) <= rows[0].keys()
    assert [row["candidate_id"] for row in rows] == candidate["candidate_ids"]
    assert [row["candidate_order_index"] for row in rows] == list(range(9))
    for index, row in enumerate(rows):
        assert (row["world_frame"], row["agent_step"], row["carla_elapsed_seconds"]) == (80, 0, 4.0)
        assert row["trajectory_sha256"] == hashlib.sha256(stored[index].tobytes()).hexdigest()
        assert row["evaluator_namespace"] == row["scorer_namespace"] == "teacher_candidate_proxy_v4"
        assert row["generator_version"] == "teacher_v4_multimodal"
        assert row["proposal_config_sha256"] == "d" * 64
        assert row["candidate_set_source"] == "diagnostic"
        assert row["candidate_set_sha256"] == hashlib.sha256(
            (target / "teacher_candidates/00000000.npz").read_bytes()).hexdigest()
        assert row["teacher_id"] == "teacher_v4_multimodal"
        assert row["teacher_version"] == "teacher_v4_multimodal"
    assert rows[0]["score_total"] == 80.0
    assert json.loads(rows[0]["component_scores_json"]) == {"safety": 90.0}
    assert json.loads(rows[0]["diagnostics_json"]) == {
        "blocking_actor_id": 42,
        "blocking_actor_semantic_class": "vehicle",
        "blocking_relative_time_s": 1.5,
        "geometry": "time_aligned_oriented_box_2d",
        "minimum_signed_clearance_m": 1.0,
    }
    assert rows[-1]["score_total"] is None
    assert rows[-1]["hard_rejection_reason"] == "predicted_actor_overlap"
    episode = json.loads((target / "episode.json").read_text())
    assert "production_training_eligible" not in episode["runtime"]
    assert episode["capture"]["teacher_candidate_score_stream"] == "teacher_candidate_scores_v1.parquet"
    manifest = json.loads((target / "manifest.json").read_text())
    names = {item["file"] for item in manifest["files"]}
    assert "teacher_candidates/00000000.npz" in names
    assert "teacher_candidate_scores_v1.parquet" in names
    assert "frame_scores_v1.parquet" not in names
    assert "training_label_eligible" not in rows[0]


@pytest.mark.parametrize("mutation,reason", [
    (lambda value: value["candidate_ids"].reverse(), "order/ID mismatch"),
    (lambda value: value["candidate_score_audit"].update(world_frame=81), "frame/step/time mismatch"),
    (lambda value: value["candidate_score_records"][0].update(scorer_namespace="competition_v1"), "non-official namespace"),
    (lambda value: value["candidate_score_records"][-1].update(hard_rejection_reason=None), "explicit reason"),
    (lambda value: value["candidate_score_records"][0].update(total_score=3.0), "disagree"),
    (lambda value: value["candidate_score_records"][0]["diagnostics"].update(
        minimum_signed_clearance_m=float("nan")), "candidate diagnostics"),
    (lambda value: value["candidate_score_records"][0].pop("diagnostics"),
     "candidate diagnostics must be a mapping"),
    (lambda value: value.pop("candidate_score_records"), "trajectory order"),
    (lambda value: value["candidate_score_audit"].pop("proposal_config_sha256"), "proposal_config_sha256"),
])
def test_diagnostic_candidate_score_integrity_fails_closed(tmp_path: Path, mutation, reason):
    metadata = _metadata()
    collector = EpisodeCollector(tmp_path, metadata)
    candidate = _diagnostic_candidates()
    mutation(candidate)
    with pytest.raises(ValueError, match=reason):
        collector.observe(
            {"agent_step": 0, "carla_elapsed_seconds": 4.0, "carla_world_frame": 80},
            images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
            privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None,
            teacher_candidates=candidate,
        )
    assert not (collector.stage / "teacher_candidate_scores_v1.parquet").exists()
    collector.abort()


def test_old_teacher_payload_does_not_create_candidate_score_table(tmp_path: Path):
    collector = EpisodeCollector(tmp_path, _metadata())
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 0.0},
        images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]},
        teacher={"trajectory": [[0.0, 0.0], [1.0, 0.0]], "scores": [1.0]},
    )
    target = collector.finalize()
    assert not (target / "teacher_candidate_scores_v1.parquet").exists()
    assert not list((target / "teacher_candidates").glob("*.npz"))


def test_diagnostic_candidates_cannot_be_silently_dropped_between_heavy_frames(tmp_path: Path):
    metadata = _metadata()
    collector = EpisodeCollector(tmp_path, metadata)
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 4.0, "carla_world_frame": 80},
        images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None)
    candidate = _diagnostic_candidates()
    candidate["candidate_score_audit"].update(
        agent_step=1, world_frame=81, carla_elapsed_seconds=4.05)
    with pytest.raises(ValueError, match="captured heavy frame"):
        collector.observe(
            {"agent_step": 1, "carla_elapsed_seconds": 4.05, "carla_world_frame": 81},
            images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
            privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None,
            teacher_candidates=candidate)
    collector.abort()


def test_formal_multimodal_teacher_can_be_supervision_ready_without_selection(tmp_path):
    import json
    import numpy as np

    metadata = _metadata()
    candidates = np.stack([
        np.column_stack((np.linspace(0, 3 + index, 31),
                         np.full(31, 0.1 * index)))
        for index in range(6)
    ], axis=0).astype(np.float32)
    teacher = {
        "formal_multimodal": True,
        "candidate_trajectories": candidates,
        "candidate_time_offsets_s": np.linspace(0, 3, 31, dtype=np.float32),
        "trajectory_valid_mask": np.ones((6, 31), dtype=np.uint8),
        "candidate_ids": np.arange(6, dtype=np.int32),
        "candidate_score_records": [
            {"proposal_id": str(index), "total_score": (80.0 - index if index != 2 else None),
             "component_scores": ({"safety": 90.0 - index} if index != 2 else {}),
             "valid": index != 2,
             "hard_rejection_reason": (None if index != 2 else "predicted_actor_overlap"),
             "scorer_namespace": "fixture_proxy_v1", "scorer_version": "0",
             "diagnostics": {"case": "formal_fixture"}}
            for index in range(6)],
        "candidate_score_audit": {
            "world_frame": 80, "agent_step": 0, "carla_elapsed_seconds": 4.0,
            "generator_version": "0", "input_context_sha256": "c" * 64,
            "proposal_config_sha256": None, "candidate_seed": None},
    }
    collector = EpisodeCollector(tmp_path, metadata)
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 4.0,
         "carla_world_frame": 80},
        images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=teacher)
    episode = collector.finalize()
    with np.load(episode / "teacher/00000000.npz", allow_pickle=False) as arrays:
        assert arrays["candidate_trajectories"].shape == (6, 31, 2)
        assert "selected_index" not in arrays.files
        assert "trajectory" not in arrays.files
        assert arrays["trajectory_valid_mask"].shape == (6, 31)
        assert arrays["trajectory_valid_mask"].all()
    import pyarrow.parquet as pq
    import hashlib
    score_rows = pq.read_table(episode / "teacher_candidate_scores_v1.parquet").to_pylist()
    assert len(score_rows) == 6
    assert all(row["candidate_set_source"] == "formal" for row in score_rows)
    assert all(row["candidate_set_sha256"] == hashlib.sha256(
        (episode / "teacher/00000000.npz").read_bytes()).hexdigest() for row in score_rows)
    assert score_rows[2]["score_valid"] is False
    assert score_rows[2]["score_total"] is None
    assert score_rows[2]["hard_rejection_reason"] == "predicted_actor_overlap"
    episode_meta = json.loads((episode / "episode.json").read_text())
    assert "capabilities" not in episode_meta and "readiness" not in episode_meta


def test_formal_multimodal_teacher_rejects_fabricated_or_invalid_label(tmp_path):
    import numpy as np
    import pytest

    metadata = _metadata()
    teacher = {
        "formal_multimodal": True,
        "candidate_trajectories": np.zeros((6, 31, 2), np.float32),
        "candidate_time_offsets_s": np.linspace(0, 3, 31, dtype=np.float32),
        "trajectory_valid_mask": np.ones((6, 31), np.uint8),
        "candidate_ids": np.arange(6, dtype=np.int32),
    }
    collector = EpisodeCollector(tmp_path, metadata)
    with pytest.raises(ValueError, match="paired candidate scores"):
        collector.observe(
            {"agent_step": 0, "carla_elapsed_seconds": 4.0,
             "carla_world_frame": 80},
            images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
            privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=teacher)
    collector.abort()


def test_diagnostic_score_set_hash_tamper_fails_before_finalize(tmp_path: Path):
    metadata = _metadata()
    metadata["teacher"].update({"proposal_generator_version": "teacher_v4_multimodal",
                                "scorer_namespace": "teacher_candidate_proxy_v4",
                                "scorer_version": "2"})
    collector = EpisodeCollector(tmp_path, metadata)
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 4.0, "carla_world_frame": 80},
        images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None,
        teacher_candidates=_diagnostic_candidates())
    collector._teacher_candidate_score_rows[0]["candidate_set_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="candidate score table set SHA differs"):
        collector.finalize()
    collector.abort()


def test_new_batched_collector_finalizes_under_scene_and_verifies_shared_map(tmp_path: Path):
    from src.onsite_common.data_contract.raw.map_assets import store_opendrive
    from src.onsite_common.experiments.identity import RunIdentity

    raw_root = tmp_path / "data/raw/posttraining_v1/batches/stage1/b2d/pilot_scene"
    metadata = _metadata()
    identity = RunIdentity(stage="stage1", source="b2d",
                           scene="b2d_uniad_6502_Junction",
                           timestamp="20260916T090000Z", model="uniad",
                           purpose="collect", repeat=0,
                           experiment_id="collector_test", batch_id="pilot_scene")
    metadata["run_identity"] = identity.__dict__
    reference = dict(store_opendrive(raw_root, "<OpenDRIVE>batch map</OpenDRIVE>"))
    reference["map_name"] = "/Game/Carla/Maps/Town12"
    metadata["runtime"]["map_reference"] = reference
    collector = EpisodeCollector(raw_root, metadata)
    collector.observe(
        {"agent_step": 0, "carla_elapsed_seconds": 0.0},
        images={"CAM_FRONT": np.zeros((2, 2, 3), np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]},
        teacher={"trajectory": [[0.0, 0.0], [1.0, 0.0]], "scores": [1.0]},
    )
    episode = collector.finalize()
    assert episode == (
        raw_root / "b2d_uniad_6502_Junction/episodes/collector_test")
    assert validate_episode_manifest(episode)["status"] == "complete"
    assert not (raw_root / "episodes/collector_test").exists()
    (raw_root / reference["opendrive_asset"]).write_text("tampered map")
    with pytest.raises(ValueError, match="OpenDRIVE asset .* mismatch"):
        validate_episode_manifest(episode)
