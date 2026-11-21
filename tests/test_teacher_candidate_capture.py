"""Candidate score capture must preserve identity and rejection semantics."""
from dataclasses import replace

import pytest

from src.onsite_common.teacher.candidate_capture import (
    candidate_capture_payload, join_live_scores_to_metric,
    live_score_sidecar_row, read_live_score_sidecar, score_candidate_frame)
from src.onsite_common.teacher.v4 import TeacherV4Generator, TeacherV4Scorer
from src.onsite_common.teacher.contracts import TeacherScoreBatch


def _frame():
    state = {"timestamp": 12.5, "world_frame": 1250,
             "coordinate_frame": "carla_ego_x_forward_y_right", "ego_speed_mps": 8.0}
    route = {"centerline_xy": [(0.0, 0.0), (100.0, 0.0)],
             "target_speed_mps": 8.0, "coordinate_frame": "carla_ego_x_forward_y_right"}
    scenario = {"timestamp": 12.5, "world_frame": 1250,
                "coordinate_frame": "carla_ego_x_forward_y_right", "candidate_seed": 73}
    batch = TeacherV4Generator().propose(state, route, scenario)
    scoring = {"context_complete": True, "actor_prediction_complete": True,
               "world_frame": 1250, "timestamp": 12.5,
               "coordinate_frame": "carla_ego_x_forward_y_right",
               "actors": [], "ego_half_length_m": 2.0,
               "ego_half_width_m": 0.8,
               "route": {"centerline_xy": [[0.0, 0.0], [100.0, 0.0]],
                         "legal_half_width_m": 3.0, "expected_progress_m": 30.0},
               "traffic": {
                   "relative_timestamps_s": [round(index * 0.1, 10) for index in range(31)],
                   "signal_states": ["none"] * 31,
                   "stop_line_progress_m": None,
               }}
    scored = TeacherV4Scorer().score(batch, state, scoring)
    return state, route, scoring, batch, scored


def test_nine_candidate_scores_preserve_order_and_components():
    state, route, context, batch, scores = _frame()
    payload = candidate_capture_payload(
        batch, scores, agent_step=12, world_frame=1250,
        carla_elapsed_seconds=12.5, privileged_state=state,
        route_context=route, scenario_context=context,
        proposal_config_sha256="a" * 64)
    assert payload["candidate_trajectories"].shape == (9, 31, 2)
    assert payload["candidate_ids"] == [p.proposal_id for p in batch.proposals]
    assert len(payload["candidate_score_records"]) == 9
    assert all("comfort" in row["component_scores"] for row in payload["candidate_score_records"])
    assert all(row["diagnostics"]["geometry"] == "time_aligned_oriented_box_2d"
               for row in payload["candidate_score_records"])
    assert payload["candidate_score_audit"]["candidate_seed"] == 73


def test_rejected_candidate_keeps_null_and_reason():
    state, route, context, batch, scores = _frame()
    first = replace(scores.scores[0], total_score=None, component_scores={}, valid=False,
                    hard_rejection_reason="predicted_actor_overlap")
    rejected = TeacherScoreBatch([first, *scores.scores[1:]], scores.scorer_namespace,
                                 scores.scorer_version)
    payload = candidate_capture_payload(
        batch, rejected, agent_step=12, world_frame=1250,
        carla_elapsed_seconds=12.5, privileged_state=state,
        route_context=route, scenario_context=context, proposal_config_sha256=None)
    assert payload["candidate_score_records"][0]["total_score"] is None
    assert payload["candidate_score_records"][0]["hard_rejection_reason"] == "predicted_actor_overlap"
    assert payload["candidate_score_records"][0]["diagnostics"] == first.diagnostics


def test_nonfinite_candidate_diagnostics_are_rejected():
    state, route, context, batch, scores = _frame()
    first = replace(scores.scores[0], diagnostics={"minimum_signed_clearance_m": float("nan")})
    invalid = TeacherScoreBatch([first, *scores.scores[1:]], scores.scorer_namespace,
                                scores.scorer_version)
    with pytest.raises(ValueError, match="candidate diagnostics"):
        candidate_capture_payload(
            batch, invalid, agent_step=12, world_frame=1250,
            carla_elapsed_seconds=12.5, privileged_state=state,
            route_context=route, scenario_context=context, proposal_config_sha256=None)


def test_reordered_scores_are_rejected():
    state, route, context, batch, scores = _frame()
    reordered = TeacherScoreBatch(list(reversed(scores.scores)), scores.scorer_namespace,
                                  scores.scorer_version)
    with pytest.raises(ValueError, match="order or identity"):
        candidate_capture_payload(
            batch, reordered, agent_step=12, world_frame=1250,
            carla_elapsed_seconds=12.5, privileged_state=state,
            route_context=route, scenario_context=context, proposal_config_sha256=None)


def test_common_entrypoint_generates_and_scores_every_v4_candidate():
    state, route, context, _batch, _scores = _frame()
    evidence = score_candidate_frame(
        TeacherV4Generator(), TeacherV4Scorer(), agent_step=12,
        world_frame=1250, carla_elapsed_seconds=12.5, privileged_state=state,
        route_context=route,
        generation_context={"timestamp": 12.5, "world_frame": 1250,
                            "coordinate_frame": "carla_ego_x_forward_y_right",
                            "candidate_seed": 73},
        scoring_context=context, proposal_config_sha256="a" * 64)
    assert len(evidence["candidate_score_records"]) == 9
    assert evidence["candidate_score_records"][0]["scorer_namespace"] == "teacher_candidate_proxy_v4"


def test_v4_scored_candidates_reach_separate_raw_artifacts(tmp_path):
    """Synthetic frame validates the real collector path, not driving quality."""
    import numpy as np
    import pyarrow.parquet as pq
    from src.onsite_common.collection import EpisodeCollector

    state, route, context, _batch, _scores = _frame()
    payload = score_candidate_frame(
        TeacherV4Generator(), TeacherV4Scorer(), agent_step=12,
        world_frame=1250, carla_elapsed_seconds=12.5, privileged_state=state,
        route_context=route,
        generation_context={"timestamp": 12.5, "world_frame": 1250,
                            "coordinate_frame": "carla_ego_x_forward_y_right",
                            "candidate_seed": 73},
        scoring_context=context, proposal_config_sha256="a" * 64)
    meta = {
        "identity": {"episode_id": "candidate_capture_test", "route_id": "x",
                     "scenario_family": "synthetic_test", "town": "Town12", "map": "Town12", "seed": 73},
        "runtime": {"carla_version": "0.9.15", "map_version": "test", "runtime_frequency": 20,
                    "capture_frequency": 10, "start_time": "test", "end_time": "test"},
        "student": {"model_name": "uniad", "checkpoint_logical_name": "test",
                    "checkpoint_sha256": "a", "runner_variant": "original_fp32",
                    "runner_manifest_sha256": "b"},
        "teacher": {"teacher_name": "teacher_v4_multimodal",
                    "teacher_version": "teacher_v4_multimodal", "teacher_commit": "test",
                        "proposal_generator_version": payload["candidate_score_audit"]["generator_version"],
                    "scorer_namespace": "teacher_candidate_proxy_v4",
                    "scorer_version": "4", "selector_version": "not_selected",
        },
        "evaluator": {"namespace": "b2d_proxy", "version": "test"},
        "code": {"root_git_commit": "test", "competition_commit": "test",
                 "bench2drive_commit": "test", "bench2drivezoo_commit": "test"},
        "schema": {"posttraining_schema": "posttraining_v1"},
    }
    collector = EpisodeCollector(tmp_path, meta)
    collector.observe(
        {"agent_step": 12, "carla_world_frame": 1250,
         "carla_elapsed_seconds": 12.5},
        images={"CAM_FRONT": np.zeros((8, 8, 3), dtype=np.uint8)},
        privileged_gt={"ego_xy": [0.0, 0.0]}, teacher=None,
        teacher_candidates=payload)
    episode = collector.finalize()
    rows = pq.read_table(episode / "teacher_candidate_scores_v1.parquet").to_pylist()
    assert len(rows) == 9
    assert all(row["evaluator_namespace"] == "teacher_candidate_proxy_v4" for row in rows)
    assert all(row["diagnostics_json"] for row in rows)
    assert (episode / "teacher_candidates/00000012.npz").is_file()
    assert not (episode / "teacher/00000012.npz").exists()


def test_live_score_sidecar_matches_every_heavy_metric_frame(tmp_path):
    state, route, context, _batch, _scores = _frame()
    evidence = score_candidate_frame(
        TeacherV4Generator(), TeacherV4Scorer(), agent_step=12,
        world_frame=1250, carla_elapsed_seconds=12.5, privileged_state=state,
        route_context=route,
        generation_context={"timestamp": 12.5, "world_frame": 1250,
                            "coordinate_frame": "carla_ego_x_forward_y_right",
                            "candidate_seed": 73},
        scoring_context=context, proposal_config_sha256="a" * 64)
    student = {
        "agent_step": 12, "world_frame": 1250, "carla_elapsed_seconds": 12.5,
        "trajectory_sha256": "b" * 64, "input_context_sha256": "c" * 64,
        "scoring_context_sha256": evidence["candidate_score_audit"]["scoring_context_sha256"],
        "scorer_config_sha256": evidence["candidate_score_audit"]["scorer_config_sha256"],
        "trajectory_adapter_version": "uniad_plan_adapter_v1",
        "score_total": 70.0, "component_scores": {"safety": 80.0},
        "score_valid": True, "hard_rejection_reason": None,
        "scorer_namespace": "teacher_candidate_proxy_v4", "scorer_version": "4",
    }
    row = live_score_sidecar_row(
        agent_step=12, world_frame=1250, carla_elapsed_seconds=12.5,
        teacher_candidate_evidence=evidence)
    import json
    path = tmp_path / "scores.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = read_live_score_sidecar(path)
    joined = join_live_scores_to_metric(loaded, [{
        "agent_step": 12, "carla_world_frame": 1250,
        "carla_elapsed_seconds": 12.5, "heavy_capture_index": 0,
    }])
    assert "student_trajectory_score" not in joined[1250]
    assert joined[1250]["teacher_candidate_evidence"]["candidate_score_audit"]["world_frame"] == 1250
    with pytest.raises(ValueError, match="every captured heavy"):
        join_live_scores_to_metric(loaded, [{
            "agent_step": 12, "carla_world_frame": 1250,
            "carla_elapsed_seconds": 12.5, "heavy_capture_index": None,
        }])


def test_shared_context_hash_is_proposal_independent_and_tamper_protected(tmp_path):
    from copy import deepcopy
    import json
    from src.onsite_common.teacher.context_snapshot import (
        canonical_score_context, score_context_sha256, verify_score_context)

    state, route, context, batch, scores = _frame()
    first = candidate_capture_payload(
        batch, scores, agent_step=12, world_frame=1250,
        carla_elapsed_seconds=12.5, privileged_state=state,
        route_context=route, scenario_context=context,
        proposal_config_sha256="a" * 64)
    snapshot = first["scoring_context"]
    digest = first["candidate_score_audit"]["scoring_context_sha256"]
    assert score_context_sha256(snapshot) == digest
    assert canonical_score_context(state, context, world_frame=1250,
                                   timestamp=12.5) == snapshot
    assert score_context_sha256(json.loads(json.dumps(snapshot, sort_keys=False))) == digest
    assert snapshot["scenario_context"]["traffic"]["signal_states"] == ["none"] * 31
    assert snapshot["scenario_context"]["route"]["centerline_xy"] == [[0.0, 0.0], [100.0, 0.0]]
    assert verify_score_context(snapshot, digest, world_frame=1250, timestamp=12.5)

    changed = deepcopy(snapshot)
    changed["scenario_context"]["route"]["expected_progress_m"] += 1.0
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_score_context(changed, digest)
    with pytest.raises(ValueError, match="world frame"):
        verify_score_context(snapshot, digest, world_frame=1251)
    changed = deepcopy(snapshot)
    changed["scenario_context"]["actors"] = [{"actor_id": 4, "world_frame": 1250}]
    with pytest.raises(ValueError, match="semantic class|timeline"):
        verify_score_context(changed, digest)


def test_live_sidecar_keeps_one_teacher_score_source():
    state, route, context, _batch, _scores = _frame()
    evidence = score_candidate_frame(
        TeacherV4Generator(), TeacherV4Scorer(), agent_step=12,
        world_frame=1250, carla_elapsed_seconds=12.5, privileged_state=state,
        route_context=route,
        generation_context={"timestamp": 12.5, "world_frame": 1250,
                            "coordinate_frame": "carla_ego_x_forward_y_right",
                            "candidate_seed": 73},
        scoring_context=context, proposal_config_sha256="a" * 64)
    row = live_score_sidecar_row(
        agent_step=12, world_frame=1250, carla_elapsed_seconds=12.5,
        teacher_candidate_evidence=evidence)
    assert "student_trajectory_score" not in row
    assert row["scoring_context_sha256"] == evidence["candidate_score_audit"]["scoring_context_sha256"]


def test_context_rejects_nonfinite_object_and_missing_forecast():
    from src.onsite_common.teacher.context_snapshot import canonical_score_context

    state, _route, context, _batch, _scores = _frame()
    broken = {**context, "actors": [object()]}
    with pytest.raises(ValueError, match="unsupported JSON"):
        canonical_score_context(state, broken, world_frame=1250, timestamp=12.5)
    broken = {**context, "ego_half_length_m": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        canonical_score_context(state, broken, world_frame=1250, timestamp=12.5)
    broken = {**context, "actor_prediction_complete": False}
    with pytest.raises(ValueError, match="complete"):
        canonical_score_context(state, broken, world_frame=1250, timestamp=12.5)


def test_scorer_only_config_sha_changes_independently_of_generator() -> None:
    from src.onsite_common.teacher.candidate_capture import scorer_config_sha256
    first = TeacherV4Scorer()
    changed = TeacherV4Scorer(replace(
        first.config, efficiency_exponent=first.config.efficiency_exponent + 0.1))
    assert scorer_config_sha256(first) == scorer_config_sha256(TeacherV4Scorer())
    assert scorer_config_sha256(first) != scorer_config_sha256(changed)
