"""Meaningful invariants for project-generated Teacher v4 candidate ranking."""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import pytest

from src.onsite_common.teacher.contracts import TeacherProposal, TeacherProposalBatch
from src.onsite_common.teacher.v4 import TeacherV4Generator, TeacherV4Scorer, V4GeneratorConfig, V4ScorerConfig
from src.onsite_common.teacher.v4.generator import DEFAULT_CONFIG_PATH


def _batch(speed=8.0, target=8.0, seed=73, config=None):
    return TeacherV4Generator(config).propose(
        privileged_state={"timestamp": 12.5, "world_frame": 1250,
                          "coordinate_frame": "carla_ego_x_forward_y_right",
                          "ego_speed_mps": speed},
        route_context={"centerline_xy": [(0.0, 0.0), (100.0, 0.0)],
                       "target_speed_mps": target,
                       "coordinate_frame": "carla_ego_x_forward_y_right"},
        scenario_context={"timestamp": 12.5, "world_frame": 1250,
                          "coordinate_frame": "carla_ego_x_forward_y_right",
                          "candidate_seed": seed},
    )


def _world(batch, actors=None, signal="none", stop_line=None):
    state = {"world_frame": 1250, "timestamp": 12.5,
             "coordinate_frame": "carla_ego_x_forward_y_right"}
    context = {
        "context_complete": True,
        "actor_prediction_complete": True,
        "world_frame": 1250,
        "timestamp": 12.5,
        "coordinate_frame": "carla_ego_x_forward_y_right",
        "actors": [] if actors is None else actors,
        "ego_half_length_m": 2.0,
        "ego_half_width_m": 0.8,
        "route": {"centerline_xy": [[0.0, 0.0], [100.0, 0.0]],
                  "legal_half_width_m": 3.0, "expected_progress_m": 30.0},
        "traffic": {
            "relative_timestamps_s": [round(index * 0.1, 10) for index in range(31)],
            "signal_states": [signal] * 31,
            "stop_line_progress_m": stop_line,
        },
    }
    return state, context


def _actor_box(batch, positions, *, actor_id=42, semantic_class="vehicle",
               heading=0.0, half_length=2.0, half_width=0.8):
    count = len(positions)
    return {
        "actor_id": actor_id,
        "semantic_class": semantic_class,
        "world_frame": 1250,
        "positions_xy": positions,
        "relative_timestamps_s": batch.proposals[0].metadata["relative_timestamps_s"],
        "heading_rad": [heading] * count,
        "half_length_m": [half_length] * count,
        "half_width_m": [half_width] * count,
    }


def test_nine_policies_have_distinct_dense_geometry_and_deterministic_seed() -> None:
    batch = _batch()
    repeated = _batch()
    assert [p.proposal_id for p in batch.proposals] == [
        "yield_stop", "yield_creep", "cautious", "nominal_slow", "nominal",
        "progress", "brisk_progress", "assertive_progress", "max_progress",
    ]
    assert [p.trajectory for p in batch.proposals] == [p.trajectory for p in repeated.proposals]
    endpoints = [float(p.trajectory[-1][0]) for p in batch.proposals]
    assert endpoints == sorted(endpoints)
    assert len(set(round(x, 3) for x in endpoints)) == 9
    for proposal in batch.proposals:
        times = proposal.metadata["relative_timestamps_s"]
        assert len(times) == len(proposal.trajectory) == len(proposal.speed_profile) == 31
        assert times[0] == 0.0 and times[-1] == 3.0
        assert proposal.metadata["candidate_seed"] == 73
        assert proposal.metadata["candidate_count"] == 9
        assert proposal.metadata["trajectory_origin"] == "project_generated_v4"
        assert all(math.isfinite(x) for point in proposal.trajectory for x in point)
        accelerations = proposal.metadata["acceleration_mps2"]
        assert min(accelerations) >= -5.0 - 1e-9
        assert max(accelerations) <= 2.5 + 1e-9


def test_proxy_progress_and_comfort_are_measured_from_trajectory() -> None:
    batch = _batch()
    state, context = _world(batch)
    scores = TeacherV4Scorer().score(batch, state, context)
    assert scores.scorer_namespace == "teacher_candidate_proxy_v4"
    assert scores.scorer_version == "4"
    by_id = {value.proposal_id: value for value in scores.scores}
    assert all(value.valid and value.total_score is not None for value in scores.scores)
    assert (by_id["yield_stop"].component_scores["efficiency"]
            < by_id["nominal"].component_scores["efficiency"]
            < by_id["progress"].component_scores["efficiency"])
    assert by_id["yield_stop"].component_scores["comfort"] < by_id["nominal"].component_scores["comfort"]
    assert all(0.0 <= value.total_score <= 100.0 for value in scores.scores)


def test_predicted_actor_overlap_rejects_unsafe_branches() -> None:
    batch = _batch()
    actor = _actor_box(batch, [[20.0, 0.0]] * 31, half_length=1.0,
                       half_width=0.5)
    state, context = _world(batch, actors=[actor])
    scorer = TeacherV4Scorer()
    values = {item.proposal_id: item for item in scorer.score(batch, state, context).scores}
    assert values["yield_stop"].valid
    assert values["nominal"].hard_rejection_reason == "predicted_actor_overlap"
    assert values["progress"].hard_rejection_reason == "predicted_actor_overlap"
    assert values["nominal"].total_score is None
    diagnostic = values["nominal"].diagnostics
    assert diagnostic["blocking_actor_id"] == 42
    assert diagnostic["blocking_actor_semantic_class"] == "vehicle"
    assert diagnostic["minimum_signed_clearance_m"] <= 0
    assert 0.0 <= diagnostic["blocking_relative_time_s"] <= 3.0
    assert 0.0 <= diagnostic["first_overlap_relative_time_s"] <= diagnostic["blocking_relative_time_s"]
    assert diagnostic["first_offroad_relative_time_s"] is None


def test_adjacent_parallel_boxes_are_not_rejected_by_circumscribed_radius():
    batch = _batch()
    actor = _actor_box(batch, [[12.0, 2.0]] * 31)
    state, context = _world(batch, actors=[actor])
    scorer = TeacherV4Scorer()
    values = {item.proposal_id: item for item in scorer.score(batch, state, context).scores}
    assert values["nominal"].valid
    assert values["nominal"].hard_rejection_reason is None
    assert values["nominal"].diagnostics["minimum_signed_clearance_m"] > 0


def test_crossing_oriented_box_at_aligned_time_remains_rejected():
    batch = _batch()
    nominal = next(item for item in batch.proposals if item.proposal_id == "nominal")
    crossing_index = 15
    x = nominal.trajectory[crossing_index][0]
    positions = [[x, 3.0 - 0.2 * index] for index in range(31)]
    actor = _actor_box(
        batch, positions, actor_id=99, semantic_class="walker",
        heading=math.pi / 2.0, half_length=0.5, half_width=0.3,
    )
    state, context = _world(batch, actors=[actor])
    scorer = TeacherV4Scorer()
    values = {item.proposal_id: item for item in scorer.score(batch, state, context).scores}
    assert values["nominal"].hard_rejection_reason == "predicted_actor_overlap"
    diagnostic = values["nominal"].diagnostics
    assert diagnostic["blocking_actor_id"] == 99
    assert diagnostic["blocking_actor_semantic_class"] == "walker"
    assert diagnostic["blocking_relative_time_s"] == pytest.approx(1.5, abs=0.3)
    assert diagnostic["minimum_signed_clearance_m"] <= 0


def test_red_stop_line_and_high_speed_change_compliance() -> None:
    batch = _batch()
    state, context = _world(batch, signal="red", stop_line=10.0)
    values = {item.proposal_id: item for item in TeacherV4Scorer().score(batch, state, context).scores}
    assert values["yield_stop"].valid
    assert values["nominal"].hard_rejection_reason == "predicted_red_light_crossing"
    assert values["progress"].hard_rejection_reason == "predicted_red_light_crossing"

    faster = _batch(speed=19.0, target=19.5)
    state, context = _world(faster)
    values = {item.proposal_id: item for item in TeacherV4Scorer().score(faster, state, context).scores}
    assert values["nominal"].component_scores["compliance"] == 100.0
    assert values["progress"].component_scores["compliance"] == 75.0


def test_missing_world_semantics_and_sparse_student_fail_closed() -> None:
    batch = _batch()
    state, context = _world(batch)
    scorer = TeacherV4Scorer()
    for missing in ("actors", "route", "traffic", "actor_prediction_complete"):
        incomplete = copy.deepcopy(context)
        incomplete.pop(missing)
        with pytest.raises(ValueError, match="missing|required"):
            scorer.score(batch, state, incomplete)
    incomplete = copy.deepcopy(context)
    incomplete["context_complete"] = False
    with pytest.raises(ValueError, match="context_complete"):
        scorer.score(batch, state, incomplete)
    incomplete = copy.deepcopy(context)
    incomplete["world_frame"] += 1
    with pytest.raises(ValueError, match="world_frame"):
        scorer.score(batch, state, incomplete)
    incomplete = copy.deepcopy(context)
    incomplete_actor = _actor_box(batch, [[20.0, 0.0]] * 31)
    incomplete_actor["relative_timestamps_s"] = [0.1 * i + 0.01 for i in range(31)]
    incomplete["actors"] = [incomplete_actor]
    with pytest.raises(ValueError, match="timestamps are not aligned"):
        scorer.score(batch, state, incomplete)
    incomplete = copy.deepcopy(context)
    incomplete["traffic"]["relative_timestamps_s"][-1] = 2.9
    with pytest.raises(ValueError, match="timeline"):
        scorer.score(batch, state, incomplete)
    sparse = batch.proposals[0]
    sparse_meta = dict(sparse.metadata)
    sparse_meta["relative_timestamps_s"] = [0.5 * i for i in range(7)]
    sparse_meta["heading_rad"] = [0.0] * 7
    sparse_candidate = TeacherProposal(
        proposal_id="student_sparse", trajectory=sparse.trajectory[::5],
        speed_profile=sparse.speed_profile[::5], source="uniad", timestamp=batch.timestamp,
        metadata=sparse_meta,
    )
    with pytest.raises(ValueError, match="dense"):
        scorer.score(TeacherProposalBatch([sparse_candidate], batch.timestamp, "uniad"), state, context)


def test_invalid_geometry_and_duplicate_ids_fail_closed() -> None:
    generator = TeacherV4Generator()
    state = {"timestamp": 12.5, "world_frame": 1250,
             "coordinate_frame": "carla_ego_x_forward_y_right", "ego_speed_mps": 8.0}
    route = {"centerline_xy": [[0, 0], [100, 0]], "target_speed_mps": 8.0,
             "coordinate_frame": "carla_ego_x_forward_y_right"}
    scenario = {"timestamp": 12.5, "world_frame": 1250,
                "coordinate_frame": "carla_ego_x_forward_y_right", "candidate_seed": 73}
    with pytest.raises(ValueError, match="finite"):
        generator.propose(state, {**route, "centerline_xy": [[0, 0], [float("nan"), 0]]}, scenario)
    with pytest.raises(ValueError, match="too short"):
        generator.propose(state, {**route, "centerline_xy": [[0, 0], [5, 0]]}, scenario)
    with pytest.raises(ValueError, match="seed"):
        generator.propose(state, route, {**scenario, "candidate_seed": -1})
    with pytest.raises(ValueError, match="world_frame mismatch"):
        generator.propose(state, route, {**scenario, "world_frame": 1251})
    batch = _batch()
    state, context = _world(batch)
    duplicate = TeacherProposalBatch([batch.proposals[0], batch.proposals[0]], batch.timestamp, batch.source)
    with pytest.raises(ValueError, match="unique"):
        TeacherV4Scorer().score(duplicate, state, context)



def test_teacher_route_corner_uses_exact_arclength_and_rejects_corruption() -> None:
    # The first 0.1 s crosses a sharp route corner. Its chord is shorter than
    # the speed integral, although the generator output is physically exact.
    route = [[0.0, 0.0], [0.5, 0.0], [-30.0, 30.0]]
    batch = TeacherV4Generator().propose(
        privileged_state={"timestamp": 12.5, "world_frame": 1250,
                          "coordinate_frame": "carla_ego_x_forward_y_right",
                          "ego_speed_mps": 8.0},
        route_context={"centerline_xy": route, "target_speed_mps": 8.0,
                       "coordinate_frame": "carla_ego_x_forward_y_right"},
        scenario_context={"timestamp": 12.5, "world_frame": 1250,
                          "coordinate_frame": "carla_ego_x_forward_y_right",
                          "candidate_seed": 73},
    )
    state, context = _world(batch)
    context["route"]["centerline_xy"] = route
    first = batch.proposals[0]
    chord = math.dist(first.trajectory[0], first.trajectory[1])
    traveled = first.metadata["route_progress_m"][1]
    assert traveled - chord > 0.2
    scores = TeacherV4Scorer().score(batch, state, context)
    assert len(scores.scores) == 9
    assert all(score.total_score is not None or score.hard_rejection_reason
               for score in scores.scores)

    changed_xy = copy.deepcopy(first)
    changed_xy.trajectory[1][1] += 0.05
    with pytest.raises(ValueError, match="route arclength sample"):
        TeacherV4Scorer().score(
            TeacherProposalBatch([changed_xy], batch.timestamp, batch.source),
            state, context)
    changed_speed = copy.deepcopy(first)
    changed_speed.speed_profile[1] += 1.0
    with pytest.raises(ValueError, match="speed route arclength"):
        TeacherV4Scorer().score(
            TeacherProposalBatch([changed_speed], batch.timestamp, batch.source),
            state, context)
    changed_progress = copy.deepcopy(first)
    changed_progress.metadata["route_progress_m"][1] += 0.1
    with pytest.raises(ValueError, match="route arclength sample"):
        TeacherV4Scorer().score(
            TeacherProposalBatch([changed_progress], batch.timestamp, batch.source),
            state, context)

    missing_provenance = copy.deepcopy(first)
    missing_provenance.metadata.pop("generator_version")
    with pytest.raises(ValueError, match="provenance"):
        TeacherV4Scorer().score(
            TeacherProposalBatch([missing_provenance], batch.timestamp, batch.source),
            state, context)


def test_proxy_aggregate_shape_matches_pinned_official_model_for_known_dimensions() -> None:
    # The inputs are synthetic candidate proxy dimensions, not official events.
    import importlib.util
    from pathlib import Path

    path = (Path(__file__).resolve().parents[1]
            / "third_party/official_evaluation/competition_v1/EvaluationSystem"
            / "evaluateUtils/score_model.py")
    spec = importlib.util.spec_from_file_location("pinned_official_score_model", path)
    assert spec is not None and spec.loader is not None
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)

    batch = _batch()
    state, context = _world(batch)
    for score in TeacherV4Scorer().score(batch, state, context).scores:
        dimensions = score.component_scores
        assert score.total_score == official.calculate_total_score(
            dimensions["safety"], dimensions["efficiency"],
            dimensions["comfort"], dimensions["compliance"],
        )


def test_low_speed_still_has_nine_real_branches_and_zero_target_fails_dedup() -> None:
    batch = _batch(speed=0.0, target=8.0)
    endpoints = [round(float(proposal.trajectory[-1][0]), 3) for proposal in batch.proposals]
    assert len(batch.proposals) == len(set(endpoints)) == 9
    assert endpoints[0] == 0.0
    assert endpoints[-1] > endpoints[5] > endpoints[1]
    with pytest.raises(ValueError, match="duplicate physical trajectories"):
        _batch(speed=0.0, target=0.0)


def test_single_yaml_config_selects_six_to_twelve_and_rejects_bad_values() -> None:
    import yaml

    teacher = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    profile = teacher["profiles"]["teacher_v4_multimodal"]
    assert teacher["schema_version"] == "onsite_teacher_v2"
    assert profile["schema_version"] == "teacher_v4_profile_v1"
    section = profile["generator"]
    assert V4GeneratorConfig.load_yaml() == V4GeneratorConfig.from_mapping(section)
    for count in range(6, 13):
        config = V4GeneratorConfig.from_mapping({**section, "candidate_count": count})
        batch = _batch(config=config)
        assert len(batch.proposals) == count
        assert len({tuple(round(v, 3) for xy in proposal.trajectory for v in xy)
                    for proposal in batch.proposals}) == count
    for count in (5, 13, True):
        with pytest.raises(ValueError, match="candidate_count"):
            V4GeneratorConfig.from_mapping({**section, "candidate_count": count})
    with pytest.raises(ValueError, match="requires exactly"):
        V4GeneratorConfig.from_mapping({**section, "untracked_parameter": 1})
    with pytest.raises(ValueError, match="dynamics limits"):
        V4GeneratorConfig.from_mapping({**section, "max_acceleration_mps2": 1.0})
    with pytest.raises(ValueError, match="unique"):
        duplicate_policies = [dict(item) for item in section["policies"]]
        duplicate_policies[1]["name"] = duplicate_policies[0]["name"]
        V4GeneratorConfig.from_mapping({**section, "policies": duplicate_policies})


def test_scorer_section_is_loaded_and_controls_proxy_components() -> None:
    import yaml

    teacher = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    profile = teacher["profiles"]["teacher_v4_multimodal"]
    assert set(teacher) == {"schema_version", "selection", "profiles"}
    assert set(profile) == {"schema_version", "planning", "generator", "scorer"}
    section = profile["scorer"]
    assert V4ScorerConfig.load_yaml() == V4ScorerConfig.from_mapping(section)
    assert section["namespace"] == "teacher_candidate_proxy_v4"
    assert section["schema_version"] == "teacher_v4_proxy_scorer_v4"
    assert section["version"] == "4"

    batch = _batch()
    actor = _actor_box(batch, [[12.0, 0.0]] * 31,
                       half_length=1.0, half_width=0.5)
    state, context = _world(batch, actors=[actor])
    baseline = {score.proposal_id: score for score in TeacherV4Scorer().score(batch, state, context).scores}
    tuned = copy.deepcopy(section)
    tuned["geometry"]["full_safety_clearance_m"] = 4.0
    tuned["comfort"]["penalty_per_exceedance_ratio"] = 40.0
    scorer = TeacherV4Scorer(V4ScorerConfig.from_mapping(tuned))
    changed = {score.proposal_id: score for score in scorer.score(batch, state, context).scores}
    assert changed["yield_stop"].valid
    assert changed["yield_stop"].component_scores["safety"] < baseline["yield_stop"].component_scores["safety"]
    assert changed["yield_stop"].component_scores["comfort"] < baseline["yield_stop"].component_scores["comfort"]
    assert changed["yield_stop"].total_score < baseline["yield_stop"].total_score
    assert changed["nominal"].hard_rejection_reason == baseline["nominal"].hard_rejection_reason

    weighted = copy.deepcopy(section)
    weighted["aggregate"].update({"safety_weight": 1.0, "comfort_weight": 0.0,
                                  "compliance_weight": 0.0, "efficiency_exponent": 1.0})
    state, empty_world = _world(batch)
    score = TeacherV4Scorer(V4ScorerConfig.from_mapping(weighted)).score(batch, state, empty_world).scores[0]
    assert score.total_score == round(score.component_scores["safety"] *
                                    score.component_scores["efficiency"] / 100.0, 2)


def test_scorer_config_rejects_official_namespace_and_invalid_weights() -> None:
    import yaml

    section = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))["profiles"]["teacher_v4_multimodal"]["scorer"]
    with pytest.raises(ValueError, match="proxy namespace"):
        V4ScorerConfig.from_mapping({**section, "namespace": "competition_v1"})
    with pytest.raises(ValueError, match="version 2"):
        V4ScorerConfig.from_mapping({
            **section,
            "schema_version": "teacher_v4_proxy_scorer_v1",
            "version": "1",
        })
    bad_weights = copy.deepcopy(section)
    bad_weights["aggregate"]["safety_weight"] = 0.8
    with pytest.raises(ValueError, match="sum to one"):
        V4ScorerConfig.from_mapping(bad_weights)
    bad_threshold = copy.deepcopy(section)
    bad_threshold["comfort"]["thresholds"]["yaw_rate_radps"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        V4ScorerConfig.from_mapping(bad_threshold)
    bad_horizon = copy.deepcopy(section)
    bad_horizon["temporal"]["horizon_s"] = 2.0
    with pytest.raises(ValueError, match="3 s"):
        V4ScorerConfig.from_mapping(bad_horizon)
    with pytest.raises(ValueError, match="requires exactly"):
        V4ScorerConfig.from_mapping({**section, "mystery_weight": 1.0})


@pytest.mark.parametrize("failure", [None, "predicted_actor_overlap", "predicted_red_light_crossing", "predicted_offroad"])
def test_student_and_teacher_share_components_without_student_rejection(failure):
    batch = _batch()
    actor = _actor_box(batch, [[20.0, 0.0]] * 31)
    state, context = _world(batch, actors=[actor] if failure == "predicted_actor_overlap" else [])
    if failure == "predicted_red_light_crossing":
        context["traffic"]["signal_states"] = ["red"] * 31
        context["traffic"]["stop_line_progress_m"] = 10.0
    if failure == "predicted_offroad":
        context["route"]["centerline_xy"] = [[0.0, 0.0], [0.0, 100.0]]
        # This synthetic mismatch tests hard-constraint scoring, not the v4
        # generator contract tying a proposal to its source route.
        batch = TeacherProposalBatch(
            [replace(proposal, source="synthetic_offroad_case")
             for proposal in batch.proposals], batch.timestamp, batch.source)
    scorer = TeacherV4Scorer()
    teacher = {s.proposal_id: s for s in scorer.score(batch, state, context).scores}["nominal"]
    student = {s.proposal_id: s for s in scorer.score(
        batch, state, context, reject_hard_constraints=False).scores}["nominal"]
    assert student.valid and student.hard_rejection_reason is None
    assert math.isfinite(student.total_score)
    assert student.component_scores == teacher.component_scores
    assert student.total_score == teacher.diagnostics["unfiltered_total_score"]
    assert student.diagnostics == teacher.diagnostics
    assert teacher.hard_rejection_reason == failure
    if failure is None:
        assert teacher.total_score == student.total_score
    else:
        assert not teacher.valid and teacher.total_score is None
        assert failure in student.diagnostics["hard_constraint_violations"]
    if failure == "predicted_actor_overlap":
        assert student.component_scores["safety"] == 0.0
        assert student.component_scores["comfort"] > 0
        assert student.total_score > 0  # A collision must not zero every dimension.
        assert student.diagnostics["blocking_actor_id"] == 42
    if failure == "predicted_red_light_crossing":
        assert student.component_scores["compliance"] == 0.0
