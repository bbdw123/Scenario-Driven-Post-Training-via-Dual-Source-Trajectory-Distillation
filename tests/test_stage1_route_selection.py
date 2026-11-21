"""Published 27-family selection must honor the frozen 3/1/1 route split."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.onsite_common.routes.stage1_selection import load
from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_common.runtime import closed_loop_series as series


ROOT = Path(__file__).resolve().parents[1]


def test_uniad_tier_a_is_exactly_27_families_and_81_train_routes():
    fixed = load(ROOT)
    assert fixed["family_count"] == len(fixed["families"]) == 27
    assert {role: len(rows) for role, rows in fixed["roles"].items()} == {
        "train_seed": 81, "iterative_validation": 27, "frozen_holdout": 27}
    training = {row["route_id"] for row in fixed["roles"]["train_seed"]}
    holdout = {row["route_id"] for row in fixed["roles"]["frozen_holdout"]}
    validation = {row["route_id"] for row in fixed["roles"]["iterative_validation"]}
    assert training.isdisjoint(holdout | validation)
    assert len(training | validation | holdout) == 135
    assert all(not source.startswith("data/external/")
               for source in fixed["source_sha256"])


def test_stage1_shadow_explicit_holdout_route_is_rejected_before_carla():
    fixed = load(ROOT)
    holdout = fixed["roles"]["frozen_holdout"][0]["route_id"]
    args = SimpleNamespace(
        routes=[holdout], stage="stage1", source="b2d", route_pool="uniad_27_train", drive_mode="shadow",
        max_routes=None, skip_route_ids=None, completed_series_id=None,
        repeat=0, infra_retries=1, variant=None,
        checkpoint=None, candidate_record=None, collect_data=None,
        port=None, tm_port=None, carla_gpu=None, model_gpu=None, timeout=None,
        episode_role="evaluation", teacher_version=None, takeover_mode="off",
        require_training_ready=False,
    )
    with pytest.raises(ValueError, match="train_seed-only"):
        series._request(args, ROOT, ProjectConfig.load(ROOT))


def test_default_pilot_is_first_two_train_routes_from_external_prior():
    fixed = load(ROOT)
    args = SimpleNamespace(
        routes=None, stage="stage1", source="b2d", route_pool="uniad_27_train", drive_mode="shadow",
        max_routes=2, skip_route_ids=None, completed_series_id=None,
        repeat=0, infra_retries=1, variant="optimized_tf32",
        blocked_game_seconds=None,
        checkpoint=None, candidate_record=None, collect_data=None,
        port=None, tm_port=None, carla_gpu=None, model_gpu=None, timeout=None,
        episode_role="evaluation", teacher_version=None, takeover_mode="off",
        require_training_ready=False,
    )
    request = series._request(args, ROOT, ProjectConfig.load(ROOT))
    assert [route["route_id"] for route in request["routes"]] == [
        row["route_id"] for row in fixed["roles"]["train_seed"][:2]]
    assert request["checkpoint_sha256"] is not None
    assert request["route_selection"] == "uniad_27_train_train_seed"
