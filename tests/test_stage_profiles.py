from pathlib import Path

import pytest

from src.onsite_common.configuration.profiles import get_stage_profile
from src.onsite_common.configuration.project import ProjectConfig

ROOT = Path(__file__).resolve().parents[1]


def test_profiles_resolve_each_function_from_one_canonical_bundle() -> None:
    project = ProjectConfig.load(ROOT)
    validation = get_stage_profile("validation", project=project)
    stage1 = get_stage_profile("stage1", project=project)
    assert validation.strategy_profiles == ("default",)
    assert stage1.strategy_profiles == ("default",)
    assert validation.teacher_generator == stage1.teacher_generator
    assert stage1.required_capabilities == (
        "rgb", "ego_state", "actor_state", "traffic_control", "route_geometry",
        "teacher_shadow_control", "world_observer_index")
    assert set(stage1.config_paths) == {
        "project", "collection", "teacher", "training", "evaluation"}
    assert all(len(value) == 64 for value in stage1.config_sha256.values())


def test_unknown_profile_fails_closed() -> None:
    with pytest.raises(ValueError, match="unknown stage profile"):
        get_stage_profile("experimental", root=ROOT)
