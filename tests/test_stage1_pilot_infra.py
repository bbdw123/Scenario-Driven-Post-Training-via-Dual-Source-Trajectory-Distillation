from pathlib import Path

from src.onsite_common.configuration.profiles import get_stage_profile
from src.onsite_common.configuration.project import ProjectConfig
from src.onsite_uniad.workflows.prepare.preflight import make_seed_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_stage1_configuration_is_split_by_function() -> None:
    project = ProjectConfig.load(ROOT)
    profile = get_stage_profile("stage1", project=project)
    assert len(project.config_records()) == 5
    assert profile.config["training"]["native_config"].endswith("base_e2e_b2d.py")
    assert profile.config["data"]["source"] == "b"
    assert profile.config["training"]["trainable_prefix"] == "planning_head.reg_branch"
    assert profile.config["imitation"]["epochs"] > 0
    assert profile.config["preference"]["epochs"] > 0
    assert project.collection_storage["min_free_bytes"] == 10737418240


def test_seed_shared_across_modes_without_stage_duplication() -> None:
    project = ProjectConfig.load(ROOT)
    first = make_seed_manifest(project, "r1", 0)
    second = make_seed_manifest(project, "r1", 0)
    for key in (
        "environment_seed", "scenario_seed", "traffic_manager_seed",
        "weather_randomization_seed",
    ):
        assert first[key] == second[key]
    for name in ("collection", "teacher", "training", "evaluation"):
        assert "project_seed" not in project.raw_configs[name]
