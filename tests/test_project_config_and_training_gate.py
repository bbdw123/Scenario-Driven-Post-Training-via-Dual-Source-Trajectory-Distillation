"""Project defaults and real-data training boundaries are explicit."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.onsite_common.configuration.project import ProjectConfig

ROOT = Path(__file__).resolve().parents[1]


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_project_config_selects_explicit_sources_and_defaults():
    config = ProjectConfig.load(ROOT)
    assert config.project_seed == 20260913
    assert config.default_teacher == "teacher_v4_multimodal"
    assert config.default_runner_variant == "optimized_tf32"
    assert config.require_route_xml("b2d").name == "bench2drive220.xml"
    assert config.require_route_xml("a").name == "partA.xml"
    assert len(config.config_records()) == 5
    assert config.require_route_xml("b").name == "partB.xml"


def test_config_directory_rejects_duplicates_and_cross_file_fields(tmp_path):
    import shutil
    import yaml

    config_dir = tmp_path / "configs"
    shutil.copytree(ROOT / "protocol/configs", config_dir)
    teacher_path = config_dir / "teacher.yaml"
    teacher = yaml.safe_load(teacher_path.read_text(encoding="utf-8"))
    assert set(teacher["selection"]) == {"version"}
    teacher["project_seed"] = 20260913
    teacher_path.write_text(yaml.safe_dump(teacher), encoding="utf-8")
    with pytest.raises(ValueError, match="teacher.yaml requires exactly"):
        ProjectConfig.load(ROOT, config_dir)



def test_config_directory_rejects_experiment_specific_yaml(tmp_path):
    import shutil

    config_dir = tmp_path / "configs"
    shutil.copytree(ROOT / "protocol/configs", config_dir)
    (config_dir / "route_6504.yaml").write_text("route_id: 6504\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly"):
        ProjectConfig.load(ROOT, config_dir)


def test_project_config_model_asset_registry_is_explicit():
    config = ProjectConfig.load(ROOT)
    assert config.official_checkpoint("uniad").is_file()
    with pytest.raises(FileNotFoundError, match="vad official checkpoint"):
        config.official_checkpoint("vad")
