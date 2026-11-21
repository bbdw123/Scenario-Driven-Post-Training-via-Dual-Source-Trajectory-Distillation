from copy import deepcopy
from pathlib import Path

import pytest

from src.onsite_common.configuration import ProjectConfig
from src.onsite_common.configuration.training import TrainingConfig

ROOT = Path(__file__).resolve().parents[1]


def test_single_bundle_cached_scope():
    project = ProjectConfig.load(ROOT)
    assert len(project.config_records()) == 5
    assert project.training.source_path == ROOT / "protocol/configs/training.yaml"
    assert project.training.models["uniad"]["trainable_prefix"] == "planning_head.reg_branch"
    assert project.training.data["source"] == "b"


def test_rejects_removed_training_policy():
    project = ProjectConfig.load(ROOT)
    raw = deepcopy(project.training_config)
    raw["replay"] = {}
    with pytest.raises(ValueError, match="requires exactly"):
        TrainingConfig.from_mapping(raw, project.training.source_path)


def test_m0_anchor_weight_is_finite_and_nonnegative():
    project = ProjectConfig.load(ROOT)
    raw = deepcopy(project.training_config)
    raw["optimizer"]["m0_anchor_weight"] = -0.1
    with pytest.raises(ValueError, match="m0_anchor_weight must be finite and nonnegative"):
        TrainingConfig.from_mapping(raw, project.training.source_path)


@pytest.mark.parametrize("field,value", [("epochs", 0), ("epochs", 1.5), ("learning_rate", float("nan"))])
def test_invalid_optimizer_schedule(field, value):
    project = ProjectConfig.load(ROOT)
    raw = deepcopy(project.training_config)
    raw["imitation"][field] = value
    with pytest.raises(ValueError, match="positive"):
        TrainingConfig.from_mapping(raw, project.training.source_path)
