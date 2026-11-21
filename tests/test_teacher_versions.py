"""The active Teacher pins one complete backend."""
from pathlib import Path

import pytest

from src.onsite_common.teacher.versions import (
    ROOT, V4_AGENT_SHA256, _sha256, get_teacher_version, resolve_teacher,
)
from src.onsite_common.teacher.v4.control_backend.scenario_bridge import verify_sources


def test_teacher_source_is_exact_and_additive_scenarios_are_pinned() -> None:
    agent = ROOT / "third_party/reference/teacher_v4_multimodal/teacher_v4_planner.py"
    assert _sha256(agent) == V4_AGENT_SHA256
    assert len(verify_sources(ROOT)) == 5


def test_teacher_version_fails_closed_without_upstream(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_teacher(root=tmp_path)
    with pytest.raises(ValueError, match="unknown Teacher version"):
        resolve_teacher("competition_v1", root=tmp_path)


def test_each_version_binds_only_its_own_control_and_proxy() -> None:
    registration = get_teacher_version()
    spec = resolve_teacher()
    assert spec.version == registration.version == "teacher_v4_multimodal"
    assert spec.control_backend_version == spec.version
    assert ".teacher.v4." in spec.shadow_adapter_entrypoint
    assert spec.control_agent_path.is_file() and spec.shadow_agent_path.is_file()
    assert spec.scenario_bridge_entrypoint.endswith(":install")
    assert spec.create_generator().name == spec.version
    scorer = spec.create_scorer()
    assert scorer.namespace == spec.scorer_namespace == "teacher_candidate_proxy_v4"
    assert scorer.version == spec.scorer_version == "4"


def test_v4_replaces_the_previous_controller_in_place():
    from src.onsite_common.teacher.versions import V4_AGENT_SHA256
    spec = resolve_teacher("teacher_v4_multimodal")
    assert _sha256(spec.agent_path) == V4_AGENT_SHA256
    assert spec.agent_config == "teacher_v4_multimodal"
    assert spec.environment == {}
    assert spec.control_agent_path == ROOT / "src/onsite_uniad/collection/teacher_agent.py"
    bundle = spec.agent_path.parent
    for obsolete in ("pdm_lite_b2d_comfort_agent.py", "comfort_v1.json",
                     "test_comfort_v1_agent.py", "SHA256SUMS.txt"):
        assert not (bundle / obsolete).exists()
    text = spec.agent_path.read_text()
    assert "_apply_control_profile" not in text
    assert "control.throttle" not in text
    assert not (ROOT / "src/onsite_common/teacher/v4/control_backend/official_agent.py").exists()
