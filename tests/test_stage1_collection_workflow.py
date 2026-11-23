"""Shared collection entry and UniAD profile contract, without starting CARLA."""
import json
import subprocess
from pathlib import Path

import pytest

from src.onsite_common.cli import COMMANDS
from src.onsite_common.runtime import closed_loop_series as series
from src.onsite_common.runtime.series_dashboard import _collection_dispatch

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "scripts/workflows/collection/collect.sh"
UNIAD = ROOT / "src/onsite_uniad/workflows/stage1/collection/collect.sh"
VAD = ROOT / "src/onsite_vad/workflows/stage1/collection/collect.sh"


def _preview(script, *options):
    proc = subprocess.run(["bash", str(script), *options, "--dry-run"],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)["request"]


def test_shared_entry_requires_model_stage_source_and_drive_mode():
    for missing in ("--model", "--stage", "--source", "--drive-mode"):
        options = ["--model", "uniad", "--stage", "stage1", "--source", "b2d",
                   "--drive-mode", "shadow"]
        index = options.index(missing)
        del options[index:index + 2]
        proc = subprocess.run(["bash", str(SHARED), *options, "--dry-run"],
                              cwd=ROOT, capture_output=True, text=True)
        assert proc.returncode != 0
        assert missing in proc.stderr
    assert "stage1-collect" not in COMMANDS


def test_model_provider_is_typed_and_vad_uses_its_own_series():
    with pytest.raises(ValueError, match="exactly one --model"):
        _collection_dispatch(["--model", "uniad", "--model", "vad",
                              "--stage", "stage1", "--source", "b2d",
                              "--drive-mode", "shadow"])
    model, forwarded = _collection_dispatch([
        "--model", "vad", "--stage", "stage1", "--source", "b",
        "--drive-mode", "shadow"])
    assert model == "vad"
    assert forwarded == ["--stage", "stage1", "--source", "b",
                         "--drive-mode", "shadow"]


def test_vad_profile_defaults_to_b_takeover_collection():
    request = _preview(VAD, "--route-id", "6601", "--route-id", "6605")
    assert (request["model"], request["stage"], request["source"],
            request["drive_mode"]) == ("vad", "stage1", "b", "shadow")
    assert request["takeover_mode"] == "teacher_2s"
    assert request["collect_data"] is True
    assert request["workers"] == 2
    assert [route["route_id"] for route in request["routes"]] == ["6601", "6605"]
    proc = subprocess.run(["bash", str(VAD), "--route-id", "6601",
                           "--model", "uniad", "--dry-run"],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "exactly one --model" in proc.stderr


def test_uniad_profile_defaults_to_b_takeover_collection():
    request = _preview(UNIAD, "--route-id", "6601", "--route-id", "6605")
    assert (request["stage"], request["source"], request["drive_mode"]) == (
        "stage1", "b", "shadow")
    assert request["route_pool"] == "uniad_27_train"
    assert [route["route_id"] for route in request["routes"]] == ["6601", "6605"]
    assert request["takeover_mode"] == "teacher_2s"
    assert request["collect_data"] is True
    assert request["workers"] == 2
    assert len(request["worker_tuples"]) == 2


@pytest.mark.parametrize("mode", ("uniad", "teacher"))
def test_pure_modes_default_to_evaluation_only(mode):
    request = _preview(UNIAD, "--drive-mode", mode, "--takeover-mode", "off",
                       "--route-id", "6601")
    assert request["drive_mode"] == mode
    assert request["collect_data"] is False
    assert request["workers"] == 2


def test_shared_entry_accepts_a_source_without_uniad_pool_defaults():
    request = _preview(SHARED, "--model", "uniad", "--stage", "validation",
                       "--source", "a", "--route-id", "6502", "--drive-mode", "uniad")
    assert request["source"] == "a"
    assert [route["route_id"] for route in request["routes"]] == ["6502"]
    assert request["collect_data"] is False


def test_capture_is_explicitly_switchable_and_route_subset_forwarded():
    request = _preview(UNIAD, "--no-collect-data", "--takeover-mode", "off",
                       "--route-id", "6601",
                       "--variant", "optimized_tf32")
    assert request["collect_data"] is False
    assert [route["route_id"] for route in request["routes"]] == ["6601"]


def test_uniad_profile_worker_count_is_overridable_without_a_new_script():
    request = _preview(UNIAD, "--workers", "1", "--route-id", "6601")
    assert request["workers"] == 1
    assert len(request["worker_tuples"]) == 1


def test_uniad_profile_accepts_positional_batch_id_for_resume():
    batch_id = "b-round-01-resume"
    proc = subprocess.run(
        ["bash", str(UNIAD), batch_id, "--resume", "--route-id", "6601", "--dry-run"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    envelope = json.loads(proc.stdout)
    request = envelope["request"]
    assert envelope["series_id"] == batch_id
    assert request["stage"] == "stage1"
    assert request["source"] == "b"
    assert request["drive_mode"] == "shadow"
    assert request["takeover_mode"] == "teacher_2s"
    assert request["route_pool"] == "uniad_27_train"


def test_uniad_profile_exposes_one_line_safe_stop():
    stop = ROOT / "src/onsite_uniad/workflows/stage1/collection/stop.sh"
    common = ROOT / "scripts/workflows/collection/stop.sh"
    assert stop.is_file() and common.is_file()
    assert "scripts/workflows/collection/stop.sh" in stop.read_text(encoding="utf-8")
    assert "series-stop" in common.read_text(encoding="utf-8")


def test_standalone_teacher_raw_and_original_shadow_rejected_before_carla(tmp_path, monkeypatch):
    config = type("Config", (), {})()
    config.require_route_xml = lambda source: Path("unused.xml")
    monkeypatch.setattr(series, "_route", lambda *args: {"route_id": "1711", "town": "Town12",
                                                      "scenario_families": ["HighwayExit"]})
    parser = series.build_parser()
    def parse(*tokens):
        return parser.parse_args(["--stage", "stage1", "--source", "b2d",
                                  "--route-pool", "uniad_27_train", *tokens])
    with pytest.raises(ValueError, match="validated raw episode collector"):
        series._request(parse("--route-id", "1711", "--drive-mode", "teacher",
                              "--collect-data", "--root", str(tmp_path)), tmp_path, config)
    with pytest.raises(ValueError, match="no Teacher shadow or raw sensor adapter"):
        series._request(parse("--route-id", "1711", "--variant", "original_fp32",
                              "--root", str(tmp_path)), tmp_path, config)


def test_stage_profile_requires_registered_model_before_dispatch():
    stage = ROOT / "scripts/stage.sh"
    for tokens, expected in [
        (["stage1", "train", "--mode", "default"], "--model"),
        (["stage1", "train", "--model", "vad"], "VAD"),
        (["stage1", "train", "--model", "uniad", "--model", "vad"], "exactly one"),
    ]:
        proc = subprocess.run(["bash", str(stage), *tokens], cwd=ROOT,
                              capture_output=True, text=True)
        assert proc.returncode != 0
        assert expected in proc.stderr


def test_vad_route_prior_does_not_impersonate_vad_controller():
    request = _preview(UNIAD, "--source", "b2d", "--takeover-mode", "off",
                       "--route-pool", "vad_failure_prior", "--drive-mode", "uniad",
                       "--no-collect-data", "--max-routes", "1")
    assert request["route_pool_model"] == "vad"
    assert request["collect_data"] is False
    assert series._scene_component(request["routes"][0], request).startswith("b2d_uniad_")
