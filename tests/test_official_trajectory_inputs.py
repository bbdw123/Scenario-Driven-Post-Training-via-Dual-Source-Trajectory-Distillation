"""Exercise the unchanged official CSV writer and byte-exact scoring input staging."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.onsite_common.evaluation.official_inputs import stage_official_inputs

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "third_party/official_trajectory/competition_20260915/official_uniad_trajectory_export.py"


def test_official_csv_writer_records_world_snapshot_without_changing_control(monkeypatch, tmp_path):
    class BaseAgent:
        def setup(self, config):
            self.hero_actor = SimpleNamespace(id=1)
        def run_step(self, data, timestamp):
            return SimpleNamespace(steer=0.1, throttle=0.2, brake=0.0)
        def destroy(self):
            self.destroyed = True

    class Actor:
        def __init__(self, actor_id, role):
            self.id = actor_id
            self.type_id = "vehicle.test"
            self.attributes = {"role_name": role}
        def get_transform(self):
            return SimpleNamespace(location=SimpleNamespace(x=float(self.id), y=2, z=0),
                                   rotation=SimpleNamespace(roll=0, pitch=0, yaw=10))
        def get_velocity(self):
            return SimpleNamespace(x=1, y=0, z=0)

    class Actors(list):
        def filter(self, pattern):
            assert pattern == "vehicle.*"
            return self

    world = SimpleNamespace(get_snapshot=lambda: SimpleNamespace(
        frame=1240, timestamp=SimpleNamespace(elapsed_seconds=62.0)),
        get_actors=lambda: Actors((Actor(1, "hero"), Actor(2, "background"))))
    provider = types.ModuleType("srunner.scenariomanager.carla_data_provider")
    provider.CarlaDataProvider = SimpleNamespace(get_world=lambda: world)
    for name in ("srunner", "srunner.scenariomanager"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    base = types.ModuleType("uniad_b2d_agent")
    base.UniadAgent = BaseAgent
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setenv("TRAJECTORY_OUTPUT_DIR", str(tmp_path))
    loader = importlib.util.spec_from_file_location("official_writer_smoke", OFFICIAL)
    assert loader and loader.loader
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    agent = module.UniadTrajectoryAgent()
    agent.setup("config+checkpoint+route6504")
    control = agent.run_step({}, 62.0)
    assert (control.steer, control.throttle, control.brake) == (0.1, 0.2, 0.0)
    agent.destroy()
    assert agent.destroyed
    scenario = tmp_path / "route6504"
    with (scenario / "ego.csv").open(newline="") as stream:
        ego = list(csv.DictReader(stream))
    with (scenario / "background.csv").open(newline="") as stream:
        background = list(csv.DictReader(stream))
    assert len(ego) == len(background) == 1
    assert (ego[0]["frame"], ego[0]["time"], ego[0]["actor_id"]) == ("1240", "62.000", "1")
    assert (ego[0]["steer"], ego[0]["throttle"], ego[0]["brake"]) == ("0.100000", "0.200000", "0.000000")
    assert (background[0]["frame"], background[0]["actor_id"]) == ("1240", "2")


def test_scoring_inputs_copy_original_json_and_selected_map_bytes(tmp_path):
    content = tmp_path / "third_party/runtime/carla/source/CARLA_0.9.15/Unreal/CarlaUE4/Content"
    map_file = content / "Carla/Maps/OpenDrive/Town05.xodr"
    map_file.parent.mkdir(parents=True)
    map_file.write_bytes(b"<OpenDRIVE>exact installed map</OpenDRIVE>")
    result_dir = tmp_path / "experiments/example/results"
    scenario = result_dir / "official_trajectory/route6504_rep0_Town05"
    scenario.mkdir(parents=True)
    (scenario / "ego.csv").write_text("frame,time\n1,0.05\n2,0.10\n")
    (scenario / "background.csv").write_text("frame,time\n1,0.05\n")
    labels = ["Avg. route completion", "Collisions with pedestrians",
              "Collisions with vehicles", "Collisions with layout", "Red lights infractions"]
    original = json.dumps({"labels": labels, "values": ["100", "0", "0", "0", "0"]}).encode()
    (result_dir / "result.json").write_bytes(original)
    result = stage_official_inputs(tmp_path, result_dir, "6504", "Town05",
                                   "/Game/Carla/Maps/Town05", None, "uniad")
    assert result["map_identity_source"] == "installed_selected_carla_map"
    assert (scenario / "eval_uniad_route6504.json").read_bytes() == original
    assert (scenario / "Town05.xodr").read_bytes() == map_file.read_bytes()
    assert stage_official_inputs(tmp_path, result_dir, "6504", "Town05",
                                 "/Game/Carla/Maps/Town05", None, "uniad") == result
    with pytest.raises(ValueError, match="different bytes"):
        (result_dir / "result.json").write_bytes(json.dumps({"labels": labels, "values": ["99", "0", "0", "0", "0"]}).encode())
        stage_official_inputs(tmp_path, result_dir, "6504", "Town05",
                              "/Game/Carla/Maps/Town05", None, "uniad")


def test_teacher_inputs_use_teacher_eval_sidecar_name(tmp_path):
    content = tmp_path / "third_party/runtime/carla/source/CARLA_0.9.15/Unreal/CarlaUE4/Content"
    map_file = content / "Carla/Maps/OpenDrive/Town05.xodr"
    map_file.parent.mkdir(parents=True)
    map_file.write_bytes(b"<OpenDRIVE>map</OpenDRIVE>")
    results = tmp_path / "experiments/example/results"
    scenario = results / "official_trajectory/route6504_rep0_Town05"
    scenario.mkdir(parents=True)
    (scenario / "ego.csv").write_text("frame,time\n1,0.05\n2,0.10\n")
    (scenario / "background.csv").write_text("frame,time\n1,0.05\n")
    leaderboard = json.dumps({"labels": [
        "Avg. route completion", "Collisions with pedestrians",
        "Collisions with vehicles", "Collisions with layout", "Red lights infractions"],
        "values": ["100", "0", "0", "0", "0"]}).encode()
    (results / "result.json").write_bytes(leaderboard)
    result = stage_official_inputs(tmp_path, results, "6504", "Town05",
                                   "/Game/Carla/Maps/Town05", None, "teacher")
    assert result["control_authority"] == "teacher"
    assert (scenario / "eval_teacher_route6504.json").read_bytes() == leaderboard
    assert not (scenario / "eval_uniad_route6504.json").exists()


def test_official_teacher_bridge_only_exposes_hero_actor(monkeypatch):
    fake_module = types.ModuleType("src.onsite_uniad.collection.teacher_agent")
    class TeacherBase:
        def __init__(self):
            self.hero_actor = SimpleNamespace(id=99)
    fake_module.OfficialTeacherV4Agent = TeacherBase
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    bridge = ROOT / "src/onsite_uniad/collection/official_bridge/uniad_b2d_agent.py"
    loader = importlib.util.spec_from_file_location("teacher_writer_bridge_smoke", bridge)
    assert loader and loader.loader
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    assert module.UniadAgent is TeacherBase
    agent = module.UniadAgent()
    assert agent.hero_actor.id == 99


def test_worker_teacher_binding_uses_the_selected_version_registration():
    from src.onsite_common.teacher.versions import get_teacher_version
    registered = get_teacher_version()
    bridge = Path(registered.control_agent_relative).parent / "official_bridge"
    worker = (ROOT / "src/onsite_uniad/runtime/worker/closed_loop.sh").read_text(encoding="utf-8")
    assert 'OFFICIAL_TEACHER_BRIDGE="$ROOT/{}"'.format(bridge) in worker
    assert 'export PYTHONPATH="$ROOT/{}:'.format(bridge) in worker
    assert "resolve_teacher_controller" not in worker


def test_official_score_map_input_resolves_new_scene_batch_asset(tmp_path: Path):
    from src.onsite_common.data_contract.raw.map_assets import store_opendrive
    from src.onsite_common.evaluation.official_inputs import _episode_xodr
    from src.onsite_common.experiments.identity import RunIdentity

    raw_root = tmp_path / "data/raw/posttraining_v1/batches/stage1/b2d/pilot_scene"
    reference = dict(store_opendrive(raw_root, "<OpenDRIVE>official raw map</OpenDRIVE>"))
    reference["map_name"] = "/Game/Carla/Maps/Town05"
    identity = RunIdentity(stage="stage1", source="b2d", scene="b2d_uniad_6504_Junction",
                           timestamp="20260916T090000Z", model="uniad", purpose="collect",
                           repeat=0, experiment_id="e4", batch_id="pilot_scene")
    episode = raw_root / identity.scene / "episodes/e4"
    episode.mkdir(parents=True)
    (episode / "episode.json").write_text(json.dumps({
        "identity": {"episode_id": "e4"},
        "run_identity": identity.__dict__,
        "runtime": {"map_version": "Town05", "map_reference": reference},
    }))
    source = _episode_xodr(tmp_path, episode, "Town05")
    assert source == raw_root / reference["opendrive_asset"]
    assert source.read_bytes() == b"<OpenDRIVE>official raw map</OpenDRIVE>"
    wrong = raw_root / "another_scene" / reference["opendrive_asset"]
    wrong.parent.mkdir(parents=True)
    wrong.write_bytes(source.read_bytes())
    (episode / "episode.json").write_text(json.dumps({
        "identity": {"episode_id": "e4"},
        "run_identity": {**identity.__dict__, "scene": "another_scene"},
        "runtime": {"map_version": "Town05", "map_reference": reference},
    }))
    with pytest.raises(ValueError, match="recorded batch and scene"):
        _episode_xodr(tmp_path, episode, "Town05")
