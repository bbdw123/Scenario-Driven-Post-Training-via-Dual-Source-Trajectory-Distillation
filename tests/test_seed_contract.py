"""One seed manifest must drive every process-local and CARLA seed channel."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from src.onsite_common.experiments.seeds import (
    build_seed_manifest,
    project_seed_from_config,
    read_seed_manifest,
    write_seed_manifest, require_interpreter_hash_seed,
    verify_teacher_seed_application,
    verify_process_seed_application,
)

ROOT = Path(__file__).resolve().parents[1]


def test_project_seed_and_route_are_single_source(tmp_path: Path) -> None:
    config = {"seed": {"project_seed": 17}}
    seed = build_seed_manifest(
        project_seed_from_config(config), "6502", 1, config=config)
    out = tmp_path / "seed_manifest.json"
    write_seed_manifest(out, seed)
    write_seed_manifest(out, seed)
    assert read_seed_manifest(out, route_id="6502", repeat=1) == seed
    with pytest.raises(ValueError, match="differs"):
        project_seed_from_config(config, 18)
    with pytest.raises(ValueError, match="required"):
        project_seed_from_config({})
    with pytest.raises(ValueError, match="route mismatch"):
        read_seed_manifest(out, route_id="6501")
    with pytest.raises(FileExistsError, match="different"):
        write_seed_manifest(out, build_seed_manifest(17, "6502", 2, config=config))


def test_seeded_entrypoint_records_applied_channels(tmp_path: Path) -> None:
    manifest = build_seed_manifest(23, "r1", 0)
    seed_path = write_seed_manifest(tmp_path / "seed_manifest.json", manifest)
    applied = tmp_path / "applied.json"
    args_out = tmp_path / "args.json"
    script = tmp_path / "target.py"
    script.write_text(
        "import json,sys\n"
        "open(sys.argv[1], 'w').write(json.dumps(sys.argv[2:]))\n",
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONHASHSEED=str(manifest["environment_seed"]),
               PYTHONPATH=str(ROOT))
    subprocess.run([
        str(ROOT / "env/uniad-py38/bin/python"), "-m",
        "src.onsite_common.runtime.seeded_entrypoint",
        "--manifest", str(seed_path), "--applied-output", str(applied),
        "--script", str(script), "--", str(args_out), "--sample=1",
    ], cwd=str(ROOT), env=env, check=True, capture_output=True, text=True)
    evidence = json.loads(applied.read_text(encoding="utf-8"))
    assert evidence["process_rng"]["python_random"] == manifest["scenario_seed"]
    assert evidence["process_rng"]["numpy"] == manifest["numpy_seed"]
    assert evidence["process_rng"]["torch"] == manifest["torch_seed"]
    assert evidence["traffic_manager_seed"] == manifest["traffic_manager_seed"]
    assert evidence["weather_randomization_seed_application"] == "not_applied_fixed_route_xml_weather"
    assert verify_process_seed_application(seed_path, applied, execution="closed_loop") == evidence
    assert set(evidence["torch_determinism"]) == {
        "deterministic_algorithms", "cudnn_deterministic", "cudnn_benchmark",
        "cudnn_allow_tf32", "cuda_matmul_allow_tf32",
    }
    assert json.loads(args_out.read_text(encoding="utf-8")) == ["--sample=1"]


def test_hash_seed_reexec_uses_global_manifest_before_training(
        monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = build_seed_manifest(29, "6504")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    observed = {}

    def fake_exec(program, command, environment):
        observed.update(program=program, command=command, environment=environment)
        raise SystemExit(41)

    monkeypatch.setattr("src.onsite_common.experiments.seeds.os.execvpe", fake_exec)
    with pytest.raises(SystemExit) as exc:
        require_interpreter_hash_seed(manifest, ["python", "-m", "src.onsite_common.cli", "posttraining"])
    assert exc.value.code == 41
    assert observed["environment"]["PYTHONHASHSEED"] == str(manifest["environment_seed"])
    assert observed["command"][-1] == "posttraining"
    monkeypatch.setenv("PYTHONHASHSEED", str(manifest["environment_seed"]))
    require_interpreter_hash_seed(manifest, ["python", "posttraining"])


def test_teacher_private_seed_application_must_match_manifest(tmp_path: Path) -> None:
    manifest = build_seed_manifest(31, "6502")
    seed_path = write_seed_manifest(tmp_path / "seed_manifest.json", manifest)
    application = tmp_path / "teacher_seed_application.json"
    with pytest.raises(FileNotFoundError, match="record missing"):
        verify_teacher_seed_application(seed_path, application)
    import hashlib
    payload = {
        "schema_version": "teacher_seed_application_v1",
        "seed_manifest_sha256": hashlib.sha256(seed_path.read_bytes()).hexdigest(),
        "teacher_seed": manifest["teacher_candidate_seed"],
        "rng_scope": "private_numpy_random_state",
    }
    application.write_text(json.dumps(payload))
    assert verify_teacher_seed_application(seed_path, application) == payload
    payload["teacher_seed"] += 1
    application.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="differs"):
        verify_teacher_seed_application(seed_path, application)


def test_process_seed_application_rejects_tampered_rng_and_carla_claim(
        tmp_path: Path) -> None:
    manifest = build_seed_manifest(43, "6502")
    seed_path = write_seed_manifest(tmp_path / "seed_manifest.json", manifest)
    applied = tmp_path / "applied.json"
    valid = {
        "schema_version": "applied_seeds_v1",
        "seed_manifest": str(seed_path.resolve()),
        "python_hash_seed": manifest["environment_seed"],
        "process_rng": {
            "python_random": manifest["scenario_seed"],
            "numpy": manifest["numpy_seed"],
            "torch": manifest["torch_seed"],
        },
        "torch_determinism": {"deterministic_algorithms": False},
        "traffic_manager_seed": manifest["traffic_manager_seed"],
        "traffic_manager_application": "passed_to_official_leaderboard_cli",
        "weather_randomization_seed_application": "not_applied_fixed_route_xml_weather",
    }
    applied.write_text(json.dumps(valid), encoding="utf-8")
    assert verify_process_seed_application(seed_path, applied, execution="closed_loop") == valid
    for alteration, error in (
        ({"python_hash_seed": 0}, "differs"),
        ({"process_rng": {**valid["process_rng"], "torch": -1}}, "differs"),
        ({"traffic_manager_seed": -1}, "CARLA seed"),
        ({"weather_randomization_seed_application": "applied"}, "CARLA seed"),
    ):
        applied.write_text(json.dumps({**valid, **alteration}), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            verify_process_seed_application(seed_path, applied, execution="closed_loop")
    applied.unlink()
    with pytest.raises(FileNotFoundError, match="record missing"):
        verify_process_seed_application(seed_path, applied, execution="closed_loop")


def test_training_seed_application_cannot_claim_carla(tmp_path: Path) -> None:
    manifest = build_seed_manifest(47, "6504")
    seed_path = write_seed_manifest(tmp_path / "seed_manifest.json", manifest)
    applied = tmp_path / "applied.json"
    payload = {
        "schema_version": "applied_seeds_v1",
        "seed_manifest": str(seed_path.resolve()),
        "python_hash_seed": manifest["environment_seed"],
        "process_rng": {"python_random": manifest["scenario_seed"],
                        "numpy": manifest["numpy_seed"], "torch": manifest["torch_seed"]},
        "torch_determinism": {"deterministic_algorithms": False},
        "traffic_manager_application": "not_applicable_training",
    }
    applied.write_text(json.dumps(payload), encoding="utf-8")
    assert verify_process_seed_application(seed_path, applied, execution="training") == payload
    payload["traffic_manager_application"] = "passed_to_official_leaderboard_cli"
    applied.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="incorrectly claims"):
        verify_process_seed_application(seed_path, applied, execution="training")
    with pytest.raises(ValueError, match="unknown seed application execution"):
        verify_process_seed_application(seed_path, applied, execution="unknown")


def test_global_seed_rejects_ambiguous_or_invalid_streams() -> None:
    for value in (True, -1, 2 ** 32, "17"):
        with pytest.raises(ValueError, match="uint32"):
            project_seed_from_config({"seed": {"project_seed": value}})
    with pytest.raises(ValueError, match="differs from config"):
        build_seed_manifest(17, "6502", config={"seed": {"project_seed": 18}})
    with pytest.raises(ValueError, match="invalid numpy_seed"):
        build_seed_manifest(17, "6502", config={
            "seed": {"project_seed": 17, "numpy_seed": True}})
