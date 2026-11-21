import subprocess
from pathlib import Path

from src.onsite_common.cli import COMMANDS


ROOT = Path(__file__).resolve().parents[1]


def test_scripts_directory_contains_only_shell_entrypoints():
    scripts = ROOT / "scripts"
    python_files = [p for p in scripts.rglob("*.py") if "__pycache__" not in p.parts]
    assert python_files == []
    shell_files = [p for p in scripts.rglob("*.sh")]
    assert shell_files
    assert all(p.suffix == ".sh" for p in shell_files)


def test_command_registry_points_into_src():
    assert {"closed-loop", "posttraining", "derive", "teacher-version"} <= set(COMMANDS)
    assert "train" not in COMMANDS
    assert COMMANDS["posttraining"] == "src.onsite_uniad.training.posttraining_v1"
    assert all(module.startswith("src.") for module in COMMANDS.values())


def test_runtime_entrypoints_are_unique():
    required = {"onsite.sh", "carla_runtime.sh"}
    assert {p.name for p in (ROOT / "scripts").iterdir()} >= required
    assert (ROOT / "src/onsite_uniad/runtime/worker/closed_loop.sh").is_file()
    assert (ROOT / "src/onsite_uniad/workflows/stage1/collection/collect.sh").is_file()


def test_train_is_not_a_second_public_posttraining_command():
    process = subprocess.run(
        [str(ROOT / "scripts/onsite.sh"), "train", "--help"],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert process.returncode == 2
    assert "unknown command: train" in process.stderr


def test_scripts_tree_has_no_model_specific_shells():
    scripts = ROOT / "scripts"
    assert not (scripts / "workflows/uniad").exists()
    assert not (scripts / "workflows/vad").exists()
    assert all("uniad" not in path.parts and "vad" not in path.parts
               for path in scripts.rglob("*.sh"))
