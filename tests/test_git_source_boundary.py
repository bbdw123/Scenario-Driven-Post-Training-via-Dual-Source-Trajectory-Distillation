"""Runtime artifact ignores must never conceal our shared/model source modules."""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_project_python_source_is_visible_to_git() -> None:
    for path in (ROOT / "src").rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--", relative],
            cwd=ROOT, check=False)
        assert result.returncode == 1, f"project source is ignored: {relative}"
