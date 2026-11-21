"""A real simulator launch cannot mix loaded code with mid-run edits."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.onsite_common.runtime.closed_loop import _require_clean_git_snapshot


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def test_committed_snapshot_is_required_and_pinned(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "test")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    source = tmp_path / "module.py"
    source.write_text("value = 1\n")
    _git(tmp_path, "add", "module.py")
    _git(tmp_path, "commit", "-q", "-m", "initial")
    first = _require_clean_git_snapshot(tmp_path)
    assert first == _git(tmp_path, "rev-parse", "HEAD")
    source.write_text("value = 2\n")
    with pytest.raises(RuntimeError, match="clean committed"):
        _require_clean_git_snapshot(tmp_path)
    _git(tmp_path, "add", "module.py")
    _git(tmp_path, "commit", "-q", "-m", "changed")
    with pytest.raises(RuntimeError, match="HEAD changed"):
        _require_clean_git_snapshot(tmp_path, expected_commit=first)
