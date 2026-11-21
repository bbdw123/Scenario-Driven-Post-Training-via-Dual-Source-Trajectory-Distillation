"""The native interface gate uses a stable project fixture, not runtime tmp."""
from pathlib import Path

import pytest

from src.onsite_uniad.workflows.prepare.native_loader import fixture_paths


def test_native_fixture_paths_are_explicit_and_complete(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="native fixture data_root"):
        fixture_paths(tmp_path)
    fixture = tmp_path / "data/fixtures/native_safe"
    (fixture / "data").mkdir(parents=True)
    (fixture / "infos").mkdir()
    for name in ("b2d_infos_repair_tiny.pkl", "b2d_map_infos.pkl"):
        (fixture / "infos" / name).write_bytes(b"fixture")
    paths = fixture_paths(tmp_path)
    assert paths["data_root"] == fixture / "data"
    assert paths["annotation"] == fixture / "infos/b2d_infos_repair_tiny.pkl"
