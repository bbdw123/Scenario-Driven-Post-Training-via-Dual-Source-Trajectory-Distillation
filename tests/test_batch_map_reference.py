"""A batched raw episode uses the exact CARLA map bytes observed at runtime."""
from pathlib import Path

from src.onsite_common.data_contract.raw.map_assets import (
    clone_opendrive_reference, store_opendrive, validate_opendrive_reference,
)


def test_batch_map_reference_is_content_addressed_hardlink(tmp_path: Path):
    raw = tmp_path / "data/raw/posttraining_v1"
    batch = raw / "batches/stage1/b2d/pilot_a"
    reference = store_opendrive(raw, "<OpenDRIVE><road id='1'/></OpenDRIVE>")
    source = validate_opendrive_reference(raw, reference)
    target = clone_opendrive_reference(raw, batch, reference)
    assert target.is_file() and not target.is_symlink()
    assert target.stat().st_ino == source.stat().st_ino
    assert clone_opendrive_reference(raw, batch, reference) == target
