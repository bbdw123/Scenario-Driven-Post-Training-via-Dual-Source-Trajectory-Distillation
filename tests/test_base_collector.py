from pathlib import Path
from src.onsite_common.collection.base import BaseCollector, CollectionRequest
from src.onsite_common.configuration.profiles import get_stage_profile

class DummyCollector(BaseCollector):
    def collect(self, request, seed_manifest):
        return {"called": True, "seed": seed_manifest}

def test_dry_run_uses_one_request_contract(tmp_path: Path):
    request = CollectionRequest(root=tmp_path, output_dir=tmp_path / "run",
                                route_id="r1", repeat=2,
                                profile=get_stage_profile("validation"), project_seed=20260913, dry_run=True)
    result = DummyCollector().execute(request)
    assert result.status == "DRY_RUN"
    assert not (tmp_path / "run").exists()
    assert result.to_dict()["planned_seed_manifest"]["route_id"] == "r1"
    assert result.to_dict()["stage"] == "validation"
