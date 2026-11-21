from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_stage1_steps_are_grouped_by_workflow_phase():
    workflows = ROOT / "src" / "onsite_uniad" / "workflows"
    assert (workflows / "prepare").is_dir()
    assert (workflows / "stage1").is_dir()
    assert [path for path in workflows.glob("*.py") if path.name != "__init__.py"] == []
    assert list((workflows / "prepare").glob("*.py"))
    assert list((workflows / "stage1").glob("*.py"))


def test_daily_scripts_surface_contains_no_python_implementation():
    scripts = ROOT / "scripts"
    assert not list(scripts.rglob("*.py"))


def test_raw_contract_and_collector_have_no_uniad_native_imports():
    for directory in (ROOT / "src/onsite_common/collection",
                      ROOT / "src/onsite_common/data_contract"):
        for path in directory.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            assert "from src.onsite_uniad" not in source, path
            assert "import src.onsite_uniad" not in source, path
    from src.onsite_common.collection.closed_loop import ClosedLoopCollector
    from src.onsite_common.data_contract.derived.builder import DerivedDatasetBuilder
    from src.onsite_uniad.collection.collector import UniADCollector
    from src.onsite_uniad.collection.representation.builder import UniADDerivedDatasetBuilder
    assert issubclass(UniADCollector, ClosedLoopCollector)
    assert issubclass(UniADDerivedDatasetBuilder, DerivedDatasetBuilder)


def test_shared_posttraining_domain_has_one_round_pipeline_and_registry():
    common = ROOT / "src" / "onsite_common"
    engine = common / "posttraining" / "engine"
    assert (engine / "checkpoints.py").is_file()
    canonical = common / "posttraining" / "v1"
    assert (canonical / "pipeline.py").is_file()
    assert (canonical / "pool.py").is_file()
    assert (canonical / "trainer.py").is_file()
    assert not (common / "training").exists()
    assert not list(common.glob("posttraining*.py"))


def test_uniad_model_support_has_no_parallel_training_package():
    model = ROOT / "src" / "onsite_uniad"
    assert (model / "native" / "model.py").is_file()
    assert (model / "native" / "loader_parity.py").is_file()
    assert (model / "training" / "posttraining_v1.py").is_file()
    assert (model / "training" / "posttraining_adapter.py").is_file()
    assert (model / "training").is_dir()
