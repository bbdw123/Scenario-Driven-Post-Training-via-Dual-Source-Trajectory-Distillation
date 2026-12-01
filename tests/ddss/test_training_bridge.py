import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.onsite_common.ddss.training_bridge import apply_selection, run_native


@dataclass(frozen=True)
class NativeData:
    features: np.ndarray
    targets: np.ndarray
    masks: np.ndarray
    current_mask: np.ndarray
    sample_roles: np.ndarray = None
    route_ids: np.ndarray = None
    anchor_targets: np.ndarray = None
    boundary_features: np.ndarray = None

    def validate(self):
        assert self.current_mask.any()


@dataclass(frozen=True)
class RetentionData:
    features: np.ndarray
    targets: np.ndarray
    masks: np.ndarray

    def validate(self):
        assert len(self.features) > 0


class TrainingBridgeTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest_path = self.root / "manifest.json"
        self.manifest = {
            "arrays": {"sha256": "a" * 64},
            "index": {"sha256": "b" * 64},
            "training_round_index": 1,
        }
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        self.selection_path = self.root / "selection.json"
        self.selection = {
            "schema_version": "distillation_selection_v1",
            "model": "uniad",
            "round_index": 1,
            "native_manifest_sha256": hashlib.sha256(self.manifest_path.read_bytes()).hexdigest(),
            "native_index_sha256": "b" * 64,
            "native_arrays_sha256": "a" * 64,
            "source_count": 4,
            "C_selected": [0, 3],
            "R_selected": [1, 2],
        }
        self.data = NativeData(
            features=np.arange(8).reshape(4, 2),
            targets=np.arange(48).reshape(4, 6, 2),
            masks=np.ones((4, 6), dtype=bool),
            current_mask=np.asarray([False, True, False, True]),
            sample_roles=np.asarray(["teacher_takeover", "m0_anchor", "m0_anchor", "teacher_takeover"]),
            route_ids=np.asarray(["10", "11", "12", "13"]),
            anchor_targets=np.arange(48).reshape(4, 6, 2) * 2,
            boundary_features=np.arange(8, dtype=np.float16).reshape(4, 2),
        )

    def write_selection(self):
        self.selection_path.write_text(json.dumps(self.selection), encoding="utf-8")

    def apply(self, **kwargs):
        self.write_selection()
        return apply_selection(self.data, self.manifest, self.manifest_path, self.selection_path,
                               model="uniad", **kwargs)

    def test_full_selection_preserves_native_object(self):
        data, retention, receipt = self.apply(route_weights={"10": 2, "13": 1})
        self.assertIs(data, self.data)
        self.assertIsNone(retention)
        self.assertFalse(receipt["selection_changes_rows"])

    def test_preserves_aligned_arrays_in_native_order(self):
        self.selection.update(C_selected=[3], R_selected=[1])
        data, _, receipt = self.apply(route_weights={"13": 2})
        np.testing.assert_array_equal(data.features, self.data.features[[1, 3]])
        np.testing.assert_array_equal(data.anchor_targets, self.data.anchor_targets[[1, 3]])
        np.testing.assert_array_equal(data.route_ids, ["11", "13"])
        np.testing.assert_array_equal(data.boundary_features, self.data.boundary_features[[1, 3]])
        self.assertEqual(data.boundary_features.dtype, self.data.boundary_features.dtype)
        self.assertEqual(receipt["selected_corrective_count"], 1)
        self.assertEqual(receipt["selected_retention_count"], 1)

    def test_binding_refuses_modified_manifest(self):
        self.manifest_path.write_text(json.dumps(dict(self.manifest, changed=True)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed during load"):
            self.apply()

    def test_binding_refuses_wrong_native_hash(self):
        self.selection["native_index_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "native_index_sha256"):
            self.apply()

    def test_binding_refuses_wrong_model(self):
        self.selection["model"] = "vad"
        with self.assertRaisesRegex(ValueError, "student model"):
            self.apply()

    def test_refuses_role_mix_duplicate_invalid_index_and_wrong_source_count(self):
        cases = [
            {"C_selected": [1, 3]},
            {"C_selected": [0, 3, 3]},
            {"R_selected": [1, 4]},
            {"R_selected": [2, 1]},
            {"R_selected": [True]},
            {"source_count": 5},
            {"C_count": 3},
        ]
        original = self.selection
        for case in cases:
            with self.subTest(case=case):
                self.selection = dict(original, **case)
                with self.assertRaises(ValueError):
                    self.apply()

    def test_requires_current_corrective_and_configured_routes(self):
        self.selection.update(C_selected=[0], R_selected=[1])
        with self.assertRaisesRegex(ValueError, "corrective row from the current round"):
            self.apply()
        self.selection.update(C_selected=[3])
        with self.assertRaisesRegex(ValueError, "weighted routes: 10"):
            self.apply(route_weights={"10": 2})

    def test_separate_vad_retention_uses_offset_and_preserves_targets(self):
        retention_path = self.root / "retention.json"
        retention_manifest = {
            "arrays": {"sha256": "c" * 64},
            "index": {"sha256": "d" * 64},
        }
        retention_path.write_text(json.dumps(retention_manifest), encoding="utf-8")
        vad = NativeData(self.data.features, self.data.targets, self.data.masks, self.data.current_mask)
        retained = RetentionData(self.data.features.copy(), self.data.targets.copy(), self.data.masks.copy())
        self.selection.update(
            model="vad", source_count=8, C_selected=[1, 3], R_selected=[5, 7],
            retention_manifest_sha256=hashlib.sha256(retention_path.read_bytes()).hexdigest(),
            retention_arrays_sha256="c" * 64,
            retention_index_sha256="d" * 64,
        )
        self.write_selection()
        selected_c, selected_r, _ = apply_selection(
            vad, self.manifest, self.manifest_path, self.selection_path, model="vad",
            retention=retained, retention_manifest=retention_manifest, retention_manifest_path=retention_path)
        np.testing.assert_array_equal(selected_c.features, vad.features[[1, 3]])
        np.testing.assert_array_equal(selected_r.targets, retained.targets[[1, 3]])

    def test_native_bridge_loads_then_filters_and_records_provenance(self):
        self.selection.update(C_selected=[3], R_selected=[1])
        self.write_selection()
        records = {}
        config = SimpleNamespace(imitation={"route_weights": {"13": 2}})

        def native_load(path, adapter, settings, *, allow_frozen_upstream):
            records["native_validated"] = True
            records["native_loader_argument"] = allow_frozen_upstream
            return self.data, self.manifest

        def native_train(project, adapter, dataset, *args, **kwargs):
            result, _ = pipeline.load_dataset(dataset, adapter, config, **kwargs)
            records["trained_rows"] = result.route_ids.tolist()
            pipeline.write_json(self.root / "resolved_config.json", {"dataset_manifest": str(dataset)})

        def write_record(path, data):
            records[path.name] = data

        pipeline = SimpleNamespace(__file__=str(self.root / "pipeline.py"), load_dataset=native_load,
                                   train=native_train, write_json=write_record)

        def parser():
            parser = argparse.ArgumentParser()
            parser.add_argument("--mode")
            parser.add_argument("--dry-run", action="store_true")
            return parser

        seeds = SimpleNamespace(require_interpreter_hash_seed=lambda _, argv: records.update(reexec=argv))

        def native_main():
            seeds.require_interpreter_hash_seed({}, ["native"])
            result = pipeline.train(SimpleNamespace(training=config), object(), self.manifest_path,
                                    "test", {}, "cpu", allow_frozen_upstream=True)
            records["native_result"] = result
            return 0

        native = SimpleNamespace(__file__=str(self.root / "entry.py"), parser=parser, main=native_main)
        modules = {
            "src.onsite_uniad.training.posttraining_v1": native,
            "src.onsite_common.posttraining.v1.pipeline": pipeline,
            "src.onsite_common.experiments.seeds": seeds,
        }
        with patch("importlib.import_module", side_effect=modules.__getitem__):
            self.assertEqual(run_native(self.root, "uniad", self.selection_path, ["--mode", "train"]), 0)
            self.assertTrue(records["native_validated"])
            self.assertTrue(records["native_loader_argument"])
            self.assertEqual(records["trained_rows"], ["11", "13"])
            receipt = records["resolved_config.json"]["data_selection"]
            self.assertEqual(receipt["selected_corrective_count"], 1)
            self.assertIn("--selection", records["reexec"])
            records.clear()
            self.assertEqual(run_native(self.root, "uniad", self.selection_path, ["--mode", "train"],
                                        check_only=True), 0)
            self.assertTrue(records["native_validated"])
            self.assertEqual(records["native_result"]["optimizer_steps"], 0)
            self.assertNotIn("trained_rows", records)
        self.assertIs(pipeline.load_dataset, native_load)
        self.assertIs(pipeline.train, native_train)
        self.assertIs(pipeline.write_json, write_record)


if __name__ == "__main__":
    unittest.main()
