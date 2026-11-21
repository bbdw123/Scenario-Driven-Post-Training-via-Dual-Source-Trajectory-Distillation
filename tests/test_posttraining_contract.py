import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.onsite_common.data_contract.raw.episode import validate_episode_metadata, validate_episode_manifest
from src.onsite_common.data_contract.raw.storage import write_npz_strict


class PosttrainingContractTest(unittest.TestCase):
    def test_metadata_requires_all_sections(self):
        with self.assertRaises(ValueError):
            validate_episode_metadata({})

    def test_npz_rejects_object_dtype(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                write_npz_strict(Path(d) / "bad.npz", {"x": np.array([{"a": 1}], dtype=object)})

    def test_npz_rejects_strings_nonfinite_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, arrays in (("string", {"x": np.asarray(["x"])}),
                                 ("nan", {"x": np.asarray([np.nan])}),
                                 ("empty", {})):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    write_npz_strict(root / (name + ".npz"), arrays)


if __name__ == "__main__":
    unittest.main()
