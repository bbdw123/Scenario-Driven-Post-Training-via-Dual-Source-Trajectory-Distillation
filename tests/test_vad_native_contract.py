"""Smoke the actual M0 VAD decoder and exact frozen checkpoint export."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile
import unittest

import torch

from src.onsite_vad.training.posttraining_adapter import (
    DECODER_KEYS, VADPostTrainingAdapter,
)


ROOT = Path(os.environ.get("ONSITE_PROJECT_ROOT", Path(__file__).resolve().parents[1]))


class VADNativeContractTest(unittest.TestCase):
    def test_mode_selection_and_frozen_export(self):
        adapter = VADPostTrainingAdapter(
            ROOT, ROOT / "weights/models/vad_b2d_base.pth",
            ROOT / "third_party/upstream/Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py",
        )
        model = adapter.build_model().eval()
        features = torch.randn(2, 518)
        features[:, 512:] = 0
        features[0, 512] = 1
        features[1, 517] = 1
        with torch.no_grad():
            output = model(features).reshape(2, 6, 2)
            native = model.decoder(features[:, :512].unsqueeze(1)).reshape(2, 6, 6, 2)
        self.assertTrue(torch.equal(output[0], native[0, 0]))
        self.assertTrue(torch.equal(output[1], native[1, 5]))
        changed = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        changed["decoder.4.bias"][0] += 0.001
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vad-candidate.pth"
            audit = adapter.export(changed, path, {"test": "native_contract"})
            result = torch.load(str(path), map_location="cpu")["state_dict"]
        self.assertEqual(audit["changed_tensors"], ["pts_bbox_head.ego_fut_decoder.4.bias"])
        self.assertEqual(set(result), set(adapter.state))
        self.assertTrue(all(torch.equal(result[key], adapter.state[key])
                            for key in result if key not in DECODER_KEYS))


if __name__ == "__main__":
    unittest.main()
