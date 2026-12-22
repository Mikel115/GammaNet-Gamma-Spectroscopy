"""The network run with NumPy gives the same as with PyTorch. Run with: python -m unittest discover tests"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "tools"), os.path.join(REPO, "training")]

from gammanet.cnn import GammaCNN  # noqa: E402
from gammanet.paths import LABELS_PATH, MODEL_PATH  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


class Network(unittest.TestCase):
    def test_one_probability_per_class(self):
        with open(LABELS_PATH, encoding="utf-8") as f:
            labels = json.load(f)
        probs = GammaCNN(MODEL_PATH)(np.zeros((2, 1024)))
        self.assertEqual(probs.shape, (len(labels),))
        self.assertTrue(np.all((probs >= 0) & (probs <= 1)))

    @unittest.skipIf(torch is None, "PyTorch is only needed to train")
    def test_same_as_pytorch(self):
        """Also fails if gamma_cnn.pt changes and gamma_cnn.npz is not written again."""
        import export_cnn
        from train_cnn_gpu_chains_3 import GammaCNN1D
        state = torch.load(os.path.join(REPO, "training", "gamma_cnn.pt"), map_location="cpu", weights_only=True)
        model = GammaCNN1D(state["classifier.5.bias"].numel())
        model.load_state_dict(state)
        model.eval()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "new.npz")
            export_cnn.export(state, path)
            networks = [GammaCNN(MODEL_PATH), GammaCNN(path)]
        rng = np.random.default_rng(0)
        for i in range(30):
            x = rng.random((2, 1024)).astype(np.float32) ** (1 + i % 4)
            x[1] -= x[1].mean()
            with torch.no_grad():
                expected = torch.sigmoid(model(torch.from_numpy(x)[None])[0]).numpy()
            for network in networks:
                np.testing.assert_allclose(network(x), expected, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
