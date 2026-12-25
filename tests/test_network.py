"""The input of the network and its NumPy version. Run with: python -m unittest discover tests"""
import os
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "training")]

from gammanet.network import BINS, CHANNELS, SCALARS, Network, edges_of, network_input, rebin  # noqa: E402
from gammanet.paths import NETWORK_PATH, SIMULATION_PATH  # noqa: E402

try:
    import torch
except ImportError:
    torch = None

CHANNEL = np.arange(1024)
ENERGIES = 5.8 + 2.37 * CHANNEL + 3.4e-4 * CHANNEL ** 2


def spectrum(rng, peak=662.0):
    e = ENERGIES
    return rng.poisson(400 * np.exp(-e / 300) + 60 * np.exp(-0.5 * ((e - peak) / 24) ** 2)).astype(float)


class NetworkInput(unittest.TestCase):
    def test_counts_are_kept(self):
        counts = np.zeros(1024)
        counts[(ENERGIES > 20) & (ENERGIES < 2700)] = 3.0
        self.assertAlmostEqual(rebin(ENERGIES, counts).sum(), counts.sum(), places=6)

    def test_overflow_is_ignored(self):
        counts = np.zeros(1024)
        counts[-1] = 1e6   # everything above the range of the device
        self.assertEqual(rebin(ENERGIES, counts).sum(), 0.0)

    def test_edges(self):
        edges = edges_of(ENERGIES)
        self.assertEqual(len(edges), 1025)
        self.assertTrue(np.all((edges[:-1] < ENERGIES) & (ENERGIES < edges[1:])))

    def test_without_background(self):
        """Nothing about a background when there is none, and the counts are not modified."""
        counts = spectrum(np.random.default_rng(0))
        before = counts.copy()
        channels, scalars = network_input(ENERGIES, counts)
        self.assertEqual(channels.shape, (CHANNELS, BINS))
        self.assertEqual(scalars.shape, (SCALARS,))
        self.assertFalse(channels[3:].any() or scalars[1:].any())
        np.testing.assert_array_equal(counts, before)

    def test_only_background(self):
        """A sample that is just background does not stand out from it."""
        rng = np.random.default_rng(0)
        channels, _ = network_input(ENERGIES, spectrum(rng), spectrum(rng), 1.0)
        self.assertLess(np.abs(channels[4:6]).max(), np.arcsinh(5 / 3))

    def test_empty(self):
        for background in (None, np.zeros(1024)):
            channels, scalars = network_input(ENERGIES, np.zeros(1024), background, 1.0)
            self.assertTrue(np.isfinite(channels).all() and np.isfinite(scalars).all())


class Trained(unittest.TestCase):
    """The network of the app, with the parts of the spectrum of the simulation mode."""

    def names(self, *sources, seconds=60.0, background_seconds=0.0):
        network, rng = Network(NETWORK_PATH), np.random.default_rng(0)
        with np.load(SIMULATION_PATH) as data:
            rate = {k: data[k].astype(float) for k in data.files}
        counts = rng.poisson(seconds * sum(rate[k] for k in ("background", *sources)))
        known = (rng.poisson(rate["background"] * background_seconds), seconds / background_seconds) if background_seconds else ()
        probabilities, shares = network(rate["energies"], counts, *known)
        self.assertEqual((probabilities.shape, shares.shape), ((len(network.labels),),) * 2)
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        return {label for label, p in zip(network.labels, probabilities) if p >= 0.5}

    def test_names(self):
        for sources in ((), ("Cs-137",), ("K-40",), ("Cs-137", "K-40")):
            for background_seconds in (0.0, 3600.0):
                self.assertEqual(self.names(*sources, background_seconds=background_seconds), set(sources))


@unittest.skipIf(torch is None, "PyTorch is only needed to train")
class SameAsPyTorch(unittest.TestCase):
    def test_input(self):
        from network import Features
        rng, features = np.random.default_rng(1), Features()
        edges = torch.tensor(edges_of(ENERGIES)[None], dtype=torch.float32)
        row = lambda a: torch.tensor(a[None], dtype=torch.float32)
        for counts, background, factor in ((spectrum(rng), spectrum(rng, 1461.0), 0.7), (spectrum(rng) / 50 // 1, spectrum(rng), 0.0)):
            expected = network_input(ENERGIES, counts, background if factor else None, factor)
            channels, scalars = features(edges, row(counts), row(background), torch.tensor([factor]))
            np.testing.assert_allclose(channels[0], expected[0], atol=2e-3)
            np.testing.assert_allclose(scalars[0], expected[1], atol=1e-4)

    def test_network(self):
        from network import GammaNetwork
        torch.manual_seed(0)
        model = GammaNetwork(["a", "b", "c"], widths=(16, 24, 32), blocks=(1, 1, 1), layers=2, heads=4)
        x = [torch.randn(8, CHANNELS, BINS), torch.randn(8, SCALARS)]
        model(*x)   # so that the batch normalisation has something to merge
        model.eval()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "network.npz")
            model.export(path)
            network, again = Network(path), GammaNetwork.load(path)
        self.assertEqual(network.labels, ["a", "b", "c"])
        with torch.no_grad():
            expected = model(*x)
        for i in range(8):
            for result, right in zip(network.forward(x[0][i].numpy(), x[1][i].numpy()), expected):
                np.testing.assert_allclose(result, right[i].numpy(), atol=5e-3)
        with torch.no_grad():
            for result, right in zip(again(*x), expected):
                np.testing.assert_allclose(result, right, atol=5e-3)


if __name__ == "__main__":
    unittest.main()
