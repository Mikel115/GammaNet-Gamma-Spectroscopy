"""Isotope ratios and their page. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_activity import SERIAL  # noqa: E402
from test_professional import file_spectrum  # noqa: E402
from test_regions_page import RegionsCase  # noqa: E402
from gammanet import i18n, ratios as rat  # noqa: E402
from gammanet.composition import CRYSTALS, Shapes, bin_edges  # noqa: E402
from gammanet.paths import RATIOS_PATH, SHAPES_PATH  # noqa: E402

PAIRS = rat.Pairs(RATIOS_PATH, Shapes(SHAPES_PATH))


def sample(kind, ratio, counts=400000, seed=1):
    """(energies, counts, background) of one of the simulated samples, on fine channels."""
    crystal = CRYSTALS[SERIAL.rsplit("-", 1)[0]]
    edges = bin_edges(2800.0)
    first, second = PAIRS.shapes.seen(PAIRS.pairs[f"{kind}_{crystal}"][3], edges, np.array([0.09, *([0.0] * 3)]))
    both = first + ratio * second
    width, energies = np.diff(edges), np.arange(20.0, 2850.0, 3.0)
    density = np.interp(energies, (edges[1:] + edges[:-1]) / 2, both / width)
    background = np.interp(energies, (20, 80, 300, 1000, 2800), (30, 100, 20, 3, 0.2))
    rng = np.random.default_rng(seed)
    noise = rng.poisson(background * 20).astype(float) / 10
    return energies, rng.poisson(density / density.sum() * counts + background * 2).astype(float), noise


class Calculation(unittest.TestCase):
    def test_ages_of_thorium(self):
        self.assertAlmostEqual(float(rat.thorium_ratio(200.0)), 1.0, delta=0.01)      # equilibrium
        self.assertGreater(float(rat.thorium_ratio(0.5)), 5)
        for years in (1.0, 4.0, 12.0, 40.0):
            value = float(rat.thorium_ratio(years))
            self.assertTrue(any(first <= years <= (last or 1e9) for first, last in rat.thorium_ages(value, 0.03 * value)), years)
        self.assertIsNone(rat.thorium_ages(1.0, 0.05)[-1][1])       # an old one has no upper limit
        self.assertEqual(rat.thorium_ages(0.2, 0.02), [])           # no age gives so little

    def test_natural_uranium(self):
        self.assertAlmostEqual(float(rat.uranium_percent(0.046)), rat.NATURAL_PERCENT, delta=0.02)

    def test_ratios_of_simulated_samples(self):
        for kind, ratio in ((rat.THORIUM, 0.85), (rat.THORIUM, 3.0), (rat.URANIUM, 0.046)):
            energies, counts, background = sample(kind, ratio)
            result = PAIRS.fit(kind, energies, counts, background, 0.1, SERIAL)
            self.assertLess(abs(result.value - ratio), 3 * result.error, (kind, ratio, result.value, result.error))
            self.assertEqual(len(result.residuals), len(result.counts))

    def test_too_few_counts(self):
        energies, counts, background = sample(rat.THORIUM, 1.0)
        self.assertIsNone(PAIRS.fit(rat.THORIUM, energies, background, background, 0.1, SERIAL))


class Page(RegionsCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(i18n.set_language, "en")
        self.page = self.window.ratios_page
        self.window.btn_ratios.click()

    def open(self, label, source):
        self.window._predict = lambda *_: [(label, 99.0, 0.3)]
        self.window._show_spectrum(file_spectrum({source: 5.0}))

    def test_what_it_needs(self):
        self.open("Cs-137", "Cs-137")
        self.assertEqual(self.page.stack.currentIndex(), 0)
        self.assertIn("No thorium", self.page.empty.title.text())

    def test_thorium_and_then_uranium_by_hand(self):
        self.open("Serie Th-232", "Serie Th-232")
        self.assertEqual((self.page.stack.currentIndex(), self.page.kind), (1, rat.THORIUM))
        self.assertFalse(self.page.curve.isHidden())
        self.page.cmb_kind.setCurrentIndex(1)
        self.assertEqual(self.page.result.kind, rat.URANIUM)
        self.assertIn("%", self.page.lbl_value.text())
        self.assertTrue(self.page.curve.isHidden())
        i18n.set_language("es")
        self.page.retranslate()
        self.assertIn("Uranio", self.page.cmb_kind.currentText())


if __name__ == "__main__":
    unittest.main()
