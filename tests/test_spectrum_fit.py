"""Fit of the whole spectrum with the background. Run with: python -m unittest discover tests"""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gammanet.background import fwhm_kev  # noqa: E402
from gammanet.paths import LABELS_PATH, TEMPLATES_PATH  # noqa: E402
from gammanet.spectrum_fit import CONTINUUM, SpectrumFit, to_bins  # noqa: E402

ENERGIES = np.linspace(5.0, 2800.0, 1020)
SCALE = 0.1  # the background was measured for ten times longer


def shape(e, *lines):
    """Continuum plus gamma lines (energy, counts)."""
    out = 40000 * np.exp(-e / 250.0)
    out = out / out.sum() * 40000
    for line, area in lines:
        sigma = fwhm_kev(line) / 2.355
        peak = np.exp(-0.5 * ((e - line) / sigma) ** 2)
        out = out + area * peak / peak.sum()
    return out


class SpectrumFitTest(unittest.TestCase):
    def setUp(self):
        self.fit = SpectrumFit(TEMPLATES_PATH)
        self.rng = np.random.default_rng(3)
        self.background = self.rng.poisson(shape(ENERGIES, (1460.8, 900)) / SCALE) * SCALE

    def measure(self, *lines, extra=0.0):
        counts = self.rng.poisson(shape(ENERGIES, (1460.8, 900), *lines) * (1 + extra))
        return self.fit(ENERGIES, counts, self.background, SCALE)

    def test_the_classes_are_those_of_the_network(self):
        with open(LABELS_PATH, encoding="utf-8") as f:
            self.assertEqual([label for label in self.fit.labels if label != CONTINUUM], json.load(f))

    def test_background_alone(self):
        for extra in (-0.03, 0.0, 0.03):
            fit = self.measure(extra=extra)
            self.assertEqual((fit.sure, fit.possible), ([], []))
            self.assertAlmostEqual(fit.excess, extra, delta=0.02)

    def test_weak_caesium(self):
        self.assertEqual(self.measure((661.7, 900)).sure[:1], ["Cs-137"])

    def test_an_excess_without_lines_is_not_an_isotope(self):
        counts = self.rng.poisson(self.background + 12000 * np.exp(-ENERGIES / 150.0) / np.exp(-ENERGIES / 150.0).sum())
        fit = self.fit(ENERGIES, counts, self.background, SCALE)
        self.assertEqual(fit.sure, [])
        self.assertGreater(fit.excess, 0.2)

    def test_no_background(self):
        self.assertEqual(self.fit(ENERGIES, self.background, np.zeros_like(ENERGIES), SCALE).sure, [])

    def test_bins_keep_the_counts(self):
        counts = shape(ENERGIES)
        self.assertAlmostEqual(to_bins(ENERGIES, counts, np.array([0.0, 500.0, 3000.0])).sum(), counts.sum(), delta=1e-6 * counts.sum())


if __name__ == "__main__":
    unittest.main()
