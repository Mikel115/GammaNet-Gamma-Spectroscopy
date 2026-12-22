"""Net area of the peaks, against peaks of a known size. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from background import fwhm_kev, peak_areas  # noqa: E402

E = -6.0 + 2.4 * np.arange(1020) + 4e-4 * np.arange(1020) ** 2
WIDTH = np.gradient(E)
CONTINUUM = 30.0 * np.exp(-E.clip(0) / 500.0) * WIDTH


def peak(energy, area):
    sigma = fwhm_kev(energy) / 2.355
    return area * WIDTH * np.exp(-0.5 * ((E - energy) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))


def channel(energy):
    return int(np.argmin(np.abs(E - energy)))


class Areas(unittest.TestCase):
    def test_known_area(self):
        for energy in (93.0, 352.0, 662.0, 1461.0):
            area, = peak_areas(E, CONTINUUM + peak(energy, 5000.0), [channel(energy)])
            self.assertAlmostEqual(area.area / 5000.0, 1.0, delta=0.05)

    def test_error_is_the_real_spread(self):
        rng = np.random.default_rng(1)
        spectrum = CONTINUUM + peak(662.0, 5000.0)
        found = [peak_areas(E, rng.poisson(spectrum), [channel(662.0)])[0] for _ in range(300)]
        self.assertAlmostEqual(np.std([a.area for a in found]) / np.mean([a.error for a in found]), 1.0, delta=0.15)
        self.assertAlmostEqual(found[0].percent, 100.0 * found[0].error / found[0].area)

    def test_neighbours_do_not_share_counts(self):
        spectrum = CONTINUUM + peak(295.0, 4000.0) + peak(352.0, 8000.0)
        a, b = peak_areas(E, spectrum, [channel(295.0), channel(352.0)])
        self.assertLessEqual(a.last, b.first)
        self.assertAlmostEqual(b.area / a.area, 2.0, delta=0.3)

    def test_background_is_subtracted_and_counts_in_the_error(self):
        background = CONTINUUM + peak(1461.0, 3000.0)
        spectrum = background + peak(1461.0, 2000.0)
        whole, = peak_areas(E, spectrum, [channel(1461.0)])
        net, = peak_areas(E, spectrum, [channel(1461.0)], background, 1.0)
        self.assertAlmostEqual(whole.area / 5000.0, 1.0, delta=0.05)
        self.assertAlmostEqual(net.area / 2000.0, 1.0, delta=0.05)
        self.assertGreater(net.error, whole.error)

    def test_nothing_to_measure(self):
        self.assertEqual(peak_areas(E, CONTINUUM, [channel(700.0)]), [None])
        self.assertEqual(peak_areas(E, CONTINUUM, [0, len(E) - 1]), [None, None])
        self.assertEqual(peak_areas(E, CONTINUUM, []), [])


if __name__ == "__main__":
    unittest.main()
