"""The network that looks for the peaks. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_refined import ENERGIES, KNOWN, lines  # noqa: E402
from gammanet.paths import PEAKS_PATH  # noqa: E402
from gammanet.peak_network import PeakNetwork  # noqa: E402

NETWORK = PeakNetwork(PEAKS_PATH)


class Peaks(unittest.TestCase):
    def test_two_lines_that_overlap(self):
        found = [l for l in NETWORK.find(ENERGIES, lines([(911.2, 6000), (969.0, 3800)]), KNOWN, 0) if 800 < l.energy < 1100]
        self.assertEqual(len(found), 2)
        for l, energy, area in zip(found, (911.2, 969.0), (6000, 3800)):
            self.assertLess(abs(l.energy - energy), 15)
            self.assertLess(abs(l.area / area - 1), 0.3)

    def test_nothing_in_a_smooth_spectrum(self):
        self.assertEqual(NETWORK.find(ENERGIES, lines([]), KNOWN, 0), [])

    def test_nothing_without_counts(self):
        self.assertEqual(NETWORK.find(ENERGIES, np.zeros(len(ENERGIES)), KNOWN, 0), [])

    def test_lines_of_the_background_are_marked(self):
        background = lines([(1460.8, 5000)], seed=3)
        sample = lines([(1460.8, 5000), (661.7, 8000)], seed=4)
        found = NETWORK.find_in(ENERGIES, sample, KNOWN, 0, background, 1.0)
        marked = {round(l.energy / 100): l.in_background for l in found}
        self.assertTrue(marked[15])
        self.assertFalse(marked[7])


if __name__ == "__main__":
    unittest.main()
