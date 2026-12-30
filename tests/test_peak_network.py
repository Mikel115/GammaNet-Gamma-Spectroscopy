"""The network that looks for the peaks. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_refined import ENERGIES, KNOWN, lines  # noqa: E402
from gammanet.paths import PEAKS_PATH, TAILS_PATH  # noqa: E402
from gammanet.peak_network import Found, PeakNetwork  # noqa: E402
from gammanet.sharpen import Tails  # noqa: E402
from gammanet.single_peak import mark  # noqa: E402

NETWORK, TAILS = PeakNetwork(PEAKS_PATH), Tails(TAILS_PATH)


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


class SinglePeak(unittest.TestCase):
    """Two lines given as if the network had drawn them."""

    def marked(self, true, drawn, labels):
        found = [Found(e, 0.9, a) for e, a in drawn]
        return [l.maybe_one for l in mark(TAILS, found, labels, ENERGIES, lines(true), KNOWN, 0)]

    def test_a_peak_drawn_as_two_is_marked(self):
        self.assertEqual(self.marked([(1332.5, 5000)], [(1300, 1500), (1345, 3500)], ["Co-60"]), [True, True])

    def test_nothing_is_marked_without_a_source(self):
        self.assertEqual(self.marked([(1332.5, 5000)], [(1300, 1500), (1345, 3500)], []), [False, False])

    def test_two_lines_of_the_source_are_not_marked(self):
        self.assertEqual(self.marked([(911.2, 6000), (969.0, 3800)], [(911, 6000), (969, 3800)], ["Serie Th-232"]), [False, False])

    def test_another_line_that_is_needed_is_not_marked(self):
        self.assertEqual(self.marked([(661.7, 9000), (727.0, 5000)], [(661.7, 9000), (727.0, 5000)], ["Cs-137"]), [False, False])


if __name__ == "__main__":
    unittest.main()
