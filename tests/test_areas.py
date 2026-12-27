"""Net area of the peaks, against peaks of a known size. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gammanet.background import beta_excess, fwhm_kev, peak_areas, significant_peaks, small_peaks  # noqa: E402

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


class OnePeak(unittest.TestCase):
    def test_noise_does_not_split_a_wide_peak(self):
        """As the K-40 peak in one hour of potassium, which was seen as two."""
        rng = np.random.default_rng(1)
        spectrum = 0.3 * CONTINUUM + peak(1461.0, 1000.0)
        for _ in range(200):
            peaks, _, _ = significant_peaks(E, rng.poisson(spectrum))
            self.assertEqual(sum(1380.0 < e < 1540.0 for e in E[peaks]), 1)

    def test_neighbours_are_still_two(self):
        spectrum = CONTINUUM + peak(295.0, 40000.0) + peak(352.0, 80000.0) + peak(1173.0, 40000.0) + peak(1332.0, 40000.0)
        found = E[significant_peaks(E, spectrum)[0]]
        for energy in (295.0, 352.0, 1173.0, 1332.0):
            self.assertLess(np.min(np.abs(found - energy)), 8.0)


class Noise(unittest.TestCase):
    def test_noise_of_a_continuum_is_not_a_peak(self):
        rng = np.random.default_rng(2)
        found = [len(significant_peaks(E, rng.poisson(CONTINUUM))[0]) for _ in range(50)]
        self.assertLess(np.mean(found), 0.1)

    def test_real_peaks_are_kept(self):
        spectrum = np.random.default_rng(3).poisson(CONTINUUM + peak(352.0, 3000.0) + peak(662.0, 3000.0))
        peaks, heights, areas = significant_peaks(E, spectrum)
        np.testing.assert_allclose(E[peaks], [352.0, 662.0], atol=12.0)
        self.assertEqual(len(heights), len(areas))
        for area in areas:
            self.assertAlmostEqual(area.area / 3000.0, 1.0, delta=0.2)


class SmallPeaks(unittest.TestCase):
    """Far below the highest peak, so detect_peaks leaves them out."""

    def found(self, spectrum):
        return E[small_peaks(E, spectrum, significant_peaks(E, spectrum)[0])]

    def test_thallium_next_to_a_very_high_peak(self):
        rng = np.random.default_rng(4)
        spectrum = rng.poisson(CONTINUUM + peak(93.0, 2.0e6) + peak(2614.5, 1500.0))
        self.assertFalse(np.any(E[significant_peaks(E, spectrum)[0]] > 2000.0))
        np.testing.assert_allclose(self.found(spectrum), [2614.5], atol=30.0)

    def test_no_peaks_in_the_noise(self):
        rng = np.random.default_rng(5)
        for times in (1.0, 30.0, 1000.0):
            self.assertLess(np.mean([len(self.found(rng.poisson(times * CONTINUUM))) for _ in range(50)]), 0.05)

    def test_few_counts(self):
        """A clear peak of a short spectrum, with too few counts in each channel for detect_peaks."""
        rng = np.random.default_rng(7)
        steep = np.exp(-E.clip(0) / 200.0) * WIDTH   # as that of a natural background
        shape = 1500.0 * steep / steep.sum() + peak(662.0, 120.0)
        for _ in range(50):   # with the lowest minimum significance of the settings
            spectrum = rng.poisson(shape)
            peaks, _, _ = significant_peaks(E, spectrum, min_snr=2.0)
            self.assertFalse(np.any(E[peaks] > 500.0))
            self.assertTrue(np.any(np.abs(E[small_peaks(E, spectrum, peaks, min_snr=2.0)] - 662.0) < 40.0))

    def test_a_peak_already_found_is_not_repeated(self):
        spectrum = np.random.default_rng(6).poisson(CONTINUUM + peak(662.0, 30000.0))
        self.assertEqual(len(self.found(spectrum)), 0)


class Beta(unittest.TestCase):
    """The background is measured for ten times as long."""
    BG = CONTINUUM
    BETAS = 25.0 * np.exp(-E.clip(0) / 350.0) * WIDTH

    def excess(self, source, scale=1.0):
        return beta_excess(E, np.random.default_rng(4).poisson(scale * (self.BG + source)), scale * self.BG, 0.1 * scale)

    def test_excess_without_peaks(self):
        self.assertAlmostEqual(self.excess(self.BETAS), self.BETAS.sum() / self.BG.sum(), delta=0.05)

    def test_a_peak_explains_it(self):
        self.assertIsNone(self.excess(self.BETAS + peak(662.0, 4000.0)))

    def test_small_or_uncertain_excess(self):
        self.assertIsNone(self.excess(0.0 * E))
        self.assertIsNone(self.excess(0.2 * self.BETAS))
        self.assertIsNone(self.excess(self.BETAS, 0.05))


if __name__ == "__main__":
    unittest.main()
