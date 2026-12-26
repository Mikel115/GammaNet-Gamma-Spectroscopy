"""Fit of the regions of interest. Run with: python -m unittest discover tests"""
import csv
import os
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO]

from gammanet.background import fwhm_kev  # noqa: E402
from gammanet.regions import SIGMA_TO_FWHM, FittedPeak, Region, around, find_regions, fit_regions, write_csv  # noqa: E402

E = -6.0 + 2.4 * np.arange(1020) + 4e-4 * np.arange(1020) ** 2


def spectrum(peaks, level=60.0):
    """Expected counts: a falling continuum and Gaussian peaks (energy, area)."""
    width = np.gradient(E)
    y = level * np.exp(-np.clip(E, 0, None) / 900) * width
    for energy, area in peaks:
        sigma = fwhm_kev(energy) / SIGMA_TO_FWHM
        y = y + area * width / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((E - energy) / sigma) ** 2)
    return y


class Fit(unittest.TestCase):
    def test_when_the_fit_can_tell_nothing(self):
        peak = lambda area, error, limit: FittedPeak(23.0, 0.0, 12.0, 0.0, area, error, limit)
        self.assertFalse(peak(75742.0, 31720.0, 2000.0).reliable)   # seen in a real spectrum, as "not detected"
        self.assertFalse(peak(411.0, 216.0, 316.0).reliable)
        self.assertTrue(peak(150.0, 90.0, 316.0).reliable)
        self.assertTrue(peak(9000.0, 100.0, 400.0).reliable)
        rng = np.random.default_rng(3)
        empty = [fit_regions([around(e)], E, rng.poisson(spectrum([])))[0].peaks[0] for e in (300.0, 662.0, 1461.0) for _ in range(40)]
        self.assertGreater(np.mean([p.reliable for p in empty]), 0.95)

    def test_values_and_errors_of_a_peak(self):
        expected = spectrum([(661.7, 4000)])
        rng = np.random.default_rng(1)
        pulls = []
        for _ in range(150):
            peak, = fit_regions([around(661.7)], E, rng.poisson(expected))[0].peaks
            pulls.append([(peak.center - 661.7) / peak.center_error, (peak.fwhm - fwhm_kev(661.7)) / peak.fwhm_error,
                          (peak.area - 4000) / peak.area_error])
        np.testing.assert_allclose(np.mean(pulls, axis=0), 0, atol=0.45)
        np.testing.assert_allclose(np.std(pulls, axis=0), 1, atol=0.25)  # the errors are neither small nor large

    def test_peaks_that_overlap_are_fitted_together(self):
        counts = np.random.default_rng(2).poisson(spectrum([(295.2, 9000), (351.9, 17000)]))
        region, = [r for r in find_regions(E, counts) if r.low < 320 < r.high]
        fit = fit_regions([region], E, counts)[0]
        for peak, (energy, area) in zip(fit.peaks, ((295.2, 9000), (351.9, 17000)), strict=True):
            self.assertAlmostEqual(peak.center, energy, delta=4 * peak.center_error)
            self.assertAlmostEqual(peak.area, area, delta=4 * peak.area_error)
        self.assertLess(fit.chi2, 1.6)

    def test_background_with_the_same_peak_is_subtracted(self):
        rng = np.random.default_rng(3)
        bg = rng.poisson(spectrum([(1460.8, 20000)])) * 0.1
        counts = rng.poisson(spectrum([(1460.8, 2000), (661.7, 3000)], 6.0) + spectrum([], 60.0) * 0.1)
        k40 = around(1460.8)
        with_bg = fit_regions([k40], E, counts, scaled_bg=bg, bg_scale=0.1)[0].peaks[0]
        self.assertFalse(with_bg.detected)
        self.assertTrue(fit_regions([k40], E, counts)[0].peaks[0].detected)

    def test_detection_limit(self):
        expected = spectrum([])
        rng = np.random.default_rng(4)
        region = around(661.7)
        limit = np.mean([fit_regions([region], E, rng.poisson(expected))[0].peaks[0].limit for _ in range(20)])
        seen = [fit_regions([region], E, rng.poisson(spectrum([(661.7, a)])))[0].peaks[0].detected
                for a in (2 * limit,) * 40]
        self.assertGreater(np.mean(seen), 0.9)
        empty = [fit_regions([region], E, rng.poisson(expected))[0].peaks[0].detected for _ in range(60)]
        self.assertLess(np.mean(empty), 0.1)

    def test_an_energy_next_to_a_strong_peak(self):
        """Cs-137 beside the 609 keV line of Bi-214: is it there?"""
        rng = np.random.default_rng(8)
        region = Region(530.0, 750.0, target=661.7)
        for area, there in ((0, False), (4000, True)):
            counts = rng.poisson(spectrum([(609.3, 15000), (661.7, area)]))
            peak = min(fit_regions([region], E, counts)[0].peaks, key=lambda p: abs(p.center - 661.7))
            self.assertAlmostEqual(peak.area, area, delta=4 * peak.area_error)
            self.assertEqual(peak.detected, there)

    def test_a_wide_region_with_a_peak_far_from_the_energy_asked_for(self):
        """The first fit is too slow here. It used to give up, and leave the strong peak out of the model."""
        counts = np.random.default_rng(0).poisson(spectrum([(609.3, 15000), (768.0, 1500), (1120.0, 4000)]))
        fit = fit_regions([Region(397.0, 656.0, target=463.0)], E, counts, known=[463.0])[0]
        self.assertLess(fit.chi2, 1.5)
        nothing, strong = fit.peaks
        self.assertFalse(nothing.detected)
        self.assertAlmostEqual(strong.area, 15000, delta=4 * strong.area_error)

    def test_regions_cannot_be_fitted(self):
        counts = np.random.default_rng(5).poisson(spectrum([]))
        for region in (Region(600.0, 606.0), Region(5000.0, 5100.0)):
            self.assertEqual(fit_regions([region], E, counts)[0].peaks, [])
        self.assertEqual(fit_regions([around(661.7)], E, counts * 0)[0].peaks, [])

    def test_many_close_peaks_stay_in_small_regions(self):
        counts = np.random.default_rng(6).poisson(spectrum([(e, 60000) for e in range(150, 900, 62)]))
        regions = find_regions(E, counts)
        self.assertGreater(len(regions), 1)
        for a, b in zip(regions, regions[1:]):
            self.assertLessEqual(a.high, b.low)

    def test_csv(self):
        counts = np.random.default_rng(7).poisson(spectrum([(661.7, 4000)]))
        fit = fit_regions([around(661.7)], E, counts)[0]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.csv")
            write_csv(path, [(fit, fit.peaks[0], "Cs-137 (662)")], 100.0)
            with open(path, newline="", encoding="utf-8") as f:
                row, = csv.DictReader(f)
        self.assertEqual((row["Line"], row["Detected"]), ("Cs-137 (662)", "yes"))
        self.assertAlmostEqual(float(row["Net cps"]) * 100, float(row["Net area"]), delta=0.1)


if __name__ == "__main__":
    unittest.main()
