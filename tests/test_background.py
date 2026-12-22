"""
Background handling, from the file to the window. Run with: python -m unittest discover tests

Covers a real failure: a Radiacode XML that embeds its own background (two spectra in one file) was
read as a single one of 2048 channels, which gave an almost flat background and a wrong result.
Tests with real spectra are skipped if bench/data/ is empty, because those files are not published.
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]
_config = tempfile.TemporaryDirectory()
os.environ["GAMMANET_CONFIG_DIR"] = _config.name

from gammanet import background as B  # noqa: E402
import common as C  # noqa: E402
from gammanet.isotopes import identify_peak, score_isotopes  # noqa: E402

COEFFS = (5.821914, 2.3735087, 3.408e-4)
PURIFIED_U = "Purified uranium (no Ra)"
HAS_REAL = all(os.path.exists(os.path.join(C.DATA_DIR, f)) for f in ("Fondo.xml", "Uranio.xml"))


def write_dual_xml(path, counts, live_time):
    """Radiacode XML with the same spectrum twice: as the measurement and as its own background."""
    def block(tag):
        return (f"<{tag}><SerialNumber>TEST-1</SerialNumber><EnergyCalibration><Coefficients>"
                + "".join(f"<Coefficient>{c}</Coefficient>" for c in COEFFS)
                + f"</Coefficients></EnergyCalibration><MeasurementTime>{live_time + 60:.0f}</MeasurementTime>"
                f"<LiveTime>{live_time}</LiveTime><Spectrum>"
                + "".join(f"<DataPoint>{int(c)}</DataPoint>" for c in counts) + f"</Spectrum></{tag}>")

    with open(path, "w", encoding="utf-8") as f:
        f.write("<ResultDataFile><ResultData><EndTime>2026-12-19T22:06:00</EndTime>"
                + block("EnergySpectrum") + block("BackgroundEnergySpectrum") + "</ResultData></ResultDataFile>")


class TwoSpectraFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "dual.xml")

    def test_reads_only_the_first_spectrum(self):
        counts = np.arange(1024)
        write_dual_xml(self.path, counts, 575039.75)
        e, c, t = C.app.load_spectrum_file(self.path)
        ch = np.arange(1024)
        np.testing.assert_array_equal(c, counts)
        np.testing.assert_allclose(e, COEFFS[0] + COEFFS[1] * ch + COEFFS[2] * ch ** 2)
        self.assertEqual(t, 575039.75)

    @unittest.skipUnless(HAS_REAL, "needs the real spectra in bench/data/")
    def test_uranium_glass_in_the_window(self):
        """3:24 min of uranium glass, 6,459 counts, with a very long background from a two-spectra file."""
        e, c, t = C.load_real("Uranio.xml")
        e_bg, c_bg, t_bg = C.load_real("Fondo.xml")
        factor = 16
        write_dual_xml(self.path, c_bg * factor, t_bg * factor)
        app = C.app.QApplication.instance() or C.app.QApplication([])
        patch = mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(self.dir.name, "settings.json"))
        patch.start()
        self.addCleanup(patch.stop)
        window = C.app.GammaSpecApp()
        self.addCleanup(window.close)
        window._apply_custom_calibration = lambda energies: energies
        bg_e, bg_c, bg_t = C.app.load_spectrum_file(self.path)
        window._use_background(B.Background(bg_e, bg_c, bg_t), store=False)
        sample = C.thin(c, 6459, np.random.default_rng(1))
        window.on_new_spectrum(e, sample, 204.0)
        app.processEvents()

        scaled = window._get_scaled_background()
        np.testing.assert_allclose(scaled, c_bg * 204.0 / t_bg, atol=1e-6)
        self.assertLess(scaled[e > 1000].mean(), 0.5)  # the failure gave about 17 counts per channel
        self.assertGreater(window.spin_bg_scale.value(), 0.0)
        self.assertEqual(window.ai_table.item(0, 0).text(), PURIFIED_U)
        self.assertGreater(float(window.ai_table.item(0, 1).text().rstrip("%")), 80.0)
        self.assertEqual(window.cand_table.item(0, 0).text(), "Th-234 (U-238 series)")


class LowEnergyPeaks(unittest.TestCase):
    def test_are_not_evidence(self):
        self.assertIsNone(identify_peak(29.6))
        self.assertEqual(score_isotopes([29.6], [54]), [])
        scores = {r["isotope"]: r["confidence"] for r in score_isotopes([29.6, 94.1], [54, 122])}
        self.assertLess(scores.get("Xe-133", 0.0), 50.0)


class LowPeakOfUraniumAndThorium(unittest.TestCase):
    """Peaks (keV: height) taken from the real spectra."""
    URANIUM = {65.4: 550, 94.1: 1000, 186.0: 170}
    THORIUM = {65.4: 1774, 241.7: 1000, 334.9: 286, 582.4: 152, 917.6: 71}

    @staticmethod
    def score(peaks, iso):
        found = {r["isotope"]: r["confidence"] for r in score_isotopes(list(peaks), list(peaks.values()))}
        return found.get(iso, 0.0)

    def test_is_not_americium_or_thallium(self):
        for peaks in (self.URANIUM, self.THORIUM, {63.0: 27, 98.9: 33}):  # the last one, seen in the app
            for iso in ("Am-241", "Tl-201"):
                self.assertLess(self.score(peaks, iso), 50.0)

    def test_americium_is_still_found(self):
        for energy in (59.5, 62.5):  # exact, and with the offset of a real detector
            self.assertGreaterEqual(self.score({energy: 500}, "Am-241"), 50.0)
            for base in (self.URANIUM, self.THORIUM):
                peaks = {energy: 5000, **{e: h for e, h in base.items() if e != 65.4}}
                self.assertGreaterEqual(self.score(peaks, "Am-241"), 50.0)


class Storage(unittest.TestCase):
    def test_one_background_per_device(self):
        e = np.linspace(5, 2800, 1024)
        B.save_background(B.Background(e, np.ones(1024), 3600.0, "TEST-1", 1.0))
        self.assertIsNone(B.load_background("TEST-2"))
        stored = B.load_background("TEST-1")
        np.testing.assert_allclose(stored.energies, e)
        self.assertTrue(stored.is_old())
        self.assertFalse(stored.same_calibration(e + 10))


if __name__ == "__main__":
    unittest.main()
