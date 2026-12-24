"""Energy calibration with known sources. Run with: python -m unittest discover tests"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]

import common as C  # noqa: E402
from gammanet import calibration, i18n  # noqa: E402
from gammanet.background import fwhm_kev  # noqa: E402

CHANNELS = np.arange(1024.0)
REAL = 5.0 + 2.40 * CHANNELS + 3.5e-4 * CHANNELS ** 2


def spectrum(*sources, height=2000.0, seed=1):
    """Counts of a detector whose real energies are REAL."""
    ideal = 20000.0 * np.exp(-REAL / 250.0) + 20.0
    for source in sources:
        for energy in sum(calibration.SOURCES[source], ()):
            ideal += height * np.exp(-0.5 * ((REAL - energy) / (fwhm_kev(energy) / 2.355)) ** 2)
    counts = np.random.default_rng(seed).poisson(ideal).astype(float)
    counts[-4:] = 0
    return counts


class Fit(unittest.TestCase):
    def test_each_source_corrects_a_device_that_reads_high(self):
        device = REAL * 1.02
        for source in calibration.SOURCES:
            found = calibration.calibrate(device, spectrum(source), [source])
            if source == "Am-241":  # its only line is too low
                self.assertIsNone(found)
                continue
            self.assertEqual((found.missing, found.doubtful), ([], False), source)
            self.assertGreater(found.error("before"), 1.5)
            self.assertLess(found.error("after"), 0.4)
            a0, a1, a2 = found.coefficients
            corrected = a0 + a1 * CHANNELS + a2 * CHANNELS ** 2
            inside = (REAL > 100) & (REAL < 1500)
            self.assertLess((np.abs(corrected - REAL) / np.maximum(2.5, 0.012 * REAL))[inside].max(), 1.0, source)

    def test_kind_of_correction(self):
        kinds = {("Th-232",): "curve", ("Ra-226",): "line", ("Eu-152",): "line", ("Cs-137",): "gain",
                 ("Co-60",): "gain", ("Am-241", "Cs-137"): "gain", ("Am-241", "Cs-137", "Co-60"): "line"}
        for sources, kind in kinds.items():
            self.assertEqual(calibration.calibrate(REAL * 1.01, spectrum(*sources), sources).kind, kind, sources)

    def test_curvature_is_corrected_with_thorium(self):
        device = REAL + 25.0 * (REAL / 2614.0) ** 2
        found = calibration.calibrate(device, spectrum("Th-232"), ["Th-232"])
        a0, a1, a2 = found.coefficients
        self.assertLess(np.abs(a0 + a1 * CHANNELS + a2 * CHANNELS ** 2 - REAL)[20:950].max(), 5.0)

    def test_lines_that_another_source_hides_are_left_out(self):
        lines = calibration.lines_for(["Th-232", "Ra-226"])
        self.assertNotIn(("Th-232", 238.6), lines)
        self.assertNotIn(("Ra-226", 609.3), lines)
        self.assertIn(("Th-232", 2614.5), lines)

    def test_without_the_source(self):
        for source in calibration.SOURCES:
            found = calibration.calibrate(REAL, spectrum(), [source])
            self.assertTrue(found is None or found.doubtful, source)

    def test_wrong_source_is_doubtful(self):
        found = calibration.calibrate(REAL, spectrum("Ra-226"), ["Th-232"])
        self.assertTrue(found is None or found.doubtful)


class Window(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()  # the user's files are neither read nor changed
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(folder.name, "settings.json")),
                      mock.patch.object(C.app, "user_data_dir", return_value=folder.name)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(i18n.set_language, "en")
        self.folder = folder.name
        self.qt = C.app.QApplication.instance() or C.app.QApplication([])
        self.window = C.app.GammaSpecApp()
        self.addCleanup(self.window.close)
        self.window.worker = mock.Mock(simulate=False)
        self.window.on_new_spectrum(REAL * 1.02, spectrum("Cs-137"), 600.0)

    def calibrate(self, source, accept=True):
        def answer(dialog):
            dialog.boxes[source].setChecked(True)
            self.dialog = dialog
            return accept
        with mock.patch.object(C.app.CalibrationDialog, "exec", answer):
            self.window.calibrate_energy()

    def test_apply_and_restore(self):
        w = self.window
        self.calibrate("Cs-137", accept=False)
        self.assertIsNone(w.custom_cal_coeffs)
        self.calibrate("Cs-137")
        self.assertLess(abs(np.interp(np.interp(661.7, REAL, CHANNELS), CHANNELS, w.last_energies) - 661.7), 2.0)
        np.testing.assert_allclose(w.device_energies, REAL * 1.02)
        with open(os.path.join(self.folder, "calibration.json"), encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual((saved["sources"], saved["kind"]), (["Cs-137"], "gain"))
        first = w.custom_cal_coeffs
        self.calibrate("Cs-137")  # from the device again, not on top of the other
        self.assertEqual(w.custom_cal_coeffs, first)
        with mock.patch.object(C.app.QMessageBox, "information"):
            w.reset_calibration()
        self.assertIsNone(w.custom_cal_coeffs)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "calibration.json")))

    def test_dialog(self):
        for language in ("en", "es"):
            i18n.set_language(language)
            dialog = C.app.CalibrationDialog(REAL * 1.02, spectrum("Th-232"), ["Serie Th-232", "Uranio purificado (sin Ra)"])
            self.addCleanup(dialog.deleteLater)
            self.assertEqual((dialog.chosen(), dialog.table.rowCount(), dialog.btn_apply.isEnabled()), ("Th-232", 4, True))
            dialog.boxes["Cs-137"].setChecked(True)  # one at a time, and nothing of the previous one is left
            self.assertEqual((dialog.chosen(), dialog.table.rowCount(), dialog.btn_apply.isEnabled()), ("Cs-137", 0, False))
            self.assertTrue(dialog.lbl_result.text())
            self.assertNotIn("Am-241", dialog.boxes)  # its line is too low
        dialog = C.app.CalibrationDialog(REAL, spectrum())
        self.addCleanup(dialog.deleteLater)
        self.assertEqual((dialog.chosen(), dialog.btn_apply.isEnabled(), dialog.lbl_result.text()), (None, False, ""))


if __name__ == "__main__":
    unittest.main()
