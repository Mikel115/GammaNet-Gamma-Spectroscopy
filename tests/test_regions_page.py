"""Page of the regions of interest. Run with: python -m unittest discover tests"""
import csv
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench"), os.path.join(REPO, "tests")]

import common as C  # noqa: E402
from gammanet import i18n  # noqa: E402
from gammanet.spectra import Spectrum  # noqa: E402
from test_regions import E, spectrum  # noqa: E402


class RegionsCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()  # the user's settings.json is neither read nor changed
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        patch = mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(folder.name, "settings.json"))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(i18n.set_language, "en")
        self.qt = C.app.QApplication.instance() or C.app.QApplication([])
        self.window = C.app.GammaSpecApp()
        self.addCleanup(self.window.close)
        self.page = self.window.regions_page

    def open(self, peaks, seed=1):
        counts = np.append(np.random.default_rng(seed).poisson(spectrum(peaks)).astype(float), [0.0] * 4)
        energies = np.append(E, E[-1] + 3.0 * np.arange(1, 5))
        self.window._show_spectrum(Spectrum(energies, counts, 100.0, "Test"))

    def lines(self):
        return [self.page.table.item(r, 1).text() for r in range(self.page.table.rowCount())]


class Page(RegionsCase):
    def test_the_compton_edge_has_the_same_name_everywhere(self):
        self.window._predict = lambda *_: [("K-40", 99.0, 0.3)]
        self.window.btn_regions.click()
        self.open([(1167.0, 3000), (1460.8, 6000)])
        for language, name in (("en", "Compton edge"), ("es", "Borde Compton")):
            self.window._on_setting_changed("language", language)
            self.assertEqual([self.window.table.item(r, 3).text() for r in range(self.window.table.rowCount())], [name, "K-40 (1461)"])
            self.assertEqual([peak[2] for peak in self.window._peaks], [name, "K-40"])
            self.window._update_regions()
            self.assertEqual(self.lines(), [name, "K-40 (1461)"])

    def test_a_region_for_each_peak_while_the_user_changes_none(self):
        self.window.btn_regions.click()
        self.assertIsNone(self.page.analysis)
        self.open([(661.7, 9000)])
        self.assertIs(self.window.pages.currentWidget(), self.page)  # opening a file does not leave it
        self.assertEqual(self.lines(), ["Cs-137 (662)"])
        self.assertIn("cps", self.page.values["rate"].text())
        self.open([(661.7, 9000), (1460.8, 6000)])
        self.assertEqual(self.page.table.rowCount(), 2)
        self.assertFalse(self.page.btn_find.isEnabled())

    def test_a_fit_that_can_tell_nothing_gives_no_numbers(self):
        self.window.btn_regions.click()
        self.open([(661.7, 9000)])
        peak = self.page.fits[0].peaks[0]
        peak.area, peak.area_error, peak.limit = 75742.0, 31720.0, 2000.0
        self.page._fill_table()
        self.page._show_values(self.page.fits[0], peak)
        self.assertEqual([self.page.table.item(0, c).text() for c in (1, 4, 5)], ["Unreliable fit", "–", "–"])
        self.assertEqual((self.page.lbl_line.text(), self.page.values["area"].text()), ("Unreliable fit", "–"))

    def test_add_change_and_remove(self):
        self.open([(661.7, 9000)])
        self.window.btn_regions.click()
        self.page.btn_add.click()
        self.assertTrue(self.page.adding)
        self.page.add_region(1460.8)
        self.assertFalse(self.page.adding or self.page.automatic)
        self.assertEqual((self.page.current, self.lines()[1]), (1, "Not detected"))
        self.assertTrue(self.page.table.item(1, 4).text().startswith("<"))
        self.page._movable.setRegion((1350.0, 1570.0))
        self.assertEqual(self.page.regions[1].low, 1350.0)
        self.open([(1460.8, 6000)])  # the user's regions stay with the next spectrum
        self.assertEqual(self.lines()[0], "Not detected")
        self.assertIn("K-40", self.lines()[1])
        self.page.remove_current()
        self.assertEqual(self.page.table.rowCount(), 1)
        self.page.btn_find.click()
        self.assertIn("K-40", self.lines()[0])
        for _ in range(3):
            self.page.remove_current()
        self.assertEqual(self.page.rows, [])

    def test_a_region_beside_a_strong_peak(self):
        self.open([(609.3, 20000)])
        self.window.btn_regions.click()
        self.page.add_region(661.7)
        self.assertEqual((len(self.page.regions), self.page.table.rowCount()), (1, 2))  # they are fitted together
        self.assertAlmostEqual(self.page._current_energy(), 661.7)
        self.assertEqual(self.page.table.item(self.page.current, 1).text(), "Not detected")
        self.page.remove_current()
        self.assertEqual((len(self.page.regions), self.page.table.rowCount()), (1, 1))

    def test_save_and_language(self):
        self.window.btn_regions.click()
        path = os.path.join(self.folder, "r.csv")
        with mock.patch.object(C.app.QMessageBox, "information") as notice:
            self.window.save_regions()
        notice.assert_called_once()
        self.open([(661.7, 9000)])
        with mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path, "")):
            self.window.save_regions()
        with open(path, newline="", encoding="utf-8") as f:
            row, = csv.DictReader(f)
        self.assertEqual(row["Line"], "Cs-137 (662)")
        self.window._on_setting_changed("language", "es")
        self.assertEqual(self.page.btn_add.text(), "Añadir región")
        self.assertIn(",", self.page.values["center"].text())


if __name__ == "__main__":
    unittest.main()
