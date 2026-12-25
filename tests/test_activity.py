"""Activity of the sources and its page. Run with: python -m unittest discover tests"""
import csv
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet import activity as act  # noqa: E402
from gammanet.activity_page import GeometryDialog, amount  # noqa: E402
from gammanet.background import fwhm_kev  # noqa: E402
from gammanet.spectra import Spectrum  # noqa: E402

ENERGIES = -5.0 + 2.75 * np.arange(1024)
BACKGROUND = 0.03 * np.exp(-ENERGIES.clip(0) / 300.0)   # cps per channel
RA, TH = "Serie Ra-226", "Serie Th-232"
SERIAL = "RC-110-000001"
TRUE = act.Geometry("true", SERIAL, [act.Point("K-40", 1460.8, 0.002, 0.001, 0.001, 0.001)])


def rates(sources):
    """Counts per second and channel of {source: Bq}, only with the peaks, for a detector like TRUE."""
    out = np.zeros(len(ENERGIES))
    for source, bq in sources.items():
        for energy, share, *_ in act.SOURCES[source].lines + act.SOURCES[source].others:
            sigma = float(fwhm_kev(energy)) / 2.355
            area = bq * share * float(TRUE.efficiency([energy])[0][0])
            out += area * 2.75 / (sigma * math.sqrt(2 * math.pi)) * np.exp(-0.5 * ((ENERGIES - energy) / sigma) ** 2)
    return out


def measured(sources, seconds=20000.0, seed=1):
    """Arguments of measure() after the lines."""
    rng = np.random.default_rng(seed)
    background = rng.poisson(BACKGROUND * 4 * seconds) / 4.0
    return ENERGIES, rng.poisson((BACKGROUND + rates(sources)) * seconds).astype(float), seconds, background, 0.25


def lines(source, bq, **kw):
    return act.measure(source, act.SOURCES[source].lines, *measured({source: bq}, **kw))


class Summing(unittest.TestCase):
    def test_loss_grows_with_the_efficiency(self):
        near, far = (act.summing_loss("Eu-152", 1408.0, e, 0) for e in (0.0028, 0.00028))
        self.assertAlmostEqual(near, 0.169)
        self.assertAlmostEqual(far, 0.0169)
        self.assertEqual(act.summing_loss("Cs-137", 661.7, 0.1, 0), 0.0)    # a single photon
        self.assertEqual(act.summing_loss("Eu-152", 1408.0, 1.0, 1), act.MAX_SUMMING)

    def test_every_line_of_the_table_is_measured(self):
        for source, crystals in act.SUMMING.items():
            for table in crystals:
                self.assertLessEqual(set(table), {line[0] for line in act.SOURCES[source].lines}, source)

    def test_calibration_and_activity_undo_the_same_loss(self):
        energy, bq, efficiency = 1274.5, 1000.0, 0.0031
        seen = efficiency * (1 - act.summing_loss("Na-22", energy, efficiency, 0))
        line = act.Line(energy, 0.9994, 0.05, bq * 0.9994 * seen, 0.01, 0.01, 1.0)
        geometry = act.Geometry("jar", "RC-110-1", act.calibrate("Na-22", bq, 0.02, [line], crystal=0))
        self.assertAlmostEqual(geometry.points[0].efficiency, efficiency, delta=1e-6)
        result = act.activity("Na-22", geometry, [line])
        self.assertAlmostEqual(result.value, bq, delta=0.01 * bq)
        self.assertAlmostEqual(result.summing, 0.067, delta=0.002)


class Calculation(unittest.TestCase):
    def geometry(self, source="K-40", bq=3000.0):
        return act.Geometry("jar", SERIAL, act.calibrate(source, bq, 0.02, lines(source, bq)))

    def test_efficiency_of_a_known_source(self):
        g = self.geometry()
        self.assertEqual(len(g.points), 1)
        self.assertAlmostEqual(g.points[0].efficiency / 0.002, 1.0, delta=0.06)
        efficiency, covariance = g.efficiency([1460.8, 661.7, 59.5])
        self.assertAlmostEqual(efficiency[0] / g.points[0].efficiency, 1.0, delta=0.01)
        error = np.sqrt(np.diag(covariance))
        self.assertTrue(error[0] < error[1] < error[2])   # it grows with the distance to the energy measured

    def test_more_sources_reduce_the_error(self):
        g = self.geometry()
        before = g.efficiency([661.7])[1][0, 0]
        g.add(act.calibrate("Cs-137", 1000.0, 0.03, lines("Cs-137", 1000.0)))
        self.assertLess(g.efficiency([661.7])[1][0, 0], before / 2)
        self.assertEqual(g.sources, ["K-40", "Cs-137"])
        g.add(act.calibrate("Cs-137", 1000.0, 0.03, lines("Cs-137", 1000.0, seed=2)))   # it takes the place of the first
        self.assertEqual(len(g.points), 2)

    def test_activity_of_each_source(self):
        real = {RA: 900.0, "K-40": 2500.0, "Cs-137": 700.0}
        for source, bq in real.items():
            a = act.activities([source], [source], self.geometry(), *measured({source: bq}, seed=3))[source]
            self.assertLess(abs(a.value - bq), 2 * a.error, source)
            self.assertLess(a.error, 0.35 * bq)
            self.assertTrue(a.consistent)

    def test_not_detected(self):
        a = act.activities(["Cs-137"], [], self.geometry(), *measured({}))["Cs-137"]
        self.assertTrue(a is None or a.value is None and 0 < a.limit < 200)

    def test_lines_of_another_source(self):
        # Radium has a line next to that of K-40: it matters if there is a lot of radium, and not if there is little
        both = [RA, "K-40"]
        out = act.activities(both, both, self.geometry(), *measured({RA: 5000.0, "K-40": 500.0}))
        self.assertIsNone(out["K-40"])
        self.assertAlmostEqual(out[RA].value / 5000.0, 1.0, delta=0.35)
        out = act.activities(both, both, self.geometry(), *measured({RA: 300.0, "K-40": 9000.0}))
        self.assertLess(abs(out["K-40"].value - 9000.0), 2 * out["K-40"].error)

    def test_lines_that_do_not_agree(self):
        spectrum = list(measured({RA: 900.0}))
        g = act.Geometry("jar", SERIAL, [act.Point("K-40", 1460.8, 0.002, 0.02, 0.02, 0.05)])
        lead = np.where(ENERGIES < 480, 0.15, 1.0)   # as if a shield had stopped the low energies
        spectrum[1], spectrum[3] = spectrum[1] * lead, spectrum[3] * lead
        self.assertFalse(act.activities([RA], [RA], g, *spectrum)[RA].consistent)

    def test_known_amounts(self):
        self.assertAlmostEqual(act.KCL_BQ_PER_G, 16.6, delta=0.1)
        self.assertAlmostEqual(act.decayed(100.0, "Cs-137", 10976), 50.0)
        self.assertAlmostEqual(act.UNITS["µCi"], 37000.0)

    def test_every_crystal_has_a_curve(self):
        for curve in act.CURVES:
            self.assertEqual(len(curve), len(act.CURVE_KEV))
        self.assertEqual([act.Geometry("", s).crystal for s in ("RC-110-1", "RC-102-1", "RC-103G-1", "RC-103-1")], [0, 1, 2, 1])
        self.assertTrue(set(act.SOURCES) <= set(C.app.Network(C.app.NETWORK_PATH).labels))

    def test_text_of_an_activity(self):
        self.assertEqual(amount(966.1, 185.5), "970 ± 190 Bq")
        self.assertEqual(amount(8051.0, 1546.0), "8.1 ± 1.5 kBq")
        self.assertEqual(amount(3.14159, 0.05), "3.142 ± 0.050 Bq")
        self.assertEqual(amount(37.52), "38 Bq")


class Page(RegionsCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, GAMMANET_CONFIG_DIR=self.folder)   # nor the geometries
        patch.start()
        self.addCleanup(patch.stop)
        self.act = self.window.activity_page
        self.window.btn_activity.click()

    def open(self, sources, background=True, serial=SERIAL):
        _, counts, seconds, _, _ = measured(sources)
        spectrum = Spectrum(ENERGIES, counts, seconds, "Test", serial)
        if background:
            rng = np.random.default_rng(9)
            spectrum.background = Spectrum(ENERGIES, rng.poisson(BACKGROUND * 80000).astype(float), 80000.0, "Background", serial)
        self.window._predict = lambda *_: [(label, 99.0, 0.3) for label in sources]
        self.window._show_spectrum(spectrum)

    def dialog(self, name="jar", grams=180.0):
        dialog = GeometryDialog(self.act.sample, self.act.geometries, self.act.geometry)
        self.addCleanup(dialog.deleteLater)
        dialog.cmb_name.setCurrentText(name)
        dialog.spin_amount.setValue(grams)
        return dialog

    def calibrate(self):
        self.open({"K-40": 180 * act.KCL_BQ_PER_G})
        dialog = self.dialog()
        with mock.patch("gammanet.activity_page.GeometryDialog", return_value=dialog), \
                mock.patch.object(dialog, "exec", side_effect=lambda: dialog.accept() or 1):
            self.act.btn_first.click()

    def rows(self):
        return [[self.act.table.item(r, c).text() for c in range(3)] for r in range(self.act.table.rowCount())]

    def test_what_it_needs(self):
        self.assertIn("No spectrum", self.act.empty.title.text())
        self.open({RA: 900}, background=False)
        self.assertIn("Background", self.act.empty.title.text())
        self.open({RA: 900})
        self.assertIs(self.window.pages.currentWidget(), self.act)
        self.assertIn("reference source", self.act.empty.title.text())
        self.assertFalse(self.act.btn_first.isHidden())

    def test_calibrate_and_measure(self):
        self.calibrate()
        self.assertEqual(self.act.stack.currentIndex(), 1)
        self.open({RA: 900})
        (name, activity, per_kg), = self.rows()
        self.assertEqual((name, per_kg), ("Ra-226 series", "–"))
        self.assertIn("±", activity)
        self.act.spin_mass.setValue(100.0)
        self.assertIn("kBq", self.rows()[0][2])
        self.assertGreater(self.act.lines_table.rowCount(), 1)
        self.assertEqual([g.name for g in act.load_geometries()], ["jar"])   # they are there the next time
        self.open({RA: 900}, serial="RC-102-000001")
        self.assertIn("another detector", self.act.lbl_warning.text())

    def test_sources_and_csv(self):
        self.calibrate()
        self.open({"Cs-137": 700})
        self.act.add_source("Zn-65")
        self.assertEqual(len(self.rows()), 2)
        self.act.table.selectRow(1)
        self.act.btn_remove.click()
        self.assertEqual(len(self.rows()), 1)
        self.act._fill_menu()
        self.assertNotIn("Cs-137", [action.text() for action in self.act.menu.actions()])
        self.act.btn_auto.click()
        self.assertTrue(self.act.automatic)
        path = os.path.join(self.folder, "activity.csv")
        with mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path, "")):
            self.window.btn_activity_csv.click()
        with open(path, newline="", encoding="utf-8") as f:
            row, = csv.DictReader(f)
        self.assertAlmostEqual(float(row["Activity (Bq)"]) / 700, 1.0, delta=0.35)
        self.window._on_setting_changed("language", "es")
        self.assertIn("Calibrada con", self.act.lbl_geometry.text())

    def test_the_dialog_does_not_accept_mistakes(self):
        self.open({"K-40": 3000})
        dialog = self.dialog()
        self.assertEqual(dialog.cmb_source.currentData(), "K-40")
        self.assertTrue(dialog.btn_save.isEnabled())
        self.assertFalse(dialog.chk_date.isEnabled())
        dialog.spin_amount.setValue(0.01)   # more counts than photons
        self.assertFalse(dialog.btn_save.isEnabled())
        dialog.spin_amount.setValue(180.0)
        dialog.cmb_name.setCurrentText(" ")
        self.assertFalse(dialog.btn_save.isEnabled())
        dialog.cmb_name.setCurrentText("jar")
        dialog.cmb_source.setCurrentIndex(dialog.cmb_source.findData("Am-241"))   # it is not there
        self.assertFalse(dialog.btn_save.isEnabled())

    def test_date_of_the_certificate(self):
        self.open({"Cs-137": 700})
        dialog = self.dialog()
        dialog.spin_amount.setValue(1000.0)
        self.assertAlmostEqual(dialog.activity(), 1000.0)
        dialog.chk_date.setChecked(True)
        dialog.date.setDate(dialog.date.date().addDays(-10976))
        self.assertAlmostEqual(dialog.activity(), 500.0, delta=1.0)

    def test_delete_and_files_that_cannot_be_read(self):
        self.calibrate()
        with mock.patch("gammanet.activity_page.QMessageBox.question", return_value=C.app.QMessageBox.StandardButton.Yes):
            self.act.btn_delete.click()
        self.assertEqual((self.act.geometry, act.load_geometries()), (None, []))
        for text in ("", "[]", '{"geometries": [{"name": "x"}, 3]}', '{"geometries": 5}'):
            with open(os.path.join(self.folder, "geometries.json"), "w", encoding="utf-8") as f:
                f.write(text)
            self.assertEqual(act.load_geometries(), [])


if __name__ == "__main__":
    unittest.main()
