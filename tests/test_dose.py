"""Shielding and dose, and its page. Run with: python -m unittest discover tests"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_activity import SERIAL, lines  # noqa: E402
from test_professional import file_spectrum  # noqa: E402
from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet import activity as act  # noqa: E402
from gammanet.dose import LEAST, Shields  # noqa: E402
from gammanet.dose_page import dose_text, thickness_text  # noqa: E402
from gammanet.paths import SHIELDS_PATH  # noqa: E402

SHIELDS = Shields(SHIELDS_PATH)


class Calculation(unittest.TestCase):
    def test_known_dose_rates(self):
        # H*(10) at 1 m, µSv/h for each MBq, from published tables
        for source, known in (("Cs-137", 0.0927), ("Co-60", 0.354), ("I-131", 0.0659), ("Tc-99m", 0.0216)):
            self.assertAlmostEqual(SHIELDS.rate(source, 1e6, 100.0) / known, 1.0, delta=0.04, msg=source)

    def test_known_thicknesses_of_lead(self):
        # Broad beam with the buildup factors of ANSI/ANS-6.4.3
        self.assertAlmostEqual(SHIELDS.thickness("Cs-137", "Lead", 0.5), 0.77, delta=0.05)
        self.assertAlmostEqual(SHIELDS.thickness("Cs-137", "Lead", 0.1), 2.35, delta=0.12)

    def test_distance(self):
        near, far = (SHIELDS.rate("Co-60", 1e6, cm) for cm in (10.0, 100.0))
        self.assertAlmostEqual(near / far, 100.0, delta=1.0)
        self.assertLess(SHIELDS.rate("Am-241", 1e6, 10000.0), 1e-4 * SHIELDS.rate("Am-241", 1e6, 100.0))   # the air also counts

    def test_a_thicker_shield_never_lets_more_through(self):
        for source in SHIELDS.sources:
            for material in SHIELDS.materials[:-1]:
                before = 1.0
                for i in range(25):
                    now = SHIELDS.transmission(source, material, 0.02 * 1.4 ** i)
                    # A thin layer of something light sends forward a few photons more than it stops
                    self.assertLessEqual(now, before + 0.02, (source, material, i))
                    before = now

    def test_thickness_is_the_inverse(self):
        for material in SHIELDS.materials[:-1]:
            for share in (0.5, 0.01, 2 * LEAST):
                cm = SHIELDS.thickness("Serie Ra-226", material, share)
                self.assertAlmostEqual(SHIELDS.transmission("Serie Ra-226", material, cm) / share, 1.0, delta=1e-3)
        self.assertEqual(SHIELDS.thickness("Cs-137", "Lead", 1.5), 0.0)
        self.assertIsNone(SHIELDS.thickness("Cs-137", "Lead", LEAST / 2))


class Page(RegionsCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, GAMMANET_CONFIG_DIR=self.folder)
        patch.start()
        self.addCleanup(patch.stop)
        self.dose = self.window.dose_page
        self.window.btn_dose.click()

    def test_without_a_spectrum(self):
        bare, rate = self.dose.rates
        self.assertLess(rate, bare)
        self.assertTrue(self.dose.btn_measured.isHidden())
        self.assertEqual(self.dose.table.rowCount(), len(self.dose.materials))
        self.dose.spin_thickness.setValue(0)
        self.assertEqual(*self.dose.rates)
        self.dose.spin_thickness.setValue(9999)
        self.assertFalse(self.dose.lbl_thick.isHidden())   # more than the distance
        self.assertIn("<", self.dose.lbl_rate.text())
        self.dose.spin_activity.setValue(0)
        self.assertEqual(self.dose.lbl_rate.text(), "–")

    def test_every_source_and_material(self):
        for combo in (self.dose.cmb_source, self.dose.cmb_material):
            for i in range(combo.count()):
                combo.setCurrentIndex(i)
                self.assertNotIn("nan", self.dose.lbl_rate.text())
        self.dose.table.selectRow(2)
        self.assertEqual(self.dose.cmb_material.currentIndex(), 2)

    def test_activity_of_the_spectrum(self):
        act.save_geometries([act.Geometry("jar", SERIAL, act.calibrate("Cs-137", 1000.0, 0.02, lines("Cs-137", 1000.0)))])
        self.window.activity_page.geometries = None   # read them again
        self.window._predict = lambda *_: [("Serie Ra-226", 99.0, 0.3)]
        self.window._show_spectrum(file_spectrum({"Serie Ra-226": 3000}))
        self.window.btn_dose.click()
        self.assertFalse(self.dose.btn_measured.isHidden())
        self.dose.btn_measured.click()
        self.assertEqual(self.dose.cmb_source.currentData(), "Serie Ra-226")
        value = self.dose.spin_activity.value() * self.dose.cmb_unit.currentData()
        self.assertAlmostEqual(value / 3000, 1.0, delta=0.35)

    def test_texts(self):
        self.assertEqual(dose_text(1500.0), "1.50 mSv/h")
        self.assertEqual(dose_text(0.0123), "12.3 nSv/h")
        self.assertEqual(thickness_text(0.77), "7.7 mm")
        self.assertEqual(thickness_text(None), "–")


if __name__ == "__main__":
    unittest.main()
