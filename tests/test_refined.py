"""Refined peaks, resolution of the detector, and their page. Run with: python -m unittest discover tests"""
import csv
import dataclasses
import os
import sys
import time
import unittest
from unittest import mock

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet import resolution as res  # noqa: E402
from gammanet.composition import Shapes  # noqa: E402
from gammanet.network import edges_of  # noqa: E402
from gammanet.paths import SHAPES_PATH, TAILS_PATH  # noqa: E402
from gammanet.peak_network import Found  # noqa: E402
from gammanet.resolution_dialog import ResolutionDialog  # noqa: E402
from gammanet.sharpen import Resolution, Tails, sharpen  # noqa: E402
from gammanet.spectra import Spectrum  # noqa: E402

TAILS, SHAPES = Tails(TAILS_PATH), Shapes(SHAPES_PATH)
ENERGIES = 5.8 + 2.3735 * np.arange(1020) + 3.4e-4 * np.arange(1020) ** 2
EDGES = edges_of(ENERGIES)
KNOWN = Resolution(8.4, 0.0, 0.015, 0.02)


def lines(places, continuum=2e5, seed=1, resolution=KNOWN, crystal=0):
    """Counts of lines (keV, counts in the peak), with what they leave out of it, over a smooth continuum."""
    seen = np.exp(-ENERGIES / 300.0)
    seen *= continuum / seen.sum()
    blur = np.diff(ndtr((EDGES - TAILS.centres[:, None]) / (resolution.fwhm(TAILS.centres)[:, None] / 2.35482)), axis=1)
    for energy, counts in places:
        seen += counts * np.diff(ndtr((EDGES - energy) / (float(resolution.fwhm(energy)) / 2.35482)))
        seen += counts * TAILS.tails[crystal][np.argmin(np.abs(TAILS.centres - energy))] @ blur
    return np.random.default_rng(seed).poisson(seen).astype(float)


def source(label, percent, counts, crystal=0, seed=1, slope=0.0):
    row = SHAPES.shapes[np.flatnonzero((SHAPES.names == label) & (SHAPES.crystals == crystal))[0]]
    sigma = Resolution(percent, slope).fwhm(SHAPES.centres) / 2.35482
    seen = row @ np.diff(ndtr((EDGES - SHAPES.centres[:, None]) / sigma[:, None]), axis=1)
    return np.random.default_rng(seed).poisson(seen * counts / seen.sum()).astype(float)


class Lines(unittest.TestCase):
    def find(self, places, resolution=KNOWN, **kw):
        return sharpen(TAILS, ENERGIES, lines(places, **kw), resolution, 0)

    def test_two_overlapped_lines(self):
        real = [(911.2, 6000), (969.0, 3800)]
        found = self.find(real).lines
        self.assertEqual(len(found), 2)
        for line, (energy, counts) in zip(found, real):
            self.assertTrue(line.overlapped)
            self.assertLess(abs(line.energy - energy), 4 * line.energy_error)
            self.assertLess(line.energy_error, 10)
            self.assertLess(abs(line.area - counts), 4 * line.area_error)

    def test_one_line_is_not_two_even_if_the_width_is_not_well_known(self):
        for percent in (7.8, 8.4, 9.0):
            counts = lines([(661.7, 20000)], resolution=Resolution(percent))
            found = sharpen(TAILS, ENERGIES, counts, Resolution(8.4, 0.0, 0.07), 0)
            self.assertEqual([round(line.energy / 10) for line in found.lines], [66], percent)

    def test_nothing_in_a_smooth_spectrum(self):
        for seed in range(5):
            self.assertEqual(self.find([], seed=seed).lines, [])

    def test_the_compton_edge_is_not_a_line(self):
        found = self.find([(1460.8, 20000)], continuum=5e4)
        self.assertEqual([round(line.energy / 20) for line in found.lines], [73])

    def test_background_and_few_counts(self):
        background = lines([(1460.8, 8000)], seed=3) * 0.5
        counts = lines([(661.7, 5000)], continuum=1000, seed=4) + lines([(1460.8, 4000)], continuum=1e5, seed=5)
        found = sharpen(TAILS, ENERGIES, counts, KNOWN, 0, background, 0.5).lines
        self.assertEqual([round(line.energy / 10) for line in found], [66])
        self.assertIsNone(sharpen(TAILS, ENERGIES, np.zeros(len(ENERGIES))))


class Detector(unittest.TestCase):
    def test_width_measured_with_known_sources(self):
        for label, name, percent in (("Cs-137", "Cs-137", 7.6), ("Cs-137", "Cs-137", 9.3), ("Co-60", "Co-60", 8.8), ("Serie Ra-226", "Ra-226", 8.8)):
            found = res.measure(TAILS, [name], "RC-110-1", ENERGIES, source(label, percent, 1e6))
            # Where its lines are: far from them, the change with the energy counts too
            energy = res.STRONG[name][-1]
            self.assertLess(abs(found.resolution.fwhm(energy) / Resolution(percent).fwhm(energy) - 1), 3 * found.error, (name, percent))
            self.assertLess(found.error, 0.06)

    def test_another_source_or_few_counts_give_nothing(self):
        self.assertIsNone(res.measure(TAILS, ["Co-60"], "RC-110-1", ENERGIES, source("Cs-137", 8.4, 1e6)))
        self.assertIsNone(res.measure(TAILS, ["Th-232"], "RC-110-1", ENERGIES, source("Serie Th-232", 8.4, 2e4)))


class Page(RegionsCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, {"GAMMANET_CONFIG_DIR": self.folder})
        patch.start()
        self.addCleanup(patch.stop)
        self.page = self.window.refined_page

    def show_spectrum(self, counts, serial="RC-110-000001"):
        energies = np.append(ENERGIES, ENERGIES[-1] + 3.0 * np.arange(1, 5))
        self.window._show_spectrum(Spectrum(energies, np.append(counts, [0.0] * 4), 100.0, "Test", serial))
        self.window.btn_refined.click()

    def test_resolution_is_kept_for_each_detector(self):
        saved = res.Measured("RC-110-000001", 8.8, 0.05, 0.02, 0.02, ["Cs-137"], 1.7e9)
        res.save(saved)
        self.assertEqual(res.load("RC-110-000001"), saved)
        self.assertIsNone(res.load("RC-110-000002"))
        self.assertIsNone(res.load(""))
        path = os.path.join(self.folder, "resolution_RC-110-000001.json")
        for text in ("{", '{"version": 1, "percent": "a"}', "[]"):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            self.assertIsNone(res.load("RC-110-000001"))
        res.delete("RC-110-000001")
        res.delete("RC-110-000001")

    def test_lines_names_file_and_language(self):
        self.window.btn_refined.click()
        self.assertEqual(self.page.stack.currentIndex(), 0)
        self.assertFalse(self.page.can_save())
        self.show_spectrum(lines([(661.7, 9000)]))
        self.assertIs(self.window.pages.currentWidget(), self.page)
        self.assertEqual([self.page.table.item(r, 0).text() for r in range(self.page.table.rowCount())], ["Cs-137 (662)"])
        self.assertIn("Usual", self.page.lbl_resolution.text())
        path = os.path.join(self.folder, "r.csv")
        with mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path, "")):
            self.window.save_refined()
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        row, = [r for r in rows if r["Method"] == "fit"]
        self.assertIn("Cs-137 (662)", [r["Line"] for r in rows if r["Method"] == "network"])
        self.assertEqual((row["Line"], row["Overlapped"]), ("Cs-137 (662)", "no"))
        self.window._on_setting_changed("language", "es")
        self.assertIn("habitual", self.page.lbl_resolution.text())
        self.window._on_setting_changed("theme", "dark")
        self.show_spectrum(np.zeros(len(ENERGIES)))
        self.assertEqual(self.page.stack.currentIndex(), 0)

    def live(self, counts):
        self.page.show_sample(dataclasses.replace(self.page.sample, counts=counts, live=True))

    def wait(self):
        end = time.monotonic() + 20
        while self.page._thread is not None and time.monotonic() < end:
            C.app.QApplication.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.page._thread)

    def test_a_measurement_is_calculated_apart_and_keeps_the_row(self):
        self.show_spectrum(lines([(661.7, 9000), (1460.8, 6000)]))
        row = min(range(len(self.page.found)), key=lambda i: abs(self.page.found[i].energy - 1460.8))
        self.page.network_table.selectRow(row)
        before = self.page.result
        self.live(lines([(661.7, 18000), (1460.8, 12000), (300.0, 20000)]))
        self.assertTrue(self.page._timer.isActive())
        self.page._timer.stop()
        self.page._refresh_apart()
        self.assertIs(self.page.result, before)          # it goes on in the other thread
        self.wait()
        self.assertIsNot(self.page.result, before)
        self.assertAlmostEqual(self.page._network_energy(), 1460.8, delta=15)

    def test_a_possible_single_peak_is_shown_and_saved(self):
        self.show_spectrum(lines([(661.7, 9000)]))
        self.page.sure = lambda: ["Cs-137"]
        found = [Found(640.0, 0.9, 4000.0), Found(684.0, 0.9, 5000.0)]
        with mock.patch.object(self.page.network, "find_in", return_value=found):
            self.page.refresh()
        self.assertEqual([self.page.network_table.item(r, 4).text() for r in range(2)], ["Possible single peak"] * 2)
        path = os.path.join(self.folder, "s.csv")
        self.page.save_csv(path)
        with open(path, newline="", encoding="utf-8") as f:
            self.assertEqual([r["Possible single peak"] for r in csv.DictReader(f) if r["Method"] == "network"], ["yes"] * 2)

    def test_the_sources_come_from_the_identification(self):
        self.show_spectrum(source("Cs-137", 9.0, 3e5))
        self.assertEqual(self.page.sure(), ["Cs-137"])

    def test_an_old_calculation_does_not_replace_another_spectrum(self):
        self.show_spectrum(lines([(661.7, 9000)]))
        self.live(lines([(661.7, 18000)]))
        self.page._refresh_apart()
        self.show_spectrum(lines([(1460.8, 9000)]))
        shown = self.page.result
        self.wait()
        self.assertIs(self.page.result, shown)

    def test_text_of_the_line_stays_in_the_plot(self):
        self.show_spectrum(lines([(661.7, 9000)]))
        view = self.page.plot.getViewBox()
        for left, right, anchor in ((640, 1500, 0), (300, 1000, 0.5), (100, 680, 1)):
            self.page.plot.setXRange(left, right, padding=0)
            text = self.page._items[-1]
            self.assertEqual(text.anchor.x(), anchor)
            self.assertAlmostEqual(text.pos().y(), view.viewRange()[1][1])

    def test_measure_the_resolution(self):
        self.show_spectrum(source("Cs-137", 9.0, 3e5))
        dialog = ResolutionDialog(self.page.tails, self.window._sample(), self.window)
        for box in dialog.boxes.values():
            box.setChecked(False)
        dialog.boxes["Co-60"].setChecked(True)
        self.assertFalse(dialog.btn_save.isEnabled())
        dialog.boxes["Cs-137"].setChecked(True)
        self.assertTrue(dialog.btn_save.isEnabled())
        with mock.patch.object(C.app, "ResolutionDialog", return_value=dialog), \
                mock.patch.object(dialog, "exec", return_value=C.app.QDialog.DialogCode.Accepted):
            self.window.measure_resolution()
        self.assertAlmostEqual(res.load("RC-110-000001").percent, 9.0, delta=0.4)
        self.assertIn("Cs-137", self.page.lbl_resolution.text())

    def test_without_serial_number_there_is_nothing_to_measure(self):
        self.show_spectrum(source("Cs-137", 9.0, 3e5), serial=None)
        with mock.patch.object(C.app.QMessageBox, "information") as notice, mock.patch.object(C.app, "ResolutionDialog") as dialog:
            self.window.measure_resolution()
        notice.assert_called_once()
        dialog.assert_not_called()


if __name__ == "__main__":
    unittest.main()
