"""Composition of a spectrum and its page. Run with: python -m unittest discover tests"""
import csv
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet.composition import Shapes  # noqa: E402
from gammanet.paths import SHAPES_PATH  # noqa: E402
from gammanet.spectra import Spectrum  # noqa: E402

SHAPES = Shapes(SHAPES_PATH)
ENERGIES = -5.0 + 2.75 * np.arange(1024)
EDGES = np.append(ENERGIES - 1.375, ENERGIES[-1] + 1.375)
RA, TH = "Serie Ra-226", "Serie Th-232"


def seen(label, counts, crystal=0, variants=(0, 3, 5)):
    """A source as a detector sees it, which is not exactly the one that the fit expects."""
    rows = np.flatnonzero((SHAPES.names == label) & (SHAPES.crystals == crystal))[list(variants)]
    out = SHAPES.seen(SHAPES.shapes[rows], np.maximum(EDGES, 1.0), (8.9, 2.0, 0.004, -3.0)).sum(0)
    return counts * out / out[ENERGIES > 45].sum()   # the range of the fit


BACKGROUND = 2e4 * np.exp(-ENERGIES.clip(0) / 250.0) / 100 + seen("K-40", 3000)


class Fit(unittest.TestCase):
    def fit(self, sources, labels=None, serial="RC-110-1", seed=1, **kw):
        rng = np.random.default_rng(seed)
        counts = rng.poisson(BACKGROUND + sum(seen(label, n, **kw) for label, n in sources.items())).astype(float)
        background = rng.poisson(4 * BACKGROUND) / 4.0
        return SHAPES.fit(ENERGIES, counts, list(sources) if labels is None else labels, background, 0.25, serial)

    def test_two_sources(self):
        real = {RA: 20000, TH: 12000}
        c = self.fit(real)
        self.assertEqual([part.label for part in c.parts], [RA, TH])
        for part in c.parts:
            self.assertLess(abs(part.counts - real[part.label]), 2 * part.error)
        # They can be mistaken for each other, but not for the background
        self.assertAlmostEqual(sum(part.counts for part in c.parts), sum(real.values()), delta=0.08 * sum(real.values()))
        self.assertAlmostEqual(c.resolution, 8.9, delta=0.6)
        self.assertGreater(c.explained, 0.97)
        self.assertEqual(c.unexplained(), [])
        self.assertAlmostEqual(c.model.sum() / c.total, 1.0, delta=0.02)

    def test_a_source_that_is_missing_and_one_too_many(self):
        c = self.fit({TH: 12000, "Cs-137": 6000}, [TH])
        self.assertTrue(any(abs(energy - 662) < 30 for energy, _ in c.unexplained()))
        c = self.fit({TH: 12000}, [TH, "Co-60"])
        self.assertFalse(next(part for part in c.parts if part.label == "Co-60").detected)

    def test_only_background_and_too_few_counts(self):
        c = self.fit({})
        self.assertEqual(c.parts, [])
        self.assertAlmostEqual(c.background.counts / c.total, 1.0, delta=0.05)
        self.assertIsNone(SHAPES.fit(ENERGIES, np.zeros(1024), [RA], BACKGROUND, 1.0))

    def test_unknown_detector(self):
        c = self.fit({"Cs-137": 15000}, serial="", crystal=2)
        self.assertGreater(c.explained, 0.97)
        self.assertGreater(c.parts[0].counts, 12000)

    def test_every_class_has_shapes(self):
        labels = set(C.app.Network(C.app.NETWORK_PATH).labels) - {"Emisor gamma desconocido"}
        self.assertEqual(set(SHAPES.labels), labels)
        self.assertTrue(np.isfinite(SHAPES.shapes).all())


class Page(RegionsCase):
    def setUp(self):
        super().setUp()
        self.comp = self.window.composition_page
        self.window.btn_composition.click()

    def open(self, sources, background=True):
        rng = np.random.default_rng(2)
        counts = rng.poisson(BACKGROUND + sum(seen(label, n) for label, n in sources.items())).astype(float)
        spectrum = Spectrum(ENERGIES, counts, 600.0, "Test", "RC-110-000001")
        if background:
            spectrum.background = Spectrum(ENERGIES, rng.poisson(4 * BACKGROUND).astype(float), 2400.0, "Background", "RC-110-000001")
        self.window._predict = lambda *_: [(label, 99.0, 0.3) for label in sources]
        self.window._show_spectrum(spectrum)

    def names(self):
        return [self.comp.table.item(row, 0).text() for row in range(self.comp.table.rowCount())]

    def test_what_it_needs(self):
        self.assertIn("No spectrum", self.comp.lbl_empty_title.text())
        self.open({RA: 20000}, background=False)
        self.assertIsNone(self.comp.result)
        self.assertIn("Background", self.comp.lbl_empty_title.text())

    def test_sources_of_the_result_and_of_the_user(self):
        self.open({RA: 20000, TH: 12000})
        self.assertIs(self.window.pages.currentWidget(), self.comp)
        self.assertEqual(self.names(), ["Ra-226 series", "Th-232 series", "Background"])
        self.assertFalse(self.comp.btn_remove.isEnabled() or self.comp.btn_auto.isEnabled())
        self.comp.table.selectRow(1)
        self.comp.btn_remove.click()
        self.assertEqual(self.names(), ["Ra-226 series", "Background"])
        self.comp._fill_menu()
        self.assertIn("Th-232 series", [action.text() for action in self.comp.menu.actions()])
        self.assertNotIn("Ra-226 series", [action.text() for action in self.comp.menu.actions()])
        self.comp.add_source("Co-60")
        self.assertIn("Co-60", self.names())
        self.comp.btn_auto.click()
        self.assertEqual(len(self.names()), 3)
        self.comp.chk_log.setChecked(False)

    def test_it_says_the_same_as_the_page_analysis(self):
        self.open({RA: 20000})
        summary = self.window.summary_page
        for sources, left in (({RA: 20000}, False), ({RA: 20000, "Cs-137": 1500}, True)):
            self.open(sources)
            self.window._predict = lambda *_: [(RA, 99.0, 0.3)]     # the caesium is not among the sources
            self.window.refresh_display(force_peaks=True)
            self.comp.show_sample(self.window._sample())
            self.window._update_summary()
            summary.refresh()
            self.assertGreater(self.comp.result.explained, 0.97)      # a small excess is also told
            self.assertEqual(self.comp.lbl_fit.text(), "Significant residuals" if left else "Acceptable fit")
            self.assertEqual(summary.lbl_state.text() == "Significant residuals", left)
        self.assertEqual(self.comp.lbl_fit.property("state"), "medium")

    def test_a_measurement_is_not_fitted_all_the_time(self):
        self.open({RA: 20000})
        sample = self.comp.sample
        sample.live = True
        with mock.patch.object(self.comp.shapes, "fit", wraps=self.comp.shapes.fit) as fit:
            for _ in range(5):
                self.comp.show_sample(sample)
            self.assertEqual(fit.call_count, 0)
            self.assertTrue(self.comp._timer.isActive())  # the last data will not be lost
            sample.live = False
            self.comp.show_sample(sample)
            self.assertEqual(fit.call_count, 1)
            self.assertFalse(self.comp._timer.isActive())

    def test_save_and_language(self):
        self.open({RA: 20000})
        path = os.path.join(self.folder, "composition.csv")
        with mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path, "")):
            self.window.btn_composition_csv.click()
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["Detected"] for row in rows], ["yes", "yes"])
        self.window._on_setting_changed("language", "es")
        self.assertEqual(self.names(), [RA, "Fondo"])


if __name__ == "__main__":
    unittest.main()
