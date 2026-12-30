"""Peaks that are not a line of an isotope. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np
from PySide6.QtTest import QTest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet import i18n, phenomena as ph  # noqa: E402

K, CS, AM, CO = (("K-40", 1460.8, "", 1.0), ("Cs-137", 661.7, "", 1.0), ("Am-241", 59.5, "", 1.0), ("Co-57", 122.1, "", 1.0))
RA, PB = ("Ra-226", 186.2, "", 2.0), ("Pb X-ray", 74.9, "", 5.0)


def kinds(peaks, supported=None, serial=""):
    """`peaks`: (keV, height, match)."""
    return [p and p.kind for p in ph.explain(*zip(*peaks), supported, serial)]


class Explain(unittest.TestCase):
    def test_compton_edge(self):   # potassium leaves one at 1167 keV, that was unknown in a real spectrum of 56 hours
        self.assertEqual(kinds([(95, 9788, None), (1167, 1249, None), (1456, 1419, K)]), [None, ph.COMPTON, None])
        self.assertEqual(kinds([(430, 300, None), (661, 1200, CS)]), [ph.COMPTON, None])
        self.assertEqual(kinds([(1167, 1249, None), (1456, 400, K)]), [None, None])       # too high for that line
        self.assertEqual(kinds([(1000, 100, None), (1300, 100, None), (1456, 900, K)]), [None] * 3)
        self.assertEqual(kinds([(1167, 100, None)]), [None])
        # The chains have so many lines that there would be an edge anywhere
        self.assertEqual(kinds([(700, 100, None), (911, 900, ("Ac-228", 911.2, "", 1.0))]), [None, None])

    def test_backscatter(self):
        self.assertEqual(kinds([(229.7, 5122, None), (1456, 1419, K)]), [ph.BACKSCATTER, None])   # the same real spectrum
        ba = ("Ba-133", 302.9, "", 1.0), ("Ba-133", 356.0, "", 1.0)
        self.assertEqual(kinds([(148, 500, None), (303, 700, ba[0]), (356, 2000, ba[1])]), [ph.BACKSCATTER, None, None])   # not an edge
        weak = [(81, 9000, ("Ba-133", 81.0, "", 1.0)), (150, 500, None), (356, 2000, ba[1])]    # a higher line that leaves none
        self.assertEqual(kinds(weak), [None, ph.BACKSCATTER, None])
        # It was named Ra-226, but not if there is radium
        self.assertEqual(kinds([(184, 500, RA), (661, 2000, CS)], {"Cs-137"}), [ph.BACKSCATTER, None])
        self.assertEqual(kinds([(184, 500, RA), (661, 2000, CS)], {"Cs-137", "Ra-226"}), [None, None])
        self.assertEqual(kinds([(184, 500, ("U-235", 185.7, "", 1.0)), (661, 2000, CS)], {"Cs-137", "U-235"}), [None, None])

    def test_escape_depends_on_the_crystal(self):
        gagg, csi = "RC-103G-000001", "RC-110-000001"
        self.assertEqual(kinds([(79, 200, PB), (122, 900, CO)], {"Co-57"}, gagg), [ph.ESCAPE, None])
        self.assertEqual(kinds([(79, 200, PB), (122, 900, CO)], {"Co-57"}, csi), [None, None])
        self.assertEqual(kinds([(79, 200, PB), (122, 900, CO)], {"Co-57"}), [None, None])      # unknown crystal
        self.assertEqual(kinds([(30, 200, None), (59, 900, AM)], {"Am-241"}, csi), [ph.ESCAPE, None])

    def test_xrays_of_the_source(self):
        found = ph.explain([32, 661], [300, 900], [None, CS], {"Cs-137"})[0]
        self.assertEqual((found.kind, found.element), (ph.XRAYS, "Ba"))
        self.assertEqual(kinds([(32, 300, None), (1456, 900, K)], {"K-40"}), [None, None])

    def test_sums(self):
        na = ("Na-22", 511.0, "", 1.0), ("Na-22", 1274.5, "", 1.0)
        peaks = [(511, 9000, na[0]), (1022, 60, ("Pa-234m", 1001.0, "", 21.0)), (1274, 900, na[1]), (1785, 20, None)]
        self.assertEqual(kinds(peaks, {"Na-22"}), [None, ph.SUM, None, ph.SUM])
        self.assertEqual(kinds(peaks[1:2], {"Pa-234m"}), [None])

    def test_every_text(self):
        self.addCleanup(i18n.set_language, "en")
        every = [ph.Phenomenon(kind, (661.7,), 184.3, "Ba") for kind in ph.MISTAKEN] + [ph.Phenomenon(ph.XRAYS, (), 59.3, "W")]
        every += [ph.of_line(match) for match in (("Aniq. e+e-", 511.0, "", 0.0), PB, ("Tl-208", 2103.5, "", 0.0))]
        self.assertIsNone(ph.of_line(K))
        texts = {}
        for language in ("en", "es"):
            i18n.set_language(language)
            texts[language] = [ph.describe(p) for p in every]
            for text in texts[language]:
                self.assertNotRegex(text, r"[{}]")
                self.assertGreater(len(text), 120)
        self.assertFalse(set(texts["en"]) & set(texts["es"]))


class InTheWindow(RegionsCase):
    def test_the_label_of_the_plot_explains_it(self):
        self.window._predict = lambda *_: [("K-40", 99.0, 0.3)]
        self.window.resize(1500, 950)
        self.window.show()
        self.open([(1167.0, 3000), (1460.8, 6000)])
        self.qt.processEvents()
        label = next(item for item in self.window.peak_labels if "Compton" in item.textItem.toPlainText())
        for tip in (label.tip, self.window.table.item(0, 3).toolTip()):
            self.assertIn("1,461 keV", tip)
            self.assertIn("1,243 keV", tip)
        view = self.window.plot_widget
        self.window.grab()      # the labels take their place when they are painted
        at = view.mapFromScene(label.textItem.sceneBoundingRect().center())
        self.assertTrue(label.isVisible())
        tips = self.window.plot_tips
        at = view.mapToScene(at)
        tips.move(at)
        self.assertTrue(tips.tip._wait.isActive() and not tips.tip.is_open)     # not yet: the mouse may only go past
        tips.tip._open()
        QTest.qWait(500)
        self.assertTrue(tips.tip.isVisible() and tips.tip.is_open)
        self.assertEqual((tips.tip.text, tips.tip.windowOpacity(), tips.tip.size()), (label.tip, 1.0, tips.tip.label.size()))
        tips.update()       # a reading with the mouse still
        self.assertTrue(tips.tip.is_open)
        tips.move(None)
        QTest.qWait(400)
        self.assertFalse(tips.tip.isVisible())
        self.window._update_regions()
        self.assertIn("1,461 keV", self.page.table.item(0, 1).toolTip())

    def test_the_labels_move_with_the_spectrum(self):
        w = self.window
        w._predict = lambda *_: [("K-40", 99.0, 0.3)]
        w.resize(1500, 950)
        w.show()
        self.open([(1167.0, 3000), (1460.8, 6000)])
        w.opened_file = None
        energies, counts = w.last_energies, w.last_counts.copy()
        first = list(w.peak_labels)
        self.assertEqual(len(first), 2)
        for times in (1.5, 2, 2.5, 3, 3.5, 4, 4.5):     # some readings search the peaks again, and others do not
            w.on_new_spectrum(energies, np.round(counts * times), 100.0 * times)
            self.assertLessEqual({id(label) for label in first}, {id(label) for label in w.peak_labels})   # not made again
            x, y = w.peak_scatter.getData()
            for label in w.peak_labels:
                self.assertAlmostEqual(label.pos().y(), y[np.abs(x - label.pos().x()).argmin()])
                self.assertAlmostEqual(label.pos().y(), w.last_counts[label.channel])
        w.on_new_spectrum(energies, np.round(counts * 4), 500.0)
        self.assertGreater(w.peak_labels[0].pos().y(), w.last_counts[w.peak_labels[0].channel])     # down little by little
        for change in (lambda: w.chk_log.setChecked(True), lambda: w.slider_log_mult.setValue(3), lambda: w.slider_log_mult.setValue(1),
                       lambda: w.chk_log.setChecked(False), lambda: w.chk_log.setChecked(True)):
            change()        # without any reading after it
            x, y = w.peak_scatter.getData()
            for label in w.peak_labels:
                self.assertAlmostEqual(label.pos().y(), y[np.abs(x - label.pos().x()).argmin()])
        for _ in range(5):
            w._fade_labels()
        self.assertTrue(all(label.opacity() == 1.0 for label in w.peak_labels) and not w._label_fade.isActive())
        self.open([(661.7, 6000)])
        self.assertTrue(all(label.scene() is None for label in first))
        self.assertEqual(len(w.peak_labels), 1)


if __name__ == "__main__":
    unittest.main()
