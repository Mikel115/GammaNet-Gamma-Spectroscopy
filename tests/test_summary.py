"""The page "Analysis" and its conclusion. Run with: python -m unittest discover tests"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_activity import SERIAL, lines  # noqa: E402
from test_professional import file_spectrum  # noqa: E402
from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet import activity as act, i18n  # noqa: E402
from gammanet.summary import OK, WARN, conclude  # noqa: E402
from gammanet.verdict import Finding, Verdict  # noqa: E402


def composition(explained=0.995, left=()):
    return SimpleNamespace(explained=explained, unexplained=lambda: list(left))


class Conclusions(unittest.TestCase):
    def check(self, verdict, comp, reason, state=WARN):
        c = conclude(verdict, comp)
        self.assertEqual((c.reason, c.state), (reason, state))
        return c

    def test_the_first_problem_is_told(self):
        sure, doubtful = Finding("Cs-137", "high", 99.0), Finding("Co-60", "medium", 85.0)
        self.check(Verdict("few", missing_counts=500), None, "counts")
        self.check(Verdict("found", [sure]), None, "background")
        self.check(Verdict("unknown", unknown=90.0), composition(), "unidentified")
        self.assertEqual(self.check(Verdict("found", [sure]), composition(left=[(1173.0, 80.0)]), "residuals").places, (1173.0,))
        self.check(Verdict("found", [sure]), composition(explained=0.9), "residuals")
        self.check(Verdict("found", [sure], missing_counts=10), composition(), "counts")
        self.assertEqual(self.check(Verdict("found", [sure, doubtful]), composition(), "doubt").names, ("Co-60",))
        self.check(Verdict("found", [sure]), composition(), "fit", OK)
        self.check(Verdict("background"), composition(), "only background", OK)
        self.check(Verdict("nothing"), composition(), "none", "info")


class Page(RegionsCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, GAMMANET_CONFIG_DIR=self.folder)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(i18n.set_language, "en")
        self.page = self.window.summary_page
        self.window._predict = lambda *_: [("Cs-137", 99.0, 0.3)]

    def cells(self):
        table = self.page.table
        return [[table.item(row, col).text() for col in range(4)] for row in range(table.rowCount())]

    def test_it_goes_after_the_spectrum_and_is_empty_without_one(self):
        self.assertEqual([page for _, page, _ in self.window.functions[:2]], [self.window.main_page, self.page])
        self.assertIs(self.window.current_function, self.window.main_page)
        self.page.show_result(None, None)
        self.assertEqual(self.page.stack.currentIndex(), 0)
        self.page.show_result(None, None, measuring_background=True)
        self.assertIn("Measuring", self.page.empty.title.text())

    def test_a_source(self):
        self.window.btn_summary.click()
        self.window._show_spectrum(file_spectrum({"Cs-137": 5.0}))
        self.assertIs(self.window.current_function, self.page)
        self.assertEqual((self.page.lbl_title.text(), self.page.conclusion.reason), ("Cs-137", "fit"))
        self.assertIn("661.7 keV", self.page.lbl_facts.text())
        cells = self.cells()
        self.assertEqual([row[0] for row in cells], ["Cs-137", "Background"])
        self.assertEqual((cells[0][1], cells[0][3]), ("99%", "–"))         # there is no geometry
        self.assertIn(("At 10 cm, unshielded", "requires the activity"), self.page.dose.texts())
        self.assertTrue(any("661.7" in name for name, _ in self.page.proof.texts()))
        self.page.btn_action.click()
        self.assertIs(self.window.current_function, self.window.regions_page)

    def test_all_the_counts_are_told(self):   # also those of the overflow channels, as in the main page
        self.window.btn_summary.click()
        spectrum = file_spectrum({"Cs-137": 5.0})
        spectrum.counts[-1] = 11000
        self.window._show_spectrum(spectrum)
        self.assertEqual(dict(self.page.quality.texts())["Total counts"], self.window.lbl_total_value.text())
        self.assertLess(self.page.sample.counts.sum(), spectrum.counts.sum() - 10999)

    def test_activity_and_dose(self):
        geometry = act.Geometry("jar", SERIAL)
        geometry.add(act.calibrate("Cs-137", 1000.0, 20.0, lines("Cs-137", 1000.0)))
        act.save_geometries([geometry])
        self.window.activity_page.geometries = None
        self.window.btn_summary.click()
        self.window._show_spectrum(file_spectrum({"Cs-137": 5.0}))
        self.assertIn("Bq", self.cells()[0][3])
        self.assertIn("Sv/h", self.page.dose.texts()[0][1])

    def test_without_background(self):
        self.window.btn_summary.click()
        spectrum = file_spectrum({"Cs-137": 5.0})
        spectrum.background = None
        self.window.background = None
        self.window._show_spectrum(spectrum)
        self.assertEqual((self.page.conclusion.reason, self.page.lbl_state.text()), ("background", "Background not available"))
        self.assertTrue(self.page.graph.residuals.isHidden())
        with mock.patch.object(self.window, "btn_side_measure_bg") as button:
            self.page.btn_action.click()
        button.click.assert_called_once_with()

    def test_live_measurements_are_not_analysed_all_the_time(self):
        self.window.btn_summary.click()
        self.window._show_spectrum(file_spectrum({"Cs-137": 5.0}))
        sample, result, before = self.page.sample, self.page.result, self.page._last
        sample.live = True
        drawn, time = self.page.graph.heights.max(), self.page.values["time"].text()
        sample.counts, sample.live_time_s = 10 * sample.counts, 10 * sample.live_time_s
        self.page.show_result(sample, result)
        self.assertEqual(self.page._last, before)
        self.assertAlmostEqual(self.page.graph.heights.max(), drawn + 1.0)     # but the spectrum is the last one
        self.assertNotEqual(self.page.values["time"].text(), time)
        self.assertTrue(self.page._timer.isActive())
        sample.labels = ["Co-60"]          # another source is shown at once
        self.page.show_result(sample, result)
        self.assertGreater(self.page._last, before)

    def test_measuring_the_background_goes_to_the_page_with_its_progress(self):
        self.window.btn_summary.click()
        self.window.worker = mock.Mock()
        self.window._start_bg_run(600.0)
        self.assertIs(self.window.current_function, self.window.main_page)
        self.window.bg_run = self.window.worker = None

    def test_spanish(self):
        self.window.btn_summary.click()
        self.window._show_spectrum(file_spectrum({"Cs-137": 5.0}))
        i18n.set_language("es")
        self.page.retranslate()
        self.assertEqual(self.page.lbl_state.text(), "Ajuste aceptable")
        self.assertEqual(self.cells()[-1][0], "Fondo")


if __name__ == "__main__":
    unittest.main()
