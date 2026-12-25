"""Nuclides, quality control and batch analysis, and their pages. Run with: python -m unittest discover tests"""
import csv
import os
import sys
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_activity import ENERGIES, BACKGROUND, SERIAL, measured, rates  # noqa: E402
from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet import activity as act, batch, nuclides as nuc, quality as qc  # noqa: E402
from gammanet.spectra import Spectrum, write_xml  # noqa: E402

RA = "Serie Ra-226"
DAY = 86400.0


def check(when, energy=662.0, resolution=9.0, rate=10.0):
    return qc.Check(SERIAL, "Cs-137", when, energy, 0.5, resolution, 0.1, rate, 0.1)


def file_spectrum(sources, seconds=20000.0, seed=1, serial=SERIAL, name="Test", background=True):
    _, counts, _, _, _ = measured(sources, seconds, seed)
    out = Spectrum(ENERGIES, counts, seconds, name, serial, 1.7e9)
    if background:
        noise = np.random.default_rng(9).poisson(BACKGROUND * 80000).astype(float)
        out.background = Spectrum(ENERGIES, noise, 80000.0, "Background", serial)
    return out


class Nuclides(unittest.TestCase):
    def evidence(self, isotope, sources):
        energies, counts, _, background, scale = measured(sources)
        return {round(line.energy): line.state for line in nuc.evidence(isotope, SERIAL, energies, counts, background, scale)}

    def test_every_isotope_of_the_library_has_its_data(self):
        self.assertEqual(set(nuc.NUCLIDES), set(nuc.LINES))
        for isotope, lines in nuc.LINES.items():
            self.assertEqual(lines[0][1], 1.0, isotope)

    def test_search(self):
        self.assertEqual(nuc.search("662")[0][0], "Cs-137")
        self.assertEqual(nuc.search("1460,8 keV")[0][0], "K-40")
        self.assertEqual([found[0] for found in nuc.search("co60")], ["Co-60"])
        self.assertEqual(len(nuc.search("")), len(nuc.LINES))
        for text in ("-5", "0", "nan", "inf", "1e9", "xyz"):
            self.assertEqual(nuc.search(text), [], text)

    def test_the_lines_of_an_isotope_that_is_there(self):
        found = self.evidence("Bi-214", {RA: 3000})
        self.assertTrue({found[609], found[1120], found[1764]} == {nuc.SEEN})
        self.assertNotIn(nuc.MISSING, found.values())

    def test_one_line_is_not_enough(self):
        # Thallium has a line near that of bismuth, but none of its other ones
        energies, counts, _, background, scale = measured({RA: 3000})
        lines = nuc.evidence("Tl-208", SERIAL, energies, counts, background, scale)
        self.assertIn(nuc.MISSING, [line.state for line in lines if line.energy > 2600])
        seen, wanted = nuc.summary(lines)
        self.assertLess(seen, wanted)

    def test_nothing_there(self):
        self.assertNotIn(nuc.SEEN, self.evidence("Co-60", {}).values())

    def test_decay(self):
        self.assertAlmostEqual(nuc.left("Cs-137", 30.1 * nuc.YEAR), 0.5)


class Quality(unittest.TestCase):
    def test_measure(self):
        c = qc.measure("Cs-137", SERIAL, 0.0, *measured({"Cs-137": 2000}))
        self.assertAlmostEqual(c.energy, 661.7, delta=1.5)
        wanted = 2000 * 0.851 * float(rates({"Cs-137": 1}).sum() / 0.851)
        self.assertAlmostEqual(c.rate / wanted, 1.0, delta=0.05)
        self.assertIsNone(qc.measure("Cs-137", SERIAL, 0.0, *measured({})))

    def test_states(self):
        y = np.array([10.0, 10.1, 9.9, 10.05, 9.95, 10.0, 10.25, 13.0, 10.0])
        states = qc.judge(y, np.full(len(y), 0.1))
        self.assertEqual(states[:5], [qc.FEW] * 5)
        self.assertEqual(states[5:], [qc.OK, qc.WARN, qc.BAD, qc.OK])   # the wrong one does not widen the limits

    def test_drift(self):
        y = np.array([10.0, 10.1, 9.9, 10.05, 9.95, 10.0] + [10.12] * 7)
        self.assertEqual(qc.judge(y, np.full(len(y), 0.1))[-1], qc.DRIFTING)

    def test_chance_does_not_give_many_alarms(self):
        rng = np.random.default_rng(3)
        states = [s for _ in range(150) for s in qc.judge(rng.normal(50, 1, 25), np.full(25, 0.9)) if s != qc.FEW]
        self.assertLess(states.count(qc.BAD) / len(states), 0.015)

    def test_the_counts_are_corrected_for_decay(self):
        life = act.SOURCES["Cs-137"].half_life_days * DAY
        y, _ = qc.values([check(0.0, rate=10.0), check(life, rate=5.0)], "rate")
        self.assertAlmostEqual(y[1], 10.0)


class Batch(unittest.TestCase):
    def test_sum(self):
        a, b = file_spectrum({RA: 900}, 1000.0), file_spectrum({RA: 900}, 3000.0, seed=2)
        b.energies = b.energies * 1.01
        total = batch.add_up([a, b], "sum")
        self.assertEqual(total.live_time_s, 4000.0)
        self.assertAlmostEqual(total.counts.sum() / (a.counts.sum() + b.counts.sum()), 1.0, delta=0.01)
        self.assertIs(total.background, a.background)
        b.serial = "RC-102-000001"
        self.assertRaisesRegex(ValueError, "detectors", batch.add_up, [a, b], "")
        b.serial, b.live_time_s = a.serial, None
        self.assertRaisesRegex(ValueError, "times", batch.add_up, [a, b], "")


class Pages(RegionsCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, GAMMANET_CONFIG_DIR=self.folder)
        patch.start()
        self.addCleanup(patch.stop)

    def open(self, sources, **kw):
        self.window._predict = lambda *_: [(label, 99.0, 0.3) for label in sources]
        self.window._show_spectrum(file_spectrum(sources, **kw))

    def read(self, button):
        path = os.path.join(self.folder, "table.csv")
        with mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path, "")):
            button.click()
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_nuclides(self):
        page = self.window.nuclides_page
        self.window.btn_nuclides.click()       # it works without a spectrum
        self.assertEqual(page.lbl_title.text(), "Cs-137")
        self.assertTrue(page.lbl_state.isHidden())
        self.open({RA: 3000})
        self.assertIs(self.window.pages.currentWidget(), page)
        page.search.setText("609")
        self.assertEqual(page.isotope, "Bi-214")
        self.assertIn("lines that should be seen", page.lbl_state.text())
        self.assertIn("19.9 min", page.lbl_facts.text())
        page.search.setText("tl-208")          # also in the first row
        self.assertEqual(page.isotope, "Tl-208")
        for isotope in nuc.LINES:
            page.show_isotope(isotope)
        page.search.setText("nothing")
        self.window._on_setting_changed("language", "es")
        self.assertEqual(page.table.rowCount(), 0)

    def test_quality(self):
        page = self.window.quality_page
        self.window.btn_quality.click()
        self.assertTrue(page.btn_first.isHidden())
        self.open({"Cs-137": 2000})
        page.btn_first.click()
        self.assertEqual((len(page.checks), len(qc.load_checks())), (1, 1))
        with mock.patch("gammanet.quality_page.QMessageBox.information") as told:
            page.btn_add.click()               # the same one
            self.assertIn("already", told.call_args[0][2])
            self.open({RA: 10})
            page.sample.labels = ["Co-60"]
            page.btn_add.click()
            self.assertIn("not clear enough", told.call_args[0][2])
        page._store([check(i * DAY, energy=662 + 0.1 * (i % 3)) for i in range(8)] + [check(9 * DAY, energy=690.0)], check(9 * DAY))
        self.assertIn("Something has changed: energy", page.lbl_state.text())
        self.assertEqual(self.read(self.window.btn_quality_csv)[-1]["State"].split(" / ")[0], "energy: action")
        page.table.selectRow(0)
        with mock.patch("gammanet.quality_page.QMessageBox.question", return_value=C.app.QMessageBox.StandardButton.Yes):
            page.btn_remove.click()
        self.assertIn("like the previous ones", page.lbl_state.text())
        self.window._on_setting_changed("language", "es")
        self.assertIn("como las anteriores", page.lbl_state.text())
        for text in ("", '{"checks": [3, {"serial": "x"}]}'):
            with open(os.path.join(self.folder, "quality.json"), "w", encoding="utf-8") as f:
                f.write(text)
            self.assertEqual(qc.load_checks(), [])

    def wait(self):
        end = time.time() + 30
        while self.window.batch_page._queue and time.time() < end:
            self.qt.processEvents()

    def test_batch(self):
        page = self.window.batch_page
        spectra = os.path.join(self.folder, "spectra")
        os.mkdir(spectra)
        for i in range(2):
            write_xml(os.path.join(spectra, f"{i}.xml"), file_spectrum({RA: 3000}, 2000.0 * (i + 1), seed=i, name=f"Ra {i}"))
        with open(os.path.join(spectra, "wrong.xml"), "w", encoding="utf-8") as f:
            f.write("nothing")
        with open(os.path.join(spectra, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("nothing")
        page.options = lambda: (None, 3.5, None)
        with mock.patch.object(C.app.QFileDialog, "getExistingDirectory", return_value=spectra):
            self.window.btn_batch_folder.click()
        self.wait()
        self.assertEqual((len(page.results), len(page.problems)), (2, 1))
        self.assertIn("could not be read", page.lbl_progress.text())
        page.add_files([spectra])              # those that are there are not repeated
        self.wait()
        self.assertEqual(page.table.rowCount(), 2)
        rows = self.read(self.window.btn_batch_csv)
        self.assertEqual([row["Time (s)"] for row in rows], ["2000", "4000"])
        self.assertIn("(Bi-214)", rows[1]["Peaks (keV)"])
        self.window._on_setting_changed("language", "es")
        self.window._predict = lambda *_: []
        page.table.selectAll()
        page.btn_sum.click()
        self.assertEqual(self.window.last_duration_s, 6000.0)
        self.assertIs(self.window.pages.currentWidget(), self.window.main_page)
        page.table.selectRow(0)
        page.btn_remove.click()
        self.assertEqual((len(page.results), page.table.rowCount()), (1, 1))
        self.window.btn_batch_clear.click()
        self.assertEqual(page.stack.currentIndex(), 0)

    def test_batch_gives_activities_with_a_geometry(self):
        geometry = act.Geometry("jar", SERIAL, [act.Point("K-40", 1460.8, 0.002, 0.02, 0.02, 0.05)])

        class Network:
            labels = [RA]

            def __call__(self, *_):
                return np.array([0.99]), np.array([0.5])
        r = batch.analyse(file_spectrum({RA: 3000}), "", Network(), geometry=geometry)
        self.assertEqual(r.verdict.state, "found")
        self.assertLess(abs(r.activities[RA].value - 3000), 2 * r.activities[RA].error)
        geometry.serial = "RC-110-000002"
        self.assertEqual(batch.analyse(file_spectrum({RA: 3000}), "", Network(), geometry=geometry).activities, {})


class Time(unittest.TestCase):
    def test_time_to_detect(self):
        g = act.Geometry("jar", SERIAL, [act.Point("K-40", 1460.8, 0.002, 0.02, 0.02, 0.05)])
        a = act.activities(["Cs-137"], [], g, *measured({"Cs-137": 700}))["Cs-137"]
        self.assertAlmostEqual(act.time_to_detect(a.limit, a, 20000.0), 20000.0, delta=1.0)
        self.assertGreater(act.time_to_detect(a.limit / 2, a, 20000.0), 60000.0)
        longer = act.activities(["Cs-137"], [], g, *measured({"Cs-137": 700}, seconds=80000.0))["Cs-137"]
        self.assertAlmostEqual(act.time_to_detect(longer.limit, a, 20000.0) / 80000.0, 1.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
