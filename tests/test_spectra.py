"""
Spectra opened from files. Run with: python -m unittest discover tests

Every file is made here with invented counts: real ones carry serial numbers and are never published.
"""
import os
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]

from gammanet import background as B  # noqa: E402
import common as C  # noqa: E402
from gammanet import i18n  # noqa: E402
from gammanet.spectra import Spectrum, parse_duration, read_spectra, write_n42, write_spe, write_xml  # noqa: E402

COEFFICIENTS = (-6.0, 2.4, 4e-4)
CHANNELS = np.arange(1024)
ENERGIES = COEFFICIENTS[0] + COEFFICIENTS[1] * CHANNELS + COEFFICIENTS[2] * CHANNELS ** 2
CS137 = np.round(400 * np.exp(-ENERGIES.clip(0) / 300) + 3000 * np.exp(-0.5 * ((ENERGIES - 661.7) / 22) ** 2))
FLAT = np.full(1024, 7.0)


def xml_layer(tag, counts, seconds, name, serial="TEST-1"):
    return (f"<{tag}><SpectrumName><![CDATA[{name}]]></SpectrumName><SerialNumber>{serial}</SerialNumber>"
            f"<EnergyCalibration><Coefficients>{''.join(f'<Coefficient>{c}</Coefficient>' for c in COEFFICIENTS)}"
            f"</Coefficients></EnergyCalibration><MeasurementTime>{seconds}</MeasurementTime><Spectrum>"
            f"{''.join(f'<DataPoint>{c:.0f}</DataPoint>' for c in counts)}</Spectrum></{tag}>")


def result(name="Cs", background=False, **kwargs):
    text = ("<ResultData><StartTime>2024-01-02T10:00:00</StartTime><EndTime>2024-01-02T10:10:00</EndTime>"
            + xml_layer("EnergySpectrum", CS137, 600, name, **kwargs))
    if background:
        text += ("<StartTime>2023-12-01T00:00:00</StartTime><EndTime>2023-12-01T01:40:00</EndTime>"
                 + xml_layer("BackgroundEnergySpectrum", FLAT, 6000, "My background", **kwargs))
    return text + "</ResultData>"


def xml(*results):
    return f'<?xml version="1.0"?><ResultDataFile><ResultDataList>{"".join(results)}</ResultDataList></ResultDataFile>'


def rcspg(samples, before=FLAT):
    head = "Spectrogram: Walk\tTime: 2023-12-01 00:16:11\tTimestamp: 133458921712590000\tAccumulation time: 120\t" \
           "Channels: 1024\tDevice serial: TEST-1\tFlags: 1\tComment: a: b"
    raw = struct.pack("<I3f1024I", 5000, *COEFFICIENTS, *before.astype(int))
    rows = ["\t".join(str(int(v)) for v in (133458922314960000, seconds, *np.trim_zeros(counts, "b")))
            for seconds, counts in samples]
    return "\n".join([head, "Spectrum: " + raw.hex(" ").upper(), *rows]) + "\n"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path


class Reading(Files):
    def fails(self, name, text, message):
        with self.assertRaisesRegex(ValueError, message):
            read_spectra(self.write(name, text))

    def test_xml_with_its_background(self):
        s, = read_spectra(self.write("a.xml", xml(result(background=True))))
        np.testing.assert_allclose(s.energies, ENERGIES)
        np.testing.assert_array_equal(s.counts, CS137)
        self.assertEqual((s.live_time_s, s.name, s.serial), (600.0, "Cs", "TEST-1"))
        np.testing.assert_array_equal(s.background.counts, FLAT)
        self.assertEqual((s.background.live_time_s, s.background.name), (6000.0, "My background"))
        self.assertLess(s.background.measured_at, s.measured_at)

    def test_several_in_one_xml_and_in_a_zip(self):
        text = xml(result("One"), result("Two", background=True))
        both = read_spectra(self.write("a.xml", text))
        self.assertEqual([(s.name, s.background is not None) for s in both], [("One", False), ("Two", True)])
        path = os.path.join(self.dir, "a.zip")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("folder/a.xml", text)
            archive.writestr("notes.txt", "nothing")
            archive.writestr("broken.xml", "<a>")
        self.assertEqual([s.name for s in read_spectra(path)], ["One", "Two"])

    def test_csv(self):
        numbers = list(zip(CHANNELS, ENERGIES, CS137))
        for name, text, seconds in (
            ("Spectrum_2021-05-12_13-53-55_1426s.csv", "\n".join(f"{e:.2f},{c:.0f}" for _, e, c in numbers), 1426.0),
            ("semicolon.csv", "Energy;Counts\n" + "\n".join(f"{e:.2f};{c:.0f}".replace(".", ",") for _, e, c in numbers), None),
            ("tab.csv", "\n".join(f"{e:.2f}\t{c:.0f}" for _, e, c in numbers), None),
            ("gammanet.csv", "canal,energia_keV,cuentas\n" + "\n".join(f"{i},{e:.2f},{c:.2f}" for i, e, c in numbers), None),
        ):
            with self.subTest(name):
                s, = read_spectra(self.write(name, text))
                np.testing.assert_allclose(s.energies, ENERGIES, atol=0.006)
                np.testing.assert_array_equal(s.counts, CS137)
                self.assertEqual(s.live_time_s, seconds)

    def test_rcspg_adds_up_the_samples(self):
        s, = read_spectra(self.write("a.rcspg", rcspg([(60, CS137), (61, CS137)])))
        np.testing.assert_allclose(s.energies, ENERGIES, atol=0.01)
        np.testing.assert_array_equal(s.counts, 2 * CS137)
        self.assertEqual((s.live_time_s, s.name, s.serial), (121.0, "Walk", "TEST-1"))
        self.assertAlmostEqual(s.measured_at, 1701418631.5, delta=1)

    def test_rcspg_without_samples_gives_the_spectrum_before(self):
        s, = read_spectra(self.write("a.rcspg", rcspg([])))
        self.assertEqual((s.counts.sum(), s.live_time_s), (FLAT.sum(), 5000.0))

    def test_files_that_cannot_be_used(self):
        self.fails("a.txt", "", "Unsupported format")
        self.fails("a.xml", "not xml", "could not be read")
        self.fails("a.xml", "<a></a>", "no <DataPoint>")
        self.fails("a.csv", "", "empty")
        self.fails("a.csv", "hello,world\n", "Could not read numeric")
        self.fails("a.csv", "1,2\n3,4\n", "2 channels")
        self.fails("a.csv", "\n".join(f"{i},5" for i in range(1024)), "no energy calibration")
        self.fails("a.csv", "\n".join(f"{3000 - i},5" for i in range(1024)), "do not increase")
        self.fails("a.csv", "\n".join(f"{3 * i},-5" for i in range(1024)), "not valid")
        self.fails("a.rcspg", "Spectrogram: x\nSpectrum: zz\n", "structure")
        self.fails("a.zip", "not a zip", "could not be read")

    def test_xml_written_and_read_again(self):
        path = os.path.join(self.dir, "a.xml")
        for when, bg_when in ((1.7e9, 1.6e9), (1.7e9, None), (None, None)):
            background = Spectrum(ENERGIES + 1, FLAT, 6000.5, "My <background>", "TEST-1", bg_when)
            write_xml(path, Spectrum(ENERGIES, CS137, 600.25, "Cs & co", "RC-110-000000", when, background))
            s, = read_spectra(path)
            np.testing.assert_allclose(s.energies, ENERGIES, atol=1e-3)
            np.testing.assert_array_equal(s.counts, CS137)
            self.assertEqual((s.live_time_s, s.name, s.serial, s.measured_at), (600.25, "Cs & co", "RC-110-000000", when))
            np.testing.assert_allclose(s.background.energies, ENERGIES + 1, atol=1e-3)
            np.testing.assert_array_equal(s.background.counts, FLAT)
            self.assertEqual((s.background.live_time_s, s.background.name, s.background.measured_at),
                             (6000.5, "My <background>", bg_when))
        write_xml(path, Spectrum(ENERGIES, CS137))
        s, = read_spectra(path)
        self.assertEqual((s.live_time_s, s.name, s.serial, s.measured_at, s.background), (None, "a", None, None, None))
        with self.assertRaisesRegex(ValueError, "calibration"):
            write_xml(path, Spectrum(np.sqrt(CHANNELS + 1.0) * 90, CS137))

    def test_n42(self):
        path, ns = os.path.join(self.dir, "a.n42"), {"n": "http://physics.nist.gov/N42/2011/N42"}
        write_n42(path, Spectrum(ENERGIES, CS137, 600.25, "Cs & co", "RC-110-000000", 1.7e9, Spectrum(ENERGIES + 1, FLAT, 6000.0)))
        root = ET.parse(path).getroot()
        self.assertEqual(root.findtext(".//n:RadInstrumentModelName", None, ns), "RC-110")
        self.assertEqual(root.findtext(".//n:RadDetectorKindCode", None, ns), "CsI")
        main, background = root.findall("n:RadMeasurement", ns)
        for el, kind, counts, seconds, a0 in ((main, "Foreground", CS137, "PT600.25S", -6.0), (background, "Background", FLAT, "PT6000S", -5.0)):
            self.assertEqual(el.findtext("n:MeasurementClassCode", None, ns), kind)
            self.assertEqual(el.findtext(".//n:LiveTimeDuration", None, ns), seconds)
            np.testing.assert_array_equal([float(c) for c in el.findtext(".//n:ChannelData", None, ns).split()], counts)
            name = el.find("n:Spectrum", ns).get("energyCalibrationReference")
            calibration = next(c for c in root.findall("n:EnergyCalibration", ns) if c.get("id") == name)
            np.testing.assert_allclose([float(c) for c in calibration[0].text.split()], (a0, *COEFFICIENTS[1:]), atol=1e-6)
        start = datetime.fromisoformat(main.findtext("n:StartDateTime", None, ns))
        self.assertAlmostEqual(start.timestamp(), 1.7e9 - 600.25, delta=1)
        self.assertIsNone(background.find("n:StartDateTime", ns))   # unknown: not invented

    def test_spe(self):
        path = os.path.join(self.dir, "a.spe")
        write_spe(path, Spectrum(ENERGIES, CS137, 600.0, "Cs\n$DATA:", "RC-110-000000", 1.7e9))
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn("000000\n", text.split("$DATA:")[0])   # the serial number is not in it
        blocks, name = {}, None
        for line in text.splitlines():
            if line.startswith("$"):
                name = line
                blocks[name] = []
            else:
                blocks[name].append(line)
        self.assertEqual(blocks["$SPEC_ID:"], ["Cs $DATA:"])
        self.assertEqual(blocks["$MEAS_TIM:"], ["600 600"])
        self.assertEqual(blocks["$DATA:"][0], "0 1023")
        np.testing.assert_array_equal([int(c) for c in blocks["$DATA:"][1:]], CS137)
        np.testing.assert_allclose([float(c) for c in blocks["$MCA_CAL:"][1].split()[:3]], COEFFICIENTS, atol=1e-6)
        write_spe(path, Spectrum(ENERGIES, CS137))
        with open(path, encoding="utf-8") as f:
            self.assertNotIn("$MEAS_TIM", f.read())

    def test_durations(self):
        for text, seconds in (("12,5", 12.5), ("PT1H2M3S", 3723.0), ("1:02:03", 3723.0), ("2:03", 123.0), ("soon", None)):
            self.assertEqual(parse_duration(text), seconds)


class Window(Files):
    def setUp(self):
        super().setUp()
        self.addCleanup(i18n.set_language, "en")
        for patch in (mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(self.dir, "settings.json")),
                      mock.patch.dict(os.environ, GAMMANET_CONFIG_DIR=self.dir),
                      mock.patch.object(C.app, "QMessageBox")):
            started = patch.start()
            self.addCleanup(patch.stop)
        self.messages = started
        self.app = C.app.QApplication.instance() or C.app.QApplication([])
        self.window = C.app.GammaSpecApp()
        self.window.custom_cal_coeffs = None
        self.addCleanup(self.window.close)

    def open(self, name, text):
        self.window.open_spectrum_file(self.write(name, text))

    def test_analysis_with_the_background_of_the_file(self):
        w = self.window
        w.custom_cal_coeffs = (100.0, 3.0, 0.0)  # of another device: a file keeps its own calibration
        self.open("a.xml", xml(result(background=True)))
        self.assertEqual(w.cand_table.item(0, 0).text(), "Cs-137")
        np.testing.assert_allclose(w.last_energies, ENERGIES)
        np.testing.assert_allclose(w._get_effective_counts(), (CS137 - 0.7).clip(0))
        self.assertEqual(w.lbl_time_value.text(), "0:10:00")
        self.assertEqual(w.lbl_cpm_value.text(), f"{CS137.sum() / 10:,.0f}")
        self.assertIn("My background", w.lbl_bg_info.text())
        self.assertIsNone(B.load_background("TEST-1"))  # only for this spectrum
        self.assertFalse(w.btn_calibrate.isEnabled())
        # The next one has no background of its own: that of the previous file is not used
        self.open("b.xml", xml(result()))
        self.assertIsNone(w.background)

    def test_background_stored_for_the_device_of_the_file(self):
        for serial in ("TEST-1", "TEST-2"):
            B.save_background(B.Background(ENERGIES, FLAT, 6000.0, serial, 1.0, serial))
        self.open("a.xml", xml(result()))
        self.assertEqual(self.window.background.serial, "TEST-1")
        self.open("b.xml", xml(result(serial="TEST-2")))
        self.assertEqual(self.window.background.serial, "TEST-2")
        self.open("c.xml", xml(result(serial="TEST-3")))
        self.assertIsNone(self.window.background)

    def test_without_time_the_background_is_not_subtracted(self):
        w = self.window
        w._use_background(B.Background(ENERGIES, FLAT, 6000.0))
        self.open("a.csv", "\n".join(f"{e:.3f},{c:.0f}" for e, c in zip(ENERGIES, CS137)))
        np.testing.assert_array_equal(w._get_effective_counts(), CS137)
        self.messages.information.assert_called_once()
        w.on_new_spectrum(ENERGIES, CS137, 600.0)  # a measurement goes back to normal
        np.testing.assert_allclose(w._get_effective_counts(), (CS137 - 0.7).clip(0), atol=1e-3)
        self.assertEqual((w.opened_file, w.lbl_file.text(), w.btn_calibrate.isEnabled()), ("", "", True))

    def test_a_measurement_in_progress_does_not_replace_the_file(self):
        w = self.window
        w.start_acquisition(simulate=True)
        w.worker.msleep(300)  # readings queue up while the window is busy
        self.open("a.xml", xml(result()))
        self.app.processEvents()
        self.assertIsNone(w.worker)
        np.testing.assert_array_equal(w.last_counts, CS137)
        self.assertEqual(w.lbl_status.text(), "● Saved spectrum")

    def test_a_bad_file_leaves_what_was_on_screen(self):
        self.open("a.xml", xml(result()))
        self.open("b.xml", "broken")
        self.messages.critical.assert_called_once()
        self.assertEqual(self.window.opened_file, "Cs")

    def save(self, name):
        path = os.path.join(self.dir, name)
        with mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path, "")):
            self.window.btn_export.click()
        self.messages.critical.assert_not_called()
        return path

    def test_save_a_measurement_and_open_it_again(self):
        w = self.window
        w.device_serial = "TEST-1"
        w.custom_cal_coeffs = (-5.0, 2.41, 4e-4)
        w._use_background(B.Background(ENERGIES, FLAT, 6000.0, "TEST-1", 1.6e9, C.app.SOURCE_ASSISTANT), store=False)
        w.on_new_spectrum(ENERGIES, CS137, 600.0)
        energies, net = w.last_energies, w._get_effective_counts()
        path = self.save("mine.xml")
        w._use_background(None)
        w.open_spectrum_file(path)
        np.testing.assert_allclose(w.last_energies, energies, atol=1e-3)
        np.testing.assert_array_equal(w.last_counts, CS137)
        np.testing.assert_allclose(w._get_effective_counts(), net, atol=1e-3)
        self.assertIn("2020-09-13", w.lbl_bg_info.text())
        table, = read_spectra(self.save("mine.csv"))
        np.testing.assert_allclose(table.counts, net, atol=0.006)

    def test_the_type_of_file_chosen_when_the_name_has_none(self):
        self.window.on_new_spectrum(ENERGIES, CS137, 600.0)
        for ext, start in (("xml", "<?xml"), ("n42", "<?xml"), ("spe", "$SPEC_ID"), ("csv", "channel")):
            path = os.path.join(self.dir, "x")
            with mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path, f"Some (*.{ext})")):
                self.window.btn_export.click()
            with open(f"{path}.{ext}", encoding="utf-8") as f:
                self.assertTrue(f.read().startswith(start))

    def test_marks_the_peaks_of_the_row_clicked(self):
        w = self.window
        w.show()
        counts = CS137 + np.round(3000 * np.exp(-0.5 * ((ENERGIES - 1460.8) / 34) ** 2))
        w.on_new_spectrum(ENERGIES, counts, 600.0)
        colors = lambda: [spot.brush().color().name() for spot in w.peak_scatter.points() if spot.pos().x() > 600]
        plain = [C.app.theme.C_PEAK] * 2
        self.assertEqual(colors(), plain)
        rows = [w.cand_table.item(r, 0).text() for r in range(w.cand_table.rowCount())]
        w.cand_table.cellClicked.emit(rows.index("Cs-137"), 0)
        self.assertEqual(colors(), [C.app.theme.C_MARK, C.app.theme.C_PEAK])
        self.assertIn("Cs-137", w.lbl_legend.text())
        w.on_new_spectrum(ENERGIES, counts + 1, 601.0)   # it stays while the measurement goes on
        w.refresh_display(force_peaks=True)
        self.assertEqual(colors(), [C.app.theme.C_MARK, C.app.theme.C_PEAK])
        w.cand_table.cellClicked.emit(rows.index("Cs-137"), 0)
        self.assertEqual((colors(), w.cand_table.selectedItems()), (plain, []))
        self.assertNotIn("Cs-137", w.lbl_legend.text())

    def test_the_label_of_a_marked_peak_is_that_of_the_chosen_source(self):
        """At 93 keV there are lines of uranium and of thorium."""
        w = self.window
        w.show()
        counts = np.round(400 * np.exp(-ENERGIES.clip(0) / 300) + 9000 * np.exp(-0.5 * ((ENERGIES - 92.6) / 9) ** 2))
        labels = lambda: " ".join(label.toPlainText() for label in w.peak_labels)
        with mock.patch.object(C.app, "supported_isotopes", return_value={"Th-234"}):
            w.on_new_spectrum(ENERGIES, counts, 600.0)
            w.refresh_display(force_peaks=True)
            self.assertIn("Th-234", labels())
            with mock.patch.object(w, "_chosen_isotopes", return_value={"Ac-228"}):
                w.refresh_display(force_peaks=True)
            self.assertIn("Ac-228", labels())
            self.assertNotIn("Th-234", labels())
            self.assertIn("Th-234", w.table.item(0, 3).text())   # the table gives the result

    def test_the_lines_that_are_not_seen_are_marked_too(self):
        w = self.window
        w.show()
        w.on_new_spectrum(ENERGIES, CS137, 600.0)
        self.assertEqual((w._expected, w._chosen_isotopes()), ([], set()))
        w.cand_table.setRowCount(1)
        w._set_cell(w.cand_table, 0, 0, "Co-60")
        w.cand_table.item(0, 0).setData(w.KEY_ROLE, "Co-60")
        dashed = lambda: sorted(line.value() for line in w.peak_lines if line.pen.style() == C.app.Qt.PenStyle.DashLine)
        with mock.patch.object(w, "_chosen_isotopes", return_value={"Co-60", "Cs-137"}):
            w._marked = ("test", 0)
            w.refresh_display(force_peaks=True)
            self.assertEqual([round(e) for e in dashed()], [1173, 1332])   # that of Cs-137 has its peak
            self.assertIn("not&nbsp;detected", w.lbl_legend.text())
            names = lambda: [line.label.isVisible() for line in w.peak_lines if getattr(line, "label", None)]
            self.assertEqual(names(), [True, True])
            w.btn_labels.click()
            self.assertEqual((names(), len(dashed())), ([False, False], 2))
        w.refresh_display(force_peaks=True)
        self.assertEqual((dashed(), w._expected), ([], []))

    def test_small_peaks_in_both_scales(self):
        w = self.window
        w.show()
        gauss = lambda energy, sigma: np.exp(-0.5 * ((ENERGIES - energy) / sigma) ** 2)
        counts = np.round(80000 * np.exp(-ENERGIES.clip(0) / 300) + 600000 * gauss(661.7, 22) + 1500 * gauss(1460.8, 34))
        w.on_new_spectrum(ENERGIES, counts, 600.0)
        energies = lambda: [spot.pos().x() for spot in w.peak_scatter.points()]
        linear, result, listed = energies(), w.lbl_verdict.text(), list(w._peaks)
        small, = [e for e in linear if e > 1000]
        self.assertAlmostEqual(small, 1460.8, delta=20)
        self.assertEqual(w.table.rowCount(), len(linear))
        self.assertFalse([e for e, *_ in listed if e > 1000])   # it is only shown
        w.chk_log.setChecked(True)
        self.assertEqual((energies(), w.lbl_verdict.text(), w._peaks), (linear, result, listed))
        with mock.patch.object(C.app, "small_peaks", return_value=np.array([], dtype=int)):
            w.refresh_display(force_peaks=True)
        self.assertEqual((w.lbl_verdict.text(), w._peaks), (result, listed))

    def test_the_button_hides_the_labels_and_agrees_with_the_settings(self):
        w = self.window
        w.show()
        w.on_new_spectrum(ENERGIES, CS137, 600.0)
        self.assertTrue(any(lbl.isVisible() for lbl in w.peak_labels))
        w.btn_labels.click()
        self.assertFalse(any(lbl.isVisible() for lbl in w.peak_labels) or w.settings["show_peak_labels"])
        w.settings_page.set_values({"show_peak_labels": True})
        self.assertTrue(w.btn_labels.isChecked() and any(lbl.isVisible() for lbl in w.peak_labels))

    def test_comparison_is_scaled_to_the_time(self):
        w = self.window
        self.open("a.xml", xml(result()))
        with mock.patch.object(C.app.QFileDialog, "getOpenFileName",
                               return_value=(self.write("b.xml", xml(result("Other", background=True))), "")):
            w.btn_compare.click()
        w.comparison.live_time_s = 1200.0
        w.refresh_display()
        x, y = w.compare_curve.getData()
        np.testing.assert_allclose(y, CS137[:-4] / 2)
        self.assertIn("Other", w.lbl_legend.text())
        # With a background, it is subtracted from both: 7 counts in 6000 s are 1.4 in 1200 s
        w._use_background(B.Background(ENERGIES, FLAT, 6000.0), store=False)
        np.testing.assert_allclose(w._get_scaled_comparison()[:-4], (CS137 - 1.4).clip(0)[:-4] / 2)
        w.comparison.live_time_s = None  # unknown: same total counts
        self.assertAlmostEqual(w._get_scaled_comparison().sum(), w._get_effective_counts()[:-4].sum(), places=3)
        w.btn_compare.click()
        self.assertIsNone(w.comparison)
        self.assertNotIn("Other", w.lbl_legend.text())

    def test_choose_one_of_several(self):
        with mock.patch.object(C.app.QInputDialog, "getItem", side_effect=lambda *a: (a[3][1], True)):
            self.open("a.xml", xml(result("One"), result("Two")))
        self.assertEqual(self.window.opened_file, "Two")


if __name__ == "__main__":
    unittest.main()
