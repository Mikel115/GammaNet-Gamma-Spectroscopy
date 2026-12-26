"""What the app does when something goes wrong: damaged files, a full disk, or stopping at a bad moment."""
import datetime
import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]

import common as C  # noqa: E402
from gammanet import background as B, i18n, paths  # noqa: E402
from gammanet.rate_page import RateHistory  # noqa: E402
from gammanet.spectra import read_spectra, write_rcspg, write_xml, Spectrum  # noqa: E402
from gammanet.spectrogram import Sample, Spectrogram  # noqa: E402

E = -6.0 + 2.4 * np.arange(1024) + 4e-4 * np.arange(1024) ** 2
FLAT = np.full(1024, 3.0)
TOO_LONG = "energy,counts\n1,2\n\"" + "x" * 200_000   # the csv module refuses such a long field


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        patch = mock.patch.dict(os.environ, GAMMANET_CONFIG_DIR=self.dir)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, name, data):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode())
        return path


class DamagedFiles(Folder):
    def test_they_are_refused_with_a_text_for_the_user(self):
        good = os.path.join(self.dir, "good.xml")
        write_xml(good, Spectrum(E, np.arange(1024.0), 60.0))
        packed = os.path.join(self.dir, "packed.zip")
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(good, "good.xml")
        with open(packed, "rb") as f:
            data = bytearray(f.read())
        data[60:400] = bytes(b ^ 0x5A for b in data[60:400])
        head = "Spectrogram: a\tChannels: 1024\nSpectrum: " + bytes(16 + 4096).hex()
        for name, content in (("a.zip", bytes(data)), ("a.csv", TOO_LONG), ("a.xml", '<?xml version="1.0" encoding="foo"?><a/>'),
                              ("a.rcspg", f"{head}\n{'9' * 400}\t10\t1\n")):
            with self.subTest(name), self.assertRaises(ValueError):
                read_spectra(self.write(name, content))

    def test_impossible_dates_are_left_out(self):
        """Windows cannot show them, and the spectrum is good."""
        for when in (None, 0.0, -11644473600.0):
            path = os.path.join(self.dir, "a.rcspg")
            write_rcspg(path, Spectrogram(E, [Sample(200_000.0, FLAT, 1.7e9)]))
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
            lines[2] = "\t".join([str(int((when or 0) * 1e7) + 116_444_736_000_000_000), *lines[2].split("\t")[1:]])
            spectrum, = read_spectra(self.write("b.rcspg", "\n".join(lines)))
            self.assertIsNone(spectrum.measured_at)
            self.assertEqual(spectrum.counts.sum(), FLAT.sum())


class FullDisk(Folder):
    def test_the_background_that_was_stored_is_kept(self):
        B.save_background(B.Background(E, FLAT, 100.0, "RC-110-1"))
        with mock.patch.object(paths.json, "dump", side_effect=OSError("full")), self.assertRaises(OSError):
            B.save_background(B.Background(E, FLAT * 2, 200.0, "RC-110-1"))
        self.assertEqual(B.load_background("RC-110-1").live_time_s, 100.0)

    def test_the_previous_one_is_copied(self):
        for seconds in (100.0, 200.0):
            B.save_background(B.Background(E, FLAT, seconds, "RC-110-1"))
        with open(os.path.join(self.dir, "background_RC-110-1.json.bak"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["live_time_s"], 100.0)


class SlowDevice:
    """A Radiacode that takes time to answer, and whose spectrum changes only sometimes."""
    def __init__(self):
        self.reads = 0

    def serial_number(self):
        return "RC-110-TEST"

    def spectrum(self):
        time.sleep(0.05)
        self.reads += 1
        n = self.reads // 5
        return SimpleNamespace(a0=-6.0, a1=2.4, a2=4e-4, counts=[n] * 1024, duration=datetime.timedelta(seconds=n + 1))

    def spectrum_reset(self):
        pass

    def data_buf(self):
        return []


class FlakyDevice(SlowDevice):
    """One that fails and comes back. What it has accumulated is in the class: it survives the disconnections.
    It only changes when the test says so."""
    seconds, plugged, serial, opened = 0, True, "RC-110-TEST", 0

    def __init__(self):
        if not FlakyDevice.plugged:
            raise OSError("not there")
        FlakyDevice.opened += 1

    def serial_number(self):
        return FlakyDevice.serial

    def spectrum(self):
        if not FlakyDevice.plugged:
            raise OSError("USB error")
        n = FlakyDevice.seconds
        return SimpleNamespace(a0=-6.0, a1=2.4, a2=4e-4, counts=[n] * 1024, duration=datetime.timedelta(seconds=n))

    def spectrum_reset(self):
        if not FlakyDevice.plugged:
            raise OSError("USB error")
        FlakyDevice.seconds = 1


class Window(Folder):
    def setUp(self):
        super().setUp()
        self.addCleanup(i18n.set_language, "en")
        for patch in (mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(self.dir, "settings.json")),
                      mock.patch.object(C.app, "user_data_dir", return_value=self.dir),
                      mock.patch.object(C.app, "HAS_RADIACODE", True),
                      mock.patch.object(C.app, "RadiaCode", SlowDevice, create=True),
                      mock.patch.object(C.app, "QMessageBox")):
            started = patch.start()
            self.addCleanup(patch.stop)
        self.messages = started
        self.app = C.app.QApplication.instance() or C.app.QApplication([])
        self.window = C.app.GammaSpecApp()
        self.addCleanup(self.window.close)

    def run_until(self, condition, seconds=10):
        end = time.monotonic() + seconds
        while not condition() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(condition())

    def test_a_reading_that_arrives_after_stopping_keeps_its_device(self):
        w = self.window
        w.start_acquisition()
        self.run_until(lambda: w.last_counts is not None)
        w.worker.msleep(300)   # readings queue up while the window is busy
        w.stop_acquisition()
        self.app.processEvents()
        self.assertEqual(w.spectrum_origin, ("RC-110-TEST", False))
        self.assertEqual(w.lbl_status.text(), "● Stopped")

    def test_stopping_while_it_connects(self):
        w = self.window
        w.start_acquisition()
        w.worker.msleep(100)
        w.stop_acquisition()
        self.app.processEvents()
        self.assertEqual((w.lbl_status.text(), w.device_serial), ("● Stopped", ""))

    def flaky(self):
        """The window, measuring with a FlakyDevice."""
        FlakyDevice.seconds, FlakyDevice.plugged, FlakyDevice.serial, FlakyDevice.opened = 100, True, "RC-110-TEST", 0
        for patch in (mock.patch.object(C.app, "RadiaCode", FlakyDevice), mock.patch.object(C.app.RadiaCodeWorker, "RETRY_S", 0.05)):
            patch.start()
            self.addCleanup(patch.stop)
        w = self.window
        w.settings["interval_ms"] = 10
        w.start_acquisition()
        self.addCleanup(w.stop_acquisition)
        self.run_until(lambda: w.last_counts is not None)
        return w

    def unplug(self, w):
        FlakyDevice.plugged = False
        self.run_until(lambda: "Reconnecting" in w.lbl_status.text())

    def test_it_connects_again_and_the_measurement_goes_on(self):
        w = self.flaky()
        w.timed_run = {"seconds": 1e6, "counts": None, "folder": None, "started": True}
        w.update_metrics(100.0, 0.1)
        self.unplug(w)
        self.assertEqual((w.lbl_cpm_value.text(), w.btn_stop.isEnabled()), ("--", True))
        before = w.last_duration_s
        time.sleep(0.2)
        FlakyDevice.seconds, FlakyDevice.plugged = 150, True
        self.run_until(lambda: "Connected" in w.lbl_status.text() and w.last_duration_s > before)
        self.assertIsNotNone(w.timed_run)
        self.assertEqual(w.device_serial, "RC-110-TEST")
        self.messages.critical.assert_not_called()

    def test_another_radiacode_does_not_take_its_place(self):
        w = self.flaky()
        self.unplug(w)
        opened, FlakyDevice.serial, FlakyDevice.plugged = FlakyDevice.opened, "RC-103-OTHER", True
        self.run_until(lambda: FlakyDevice.opened > opened + 1)
        self.assertIn("Reconnecting", w.lbl_status.text())
        FlakyDevice.serial = "RC-110-TEST"
        self.run_until(lambda: "Connected" in w.lbl_status.text())

    def test_a_radiacode_that_started_again_does_not_erase_what_is_on_screen(self):
        w = self.flaky()
        self.unplug(w)
        before, FlakyDevice.seconds = w.last_duration_s, 1
        FlakyDevice.plugged = True
        self.run_until(lambda: w.worker is None)
        self.app.processEvents()
        self.assertEqual(w.last_duration_s, before)
        self.messages.critical.assert_called_once()

    def test_clear_while_disconnected_is_done_afterwards(self):
        w = self.flaky()
        self.unplug(w)
        w.worker.request_reset()
        FlakyDevice.plugged = True
        self.run_until(lambda: "Connected" in w.lbl_status.text())
        self.run_until(lambda: w.last_duration_s == 1)
        self.messages.critical.assert_not_called()

    def test_it_gives_up_and_saves_the_scheduled_measurement(self):
        w = self.flaky()
        w.timed_run = {"seconds": 1e6, "counts": None, "folder": self.dir, "started": True}
        with mock.patch.object(C.app.RadiaCodeWorker, "GIVE_UP_S", 0.3):
            self.unplug(w)
            self.run_until(lambda: w.worker is None)
        self.messages.critical.assert_called_once()
        self.assertTrue(os.path.exists(w._timed_path))
        self.assertEqual(w.lbl_status.text(), "● Stopped")

    def test_stop_while_it_reconnects(self):
        w = self.flaky()
        with mock.patch.object(C.app.RadiaCodeWorker, "RETRY_S", 60.0):
            self.unplug(w)
            start = time.monotonic()
            w.stop_acquisition()
        self.assertLess(time.monotonic() - start, 2.0)
        self.assertEqual(w.lbl_status.text(), "● Stopped")

    def test_the_same_spectrum_is_not_drawn_twice(self):
        w, shown = self.window, []
        w.settings["interval_ms"] = 10
        w.start_acquisition()
        w.worker.spectrum_updated.connect(lambda _, counts, seconds: shown.append(seconds))
        self.run_until(lambda: len(shown) >= 4)
        w.stop_acquisition()
        self.assertEqual(shown, sorted(set(shown)))

    def test_a_file_that_fails_does_not_stop_the_batch(self):
        page = self.window.batch_page
        page.options = lambda: (None, 3.5, None)
        good = os.path.join(self.dir, "good.xml")
        write_xml(good, Spectrum(E, FLAT, 60.0))
        with mock.patch("gammanet.batch_page.batch.analyse", side_effect=ZeroDivisionError):
            page.add_files([self.write("bad.csv", TOO_LONG), good])
            self.run_until(lambda: not page._timer.isActive())
        self.assertEqual(len(page.problems), 2)

    def test_a_folder_that_cannot_be_read(self):
        page = self.window.batch_page
        with mock.patch("gammanet.batch_page.os.listdir", side_effect=PermissionError("no")):
            page.add_files([self.dir])
        self.assertEqual((len(page.problems), page._timer.isActive()), (1, False))

    def test_the_original_calibration_comes_back_at_once(self):
        w = self.window
        w.on_new_spectrum(E, FLAT, 60.0)
        w.custom_cal_coeffs = (0.0, 3.0, 0.0)
        w.last_energies = w._apply_custom_calibration(E)
        self.write("calibration.json", "{}")
        with mock.patch.object(C.app.os, "remove", side_effect=PermissionError("no")):
            w.reset_calibration()
        self.assertIsNotNone(w.custom_cal_coeffs)   # otherwise it would come back by itself
        w.reset_calibration()
        np.testing.assert_array_equal(w.last_energies, E)

    def test_no_update_during_a_scheduled_measurement(self):
        w = self.window
        w.timed_run = {"seconds": 60.0, "counts": None, "folder": None, "started": True}
        with mock.patch.object(C.app.updater, "start_install") as start:
            w._install_update()
        start.assert_not_called()
        self.messages.information.assert_called_once()
        w.timed_run = None

    def test_clear_asks_first(self):
        w = self.window
        w.worker = mock.Mock()
        self.messages.question.return_value = self.messages.StandardButton.No
        w.reset_spectrum()
        w.worker.request_reset.assert_not_called()
        self.messages.question.return_value = self.messages.StandardButton.Yes
        w.reset_spectrum()
        w.worker.request_reset.assert_called_once_with()
        w.worker = None


class History(unittest.TestCase):
    def test_since(self):
        history = RateHistory()
        for i in range(10):
            history.add(100.0 + i, i, 0.1)
        history.add_gap()
        np.testing.assert_array_equal(history.since(107.0)[:3, 1], (7, 8, 9))
        self.assertEqual((len(history.since()), len(history.since(500.0))), (11, 0))


if __name__ == "__main__":
    unittest.main()
