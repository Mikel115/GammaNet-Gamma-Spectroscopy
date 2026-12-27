"""Scheduled measurement, time plot with alarm and spectrogram. Run with: python -m unittest discover tests"""
import datetime
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench"), os.path.join(REPO, "tests")]

import common as C  # noqa: E402
from gammanet import i18n  # noqa: E402
from gammanet.rate_page import Alarm, RateHistory  # noqa: E402
from gammanet.spectra import read_spectra, write_rcspg  # noqa: E402
from gammanet.spectrogram import Recorder, Sample, Spectrogram  # noqa: E402
from gammanet.background import Background  # noqa: E402
from gammanet.verdict import BETA, MIN_COUNTS, UNKNOWN, judge  # noqa: E402
from fake_network import FakeNetwork  # noqa: E402

E = -6.0 + 2.4 * np.arange(1024) + 4e-4 * np.arange(1024) ** 2
FLAT = np.full(1024, 3.0)


class Model(unittest.TestCase):
    def test_recorder_leaves_out_what_there_was_before(self):
        rec = Recorder()
        self.assertFalse(rec.add(E, FLAT * 100, 5000.0, 1.0))
        self.assertFalse(rec.add(E, FLAT * 101, 5005.0, 2.0))
        self.assertTrue(rec.add(E, FLAT * 102, 5010.0, 3.0))
        sample, = rec.spectrogram.samples
        np.testing.assert_array_equal(sample.counts, FLAT * 2)
        self.assertEqual((sample.seconds, sample.ended_at), (10.0, 3.0))
        rec.add(E, FLAT * 0, 0.0, 4.0)  # cleared
        self.assertEqual(rec.spectrogram.samples, [])

    def test_recorder_joins_samples_without_losing_counts(self):
        rec = Recorder()
        for i in range(2001):
            rec.add(E, FLAT * i, 10.0 * i, float(i))
        self.assertLess(len(rec.spectrogram.samples), Recorder.MAX_SAMPLES)
        total = sum(s.counts.sum() for s in rec.spectrogram.samples)
        self.assertEqual(total, FLAT.sum() * rec.spectrogram.seconds / 10.0)
        self.assertGreater(rec.spectrogram.seconds, 19900)

    def test_image_keeps_the_counts_and_their_place(self):
        line = np.zeros(1024)
        line[300] = 90.0
        s = Spectrogram(E, [Sample(10.0, FLAT * 0), Sample(30.0, line)])
        image = s.image(E, 40, 500, 3000.0)
        self.assertEqual(image.shape, (2, 500))  # no more rows than samples
        self.assertAlmostEqual(image.sum(), 90.0)
        np.testing.assert_allclose(image.sum(axis=1), (30.0, 60.0))
        self.assertAlmostEqual((np.argmax(image[1]) + 0.5) * 6.0, E[300], delta=6.0)

    def test_section(self):
        s = Spectrogram(E, [Sample(10.0, FLAT * i, float(i)) for i in range(4)])
        counts, seconds, ended_at = s.section(9.0, 31.0)
        self.assertEqual((counts[0], seconds, ended_at), (9.0, 20.0, 2.0))
        self.assertIsNone(s.section(11.0, 12.0))

    def test_saved_file_can_be_read_again(self):
        samples = [Sample(10.4, FLAT * (i + 1), 1.7e9 + 10.4 * i) for i in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.rcspg")
            write_rcspg(path, Spectrogram(E, samples, "My\twalk", "TEST-1"))
            s, = read_spectra(path)
        np.testing.assert_allclose(s.energies, E, atol=0.01)
        np.testing.assert_array_equal(s.counts, FLAT * 15)
        self.assertEqual((s.name, s.serial, s.live_time_s), ("My walk", "TEST-1", 52.0))
        self.assertAlmostEqual(s.measured_at, 1.7e9 + 41.6, delta=0.01)
        self.assertEqual(len(s.spectrogram.samples), 5)

    def test_alarm(self):
        alarm, levels = Alarm(), {"dose": 0.5}
        self.assertFalse(any(alarm.add(t, 100, 0.1, levels) for t in range(5)))
        self.assertFalse(alarm.add(5, 100, 0.6, levels))  # a single reading is not enough
        self.assertTrue(alarm.add(6, 100, 2.0, levels))
        self.assertFalse(alarm.add(7, 100, 2.0, levels))  # it had already gone off
        self.assertEqual([q for q, _, _ in alarm.exceeded], ["dose"])
        alarm.dismiss()
        for t in range(8, 12):
            alarm.add(t, 100, 0.1, levels)
        self.assertFalse(alarm.active)
        self.assertTrue(any(alarm.add(t, 100, 2.0, levels) for t in range(12, 15)))
        self.assertFalse(alarm.dismissed)
        self.assertFalse(any(Alarm().add(t, 1e9, 1e9, {}) for t in range(5)))

    def test_alarm_does_not_flicker_around_the_level(self):
        alarm, values = Alarm(), [1.0] * 5 + [0.51, 0.48, 0.51, 0.48] * 5 + [0.1] * 5 + [0.6] * 5
        starts = sum(alarm.add(t, 100, v, {"dose": 0.5}) for t, v in enumerate(values))
        self.assertEqual(starts, 2)
        self.assertEqual((alarm.started_at, alarm.highest["dose"]), (2, 1.0))  # the notice was still there

    def test_history(self):
        history = RateHistory()
        for t in (10.0, 11.0, 10.5, 12.0):  # an old reading is left out
            history.add(t, t, 0.1)
        history.add_gap()
        history.add_gap()
        self.assertEqual(len(history.rows), 4)
        self.assertEqual(history.since(11.5)[0, 1], 12.0)

    def test_mean_rate(self):
        mean = C.app.MeanRate()
        for _ in range(25):
            mean.add(1400.0, 0.2)
        mean.add(1400.0, 0.9)   # a single far reading, up or down, hardly moves it
        self.assertAlmostEqual(mean.values[1], 0.228)
        mean.add(1400.0, 0.01)
        self.assertAlmostEqual(mean.values[1], 0.2204)
        for _ in range(4):      # but a source that arrives is seen at once
            mean.add(9000.0, 5.0)
        self.assertEqual(mean.values, (9000.0, 5.0))
        for _ in range(4):
            mean.add(1200.0, 0.1)
        self.assertAlmostEqual(mean.values[1], 0.1)

    def test_readings_of_the_device(self):
        class RealTimeData(SimpleNamespace):
            pass
        start, got = datetime.datetime(2020, 1, 1), []
        records = [RealTimeData(dt=start + datetime.timedelta(seconds=s), count_rate=2.0, dose_rate=1e-5) for s in (0, 598, 599, 600)]
        worker = C.app.RadiaCodeWorker()
        worker.rate_read.connect(lambda *values: got.append(values))
        with mock.patch.object(C.app.time, "time", return_value=1000.0):
            worker._emit_rates(records + [SimpleNamespace(count_rate=9.0, dose_rate=9.0)])
        self.assertEqual([when for when, _, _ in got], [998.0, 999.0, 1000.0])
        self.assertAlmostEqual(got[0][1], 120.0)
        self.assertAlmostEqual(got[0][2], 0.1)


class Window(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        for patch in (mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(self.dir, "settings.json")),
                      mock.patch.object(C.app.QApplication, "beep")):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(i18n.set_language, "en")
        self.qt = C.app.QApplication.instance() or C.app.QApplication([])
        self.window = C.app.GammaSpecApp()
        self.addCleanup(self.window.close)
        self.worker = mock.Mock(simulate=False)
        self.window.worker = self.worker

    def schedule(self, **choice):
        self.window._timed_choice.update({"folder": os.path.join(self.dir, "saved"), **choice})
        self.window._start_timed_run()

    def test_scheduled_by_time_from_zero(self):
        w = self.window
        self.schedule(unit=0, minutes=1.0, erase=True)
        self.worker.request_reset.assert_called_once()
        w.on_new_spectrum(E, FLAT * 50, 5000.0)  # still the old spectrum
        self.assertIsNotNone(w.timed_run)
        self.assertFalse(w.btn_side_measure_bg.isEnabled())
        w._on_reset_done()
        w.on_new_spectrum(E, FLAT, 30.0)
        self.assertIn("0:00:30 of 0:01:00", w.lbl_timed.text())
        w.on_new_spectrum(E, FLAT * 2, 60.0)
        self.assertIsNone(w.timed_run)
        self.assertIsNone(w.worker)
        self.assertIn("finished", w.lbl_timed.text())
        self.assertFalse(w.timed_strip.isHidden())
        self.assertTrue(w.btn_side_measure_bg.isEnabled())
        name, = os.listdir(os.path.join(self.dir, "saved"))
        s, = read_spectra(os.path.join(self.dir, "saved", name))
        np.testing.assert_array_equal(s.counts, FLAT * 2)
        self.assertFalse(w.btn_timed_folder.isHidden())
        with (mock.patch.object(C.app.subprocess, "Popen") as run,
              mock.patch.object(C.app.QDesktopServices, "openUrl") as open_url):
            w.btn_timed_folder.click()
            self.assertEqual(run.call_count + open_url.call_count, 1)
            if sys.platform == "win32":
                self.assertEqual(run.call_args.args[0], f'explorer /select,"{os.path.join(self.dir, "saved", name)}"')
            os.remove(os.path.join(self.dir, "saved", name))
            w.btn_timed_folder.click()  # without the file, the folder
            open_url.assert_called()
        w.btn_timed_close.click()
        self.assertTrue(w.timed_strip.isHidden())

    def test_time_of_the_end(self):
        w = self.window
        fixed = datetime.datetime(2026, 1, 1, 23, 0)
        with mock.patch.object(C.app, "datetime", mock.Mock(now=lambda: fixed)):
            self.assertIn("end: 23:30.", w._finish_time(600, 2400, True))
            self.assertIn("end: 2026-01-02 00:10.", w._finish_time(0, 4200, True))
            self.assertEqual(w._finish_time(0, 5000, False), "")  # the rate is not known yet
            w._last_cpm = 100.0
            self.assertIn("end: 23:40.", w._finish_time(1000, 5000, False))
            w._last_cpm = 1e-9
            self.assertEqual(w._finish_time(0, 1e9, False), "")
            self.assertEqual(w._finish_time(60, 60, True), "")
            self.schedule(unit=0, minutes=10.0, erase=True)
            self.assertIn("end: 23:10.", w.lbl_timed.text())

    def test_dialog_does_not_start_what_is_already_reached(self):
        from PySide6 import QtWidgets
        w, seen = self.window, []
        w.on_new_spectrum(E, FLAT, 600.0)
        w._timed_choice.update(unit=0, minutes=1.0, erase=False)

        def run(dialog):
            start = dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
            erase = next(b for b in dialog.findChildren(QtWidgets.QCheckBox) if "zero" in b.text())
            seen.append(start.isEnabled())
            erase.setChecked(True)
            seen.append(start.isEnabled())
            erase.setChecked(False)
            dialog.findChild(QtWidgets.QDoubleSpinBox).setValue(11.0)
            seen.append(start.isEnabled())
            return QtWidgets.QDialog.DialogCode.Rejected
        with mock.patch.object(QtWidgets.QDialog, "exec", run):
            w.schedule_measurement()
        self.assertEqual(seen, [False, True, True])
        self.assertIsNone(w.timed_run)

    def test_scheduled_by_counts_without_saving(self):
        self.schedule(unit=1, counts=5000, erase=False, save=False)
        self.worker.request_reset.assert_not_called()
        self.window.on_new_spectrum(E, FLAT, 10.0)
        self.assertIsNotNone(self.window.timed_run)
        self.window.on_new_spectrum(E, FLAT * 2, 20.0)
        self.assertIsNone(self.window.timed_run)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "saved")))
        self.assertTrue(self.window.btn_timed_folder.isHidden())

    def test_an_error_saves_what_there_is(self):
        self.schedule(unit=0, minutes=60.0, erase=False)
        self.window.on_new_spectrum(E, FLAT, 10.0)
        with mock.patch.object(C.app.QMessageBox, "critical"):
            self.window.handle_error("unplugged")
        self.assertIn("interrupted", self.window.lbl_timed.text())
        self.assertEqual(len(os.listdir(os.path.join(self.dir, "saved"))), 1)

    def test_cancelling_goes_on_measuring(self):
        self.schedule(unit=0, minutes=60.0, erase=False)
        self.window.btn_timed_close.click()
        self.assertIsNone(self.window.timed_run)
        self.assertIs(self.window.worker, self.worker)
        self.assertTrue(self.window.timed_strip.isHidden())

    @mock.patch.object(C.app.alarm_sound, "play")
    def test_alarm_strip_shows_from_any_function(self, _play):
        w = self.window
        w._on_page_setting("alarm_dose_on", True)
        for t in range(3):
            w._on_rate(1e9 + t, 100.0, 0.9)
        self.assertFalse(w.alarm_strip.isHidden())
        self.assertIn("0.900", w.lbl_alarm.text())
        for t in range(3, 8):
            w._on_rate(1e9 + t, 100.0, 0.1)
        self.assertIn("went off", w.lbl_alarm.text())
        w.btn_alarm_dismiss.click()
        self.assertTrue(w.alarm_strip.isHidden())
        self.assertTrue(C.app.load_settings()["alarm_dose_on"])

    def test_alarm_is_marked_in_the_plot(self):
        w, page = self.window, self.window.rate_page
        w._on_page_setting("alarm_dose_on", True)
        with mock.patch.object(C.app.alarm_sound, "play") as play:
            for t, dose in enumerate([0.1] * 5 + [0.9] * 5 + [0.1] * 5 + [0.9] * 5):
                w._on_rate(1e9 + t, 100.0, dose)
        self.assertEqual(play.call_args.args, ("double", 30))
        marks = [when - 1e9 for when, _ in page._marks]
        self.assertEqual(marks, [6, 16])  # also the second time, although the notice of the first is still there
        self.assertEqual([line.value() for line in page._marks[0][1]], [1e9 + 6] * 2)
        page._place_marks(1e9, 1e9 + 100_000)  # so close together that only the last time fits
        self.assertEqual([lines[0].label.isVisible() for _, lines in page._marks], [False, True])
        page.clear()
        self.assertEqual(page._marks, [])

    def test_alarm_sound_repeats_on_its_own(self):
        w = self.window
        w._on_page_setting("alarm_dose_on", True)
        with mock.patch.object(C.app.alarm_sound, "play") as play:
            for t in range(6):
                w._on_rate(1e9 + t, 100.0, 0.9)
            self.assertEqual(play.call_count, 1)  # the readings do not set the rhythm
            self.assertEqual(w._alarm_timer.interval(), 1406)  # two beeps at 190 bpm and one second of silence
            w._alarm_timer.stop()
            w._sound_alarm()
            self.assertEqual(play.call_count, 2)
            self.assertTrue(w._alarm_timer.isActive())
            w._alarm_timer.stop()
            w._last_rate -= 10.0  # no more readings
            w._sound_alarm()
            w._on_rate(1e9 + 6, 100.0, 0.9)
            self.assertEqual(play.call_count, 3)
            w.btn_alarm_dismiss.click()
            w._sound_alarm()
            self.assertEqual(play.call_count, 3)

    def test_choosing_a_sound_plays_and_saves_it(self):
        combo = self.window.rate_page.combo_sound
        with mock.patch.object(C.app.alarm_sound, "play") as play:
            combo.setCurrentIndex(combo.findData("siren"))
            combo.activated.emit(combo.currentIndex())
        play.assert_called_once_with("siren", 30)
        self.assertEqual(C.app.load_settings()["alarm_tone"], "siren")

    @unittest.skipUnless(sys.platform == "win32", "the calculated sounds are only played on Windows")
    def test_volume(self):
        page, sound = self.window.rate_page, C.app.alarm_sound
        with mock.patch.object(sound, "play") as play:
            page.slider_volume.setSliderDown(True)
            for value in range(79, 39, -1):
                page.slider_volume.setSliderPosition(value)
            self.assertFalse(page._volume_timer.isActive())  # silent while it is dragged, however slowly
            play.assert_not_called()
            page.slider_volume.setSliderDown(False)
            play.assert_called_once_with("double", 40)
            page.slider_volume.triggerAction(page.slider_volume.SliderAction.SliderSingleStepAdd)  # as the keyboard does
            self.assertTrue(page._volume_timer.isActive())
            page.slider_volume.setValue(40)
            page._volume_timer.timeout.emit()
            self.assertEqual(play.call_count, 2)
            self.assertFalse(page._volume_timer.isActive())
        self.assertEqual((page.lbl_volume.text(), C.app.load_settings()["alarm_volume"]), ("40%", 40))
        page.combo_sound.setCurrentIndex(page.combo_sound.findData("system"))
        page._update_sound_controls()
        self.assertFalse(page.slider_volume.isEnabled())  # that one has the volume of Windows
        loudness = [abs(np.frombuffer(sound.wav("double", v)[44:], "<i2").astype(int)).max() for v in (5, 50, 100)]
        self.assertTrue(0 < loudness[0] < loudness[1] < loudness[2] <= 32767)

    @unittest.skipUnless(sys.platform == "win32", "the calculated sounds are only played on Windows")
    def test_sounds_do_not_pile_up(self):
        sound, played = C.app.alarm_sound, []
        started, go_on = threading.Event(), threading.Event()

        def fake(data):
            played.append(data)
            started.set()
            go_on.wait(5)

        with mock.patch.object(sound, "_play_wav", fake):
            sound.play("double", 10)
            self.assertTrue(started.wait(5))
            for volume in (20, 30, 40):
                sound.play("double", volume)
            go_on.set()
            for thread in threading.enumerate():
                if thread.name.endswith("(_play_waiting)"):
                    thread.join(5)
        self.assertEqual(played, [sound.wav("double", 10), sound.wav("double", 40)])

    def test_sounds(self):
        for name in C.app.alarm_sound.SOUNDS:
            if name != "system":
                data = C.app.alarm_sound.samples(name)
                self.assertLess(len(data) / C.app.alarm_sound.RATE, C.app.alarm_sound.period(name) - 0.1)
                self.assertLessEqual(abs(data).max(), 1.0)
                self.assertGreater(abs(data).max(), 0.5)

    def test_recording_and_analysis_of_a_section(self):
        w = self.window
        for i in range(1, 7):
            w.on_new_spectrum(E, FLAT * i * 2, 10.0 * i)
        page = w.spectrogram_page
        self.assertEqual(len(page.spectrogram.samples), 5)
        with mock.patch.object(C.app.QMessageBox, "question", return_value=C.app.QMessageBox.StandardButton.Yes):
            w._analyse_section(page.spectrogram, 0.0, 20.0)
        self.assertIs(w.pages.currentWidget(), w.main_page)
        np.testing.assert_array_equal(w.last_counts, FLAT * 4)
        self.assertEqual(w.last_duration_s, 20.0)
        self.assertEqual(len(page.spectrogram.samples), 5)  # still there to look at another section

    def test_peak_areas_can_be_hidden(self):
        w = self.window
        w.on_new_spectrum(E, FLAT + 500.0 * np.exp(-0.5 * ((E - 662.0) / 24.0) ** 2), 600.0)
        self.assertEqual(len(w.peak_fills), 1)
        w._on_setting_changed("show_peak_areas", False)
        self.assertEqual(w.peak_fills, [])
        self.assertIn("±", w.table.item(0, 2).text())  # the number stays
        w._on_setting_changed("show_peak_areas", True)
        self.assertEqual(len(w.peak_fills), 1)

    def test_verdict_in_both_languages(self):
        w = self.window
        w.network = FakeNetwork({"Cs-137": 0.99})
        peak = np.round(2000 * np.exp(-0.5 * ((E - 661.7) / 22) ** 2) + 60 * np.exp(-E.clip(0) / 300))
        for language, text in (("en", "confidence"), ("es", "Confianza")):
            w.settings["language"] = language
            w._apply_language()
            w.on_new_spectrum(E, peak, 60.0)
            w.refresh_display(force_peaks=True)
            self.assertIn("Cs-137", w.lbl_verdict.text())
            self.assertIn(text, w.lbl_level.text())

    def test_nothing_is_predicted_until_there_are_enough_counts(self):
        w = self.window
        w.network = FakeNetwork({"Cs-137": 0.99})
        shape = 2000 * np.exp(-0.5 * ((E - 661.7) / 22) ** 2) + 60 * np.exp(-E.clip(0) / 300)
        for total, rows, title in ((0.9 * MIN_COUNTS, 0, "Not enough counts yet"), (1.1 * MIN_COUNTS, 5, "Cs-137")):
            w.on_new_spectrum(E, np.round(shape * total / shape.sum()), 60.0)
            w.refresh_display(force_peaks=True)
            self.assertEqual((w.ai_table.rowCount(), w.lbl_verdict.text()), (rows, i18n.tr(title)))
            self.assertEqual(w.cand_table.rowCount() > 0, rows > 0)

    def test_the_network_receives_the_background_as_it_was_measured(self):
        w = self.window
        w.network = FakeNetwork({})
        w._use_background(Background(E, FLAT * 40, 36000.0), store=False)
        w.on_new_spectrum(E, FLAT * 2, 600.0)
        w.refresh_display(force_peaks=True)
        energies, counts, background, factor = w.network.received
        self.assertAlmostEqual(factor, 600.0 / 36000.0)
        np.testing.assert_allclose(background, FLAT[:-4] * 40)
        np.testing.assert_array_equal(counts, FLAT[:-4] * 2)
        w.chk_auto_scale.setChecked(False)   # a factor set by hand is not the ratio of the times
        w.refresh_display(force_peaks=True)
        self.assertEqual(w.network.received[2:], (None, 0.0))

    def test_seeing_nothing_is_not_final_with_few_counts(self):
        w = self.window
        for total, title in ((MIN_COUNTS, "Nothing identified yet"), (20000, "No source identified")):
            w._show_verdict(judge([], [], total))
            self.assertEqual(w.lbl_verdict.text(), i18n.tr(title))

    def test_beta_does_not_look_like_an_isotope(self):
        w = self.window
        for verdict, excess, reason in ((judge([], [], 20000, 0.84, beta=True), 0.84, "84%"), (judge([(BETA, 90.0)], [], 20000), None, "90%"),
                                        (judge([(UNKNOWN, 80.0)], [], 20000), None, "80%")):
            w._show_verdict(verdict, excess)
            self.assertEqual((w.verdict_card.property("state"), w.lbl_level.text()), ("beta", i18n.tr("Isotope not identified")))
            self.assertIn(reason, w.lbl_reasons.text())
            self.assertEqual(w._identified, [])
        w._show_verdict(judge([("Cs-137", 99.0)], [], 20000))
        self.assertEqual((w.verdict_card.property("state"), w.lbl_verdict_title.text()), ("found", i18n.tr("Identified isotope(s)")))


if __name__ == "__main__":
    unittest.main()
