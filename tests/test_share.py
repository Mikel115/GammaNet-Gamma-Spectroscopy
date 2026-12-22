"""Sharing a spectrum and sending feedback. Run with: python -m unittest discover tests"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]

from gammanet import about  # noqa: E402
import common as C  # noqa: E402
from gammanet.background import Background  # noqa: E402

URL = "https://example.com/form"
SERIAL = "RC-103-001234"
E = np.linspace(5, 3000, 1024)
COUNTS = np.arange(1024, dtype=float)


class Share(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "shared.json")
        self.qt = C.app.QApplication.instance() or C.app.QApplication([])
        self.box = mock.MagicMock()
        self.box.return_value.clickedButton.return_value = self.box.return_value.addButton.return_value
        for patch in (mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(self.dir.name, "settings.json")),
                      mock.patch.object(C.app, "FEEDBACK_URL", URL), mock.patch.object(C.app, "SPECTRUM_URL", URL),
                      mock.patch.object(C.app, "QMessageBox", self.box),
                      mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(self.path, ""))):
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(about.QDesktopServices, "openUrl", return_value=True)
        self.open_url = patch.start()
        self.addCleanup(patch.stop)
        self.window = C.app.GammaSpecApp()
        self.addCleanup(self.window.close)

    def measure(self, simulated=False):
        w = self.window
        w.last_energies, w.device_energies, w.last_counts, w.last_duration_s = E + 3, E, COUNTS, 120.0
        w.spectrum_origin = (SERIAL, simulated)
        w.background = Background(E, COUNTS / 2, 3600.0, SERIAL, 1766000000.0, "Medir fondo")

    def test_file_has_the_raw_spectrum_and_nothing_that_identifies(self):
        self.measure()
        self.window.chk_sub_bg.setChecked(True)  # the raw counts are saved anyway
        self.window.btn_share.click()
        with open(self.path, encoding="utf-8") as f:
            text = f.read()
        data = json.loads(text)
        self.assertEqual(data["counts"], COUNTS.tolist())
        self.assertAlmostEqual(data["energies_kev"][0], E[0])
        self.assertEqual((data["live_time_s"], data["background"]["live_time_s"]), (120.0, 3600.0))
        self.assertEqual(data["detector"], "RC-103")
        self.assertNotIn("001234", text)
        self.assertNotIn("1766000000", text)
        self.assertEqual(set(data["background"]), {"energies_kev", "counts", "live_time_s"})
        self.assertEqual(self.open_url.call_args.args[0].toString(), URL)

    def test_nothing_is_saved_without_a_real_spectrum_or_on_cancel(self):
        self.window.share_spectrum()
        self.measure(simulated=True)
        self.window.share_spectrum()
        self.measure()
        self.box.return_value.clickedButton.return_value = None
        self.window.share_spectrum()
        self.assertFalse(os.path.exists(self.path))
        self.open_url.assert_not_called()

    def test_feedback_opens_its_form(self):
        self.window.act_feedback.trigger()
        self.assertEqual(self.open_url.call_args.args[0].toString(), URL)

    def test_hidden_without_forms(self):
        with mock.patch.object(C.app, "FEEDBACK_URL", ""), mock.patch.object(C.app, "SPECTRUM_URL", ""):
            window = C.app.GammaSpecApp()
        self.addCleanup(window.close)
        self.assertFalse(window.act_feedback.isVisible())
        self.assertTrue(window.btn_share.isHidden())
        self.assertTrue(self.window.act_feedback.isVisible())
        self.assertFalse(self.window.btn_share.isHidden())


if __name__ == "__main__":
    unittest.main()
