"""Help menu, "About" dialog and donations link. Run with: python -m unittest discover tests"""
import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

import about  # noqa: E402
import i18n  # noqa: E402

spec = importlib.util.spec_from_file_location("gammanet_app", os.path.join(REPO, "app-v20.py"))
gammanet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gammanet)
URL = "https://example.com/donate"


class AboutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()  # the user's settings.json is not read
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(gammanet, "SETTINGS_PATH", os.path.join(folder.name, "settings.json"))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(i18n.set_language, "en")

    def open_both(self, url):
        """Window and dialog as they are built when DONATE_URL is `url`."""
        with mock.patch.object(about, "DONATE_URL", url), mock.patch.object(gammanet, "DONATE_URL", url):
            return gammanet.GammaSpecApp(), about.AboutDialog(gammanet.logo_pixmap(90))

    def test_hidden_without_url(self):
        window, dialog = self.open_both("")
        self.assertFalse(window.act_donate.isVisible())
        self.assertTrue(dialog.btn_donate.isHidden())

    def test_shown_with_url(self):
        window, dialog = self.open_both(URL)
        self.assertTrue(window.act_donate.isVisible())
        self.assertFalse(dialog.btn_donate.isHidden())

    def test_buttons_open_the_page(self):
        window, dialog = self.open_both(URL)
        with mock.patch.object(about, "DONATE_URL", URL), mock.patch.object(gammanet, "DONATE_URL", URL), \
                mock.patch.object(about.QDesktopServices, "openUrl", return_value=True) as open_url:
            window.act_donate.trigger()
            dialog.btn_donate.click()
        self.assertEqual([call.args[0].toString() for call in open_url.call_args_list], [URL, URL])

    def test_both_languages(self):
        window, _ = self.open_both(URL)
        for code, menu, rights, unofficial in (
            ("en", ["☕ Support GammaNet", "About GammaNet"], "noncommercial use under the PolyForm Strict License", "Unofficial"),
            ("es", ["☕ Apoyar GammaNet", "Acerca de GammaNet"], "uso no comercial con la licencia PolyForm Strict", "no oficial"),
        ):
            window.settings["language"] = code
            window._apply_language()
            self.assertEqual([window.act_donate.text(), window.act_about.text()], menu)
            dialog = about.AboutDialog(gammanet.logo_pixmap(90))
            text = "\n".join(label.text() for label in dialog.findChildren(QLabel))
            for expected in (about.APP_VERSION, about.APP_AUTHOR, rights, unofficial):
                self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
