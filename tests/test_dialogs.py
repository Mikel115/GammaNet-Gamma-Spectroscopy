"""Welcome window and dialog to open a spectrum. Run with: python -m unittest discover tests"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent  # noqa: E402

import common as C  # noqa: E402
import i18n  # noqa: E402
import open_dialog  # noqa: E402
import updater  # noqa: E402
import welcome  # noqa: E402


class DialogsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()  # the user's settings.json is neither read nor changed
        self.addCleanup(folder.cleanup)
        self.settings_path = os.path.join(folder.name, "settings.json")
        patch = mock.patch.object(C.app, "SETTINGS_PATH", self.settings_path)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(i18n.set_language, "en")
        self.qt = C.app.QApplication.instance() or C.app.QApplication([])
        self.window = C.app.GammaSpecApp()
        self.addCleanup(self.window.close)

    def drag(self, dialog, *paths):
        """Drag the files over the dialog; returns what drops them."""
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(path) for path in paths])
        args = Qt.DropAction.CopyAction, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        dialog.dragEnterEvent(QDragEnterEvent(QPointF(5, 5), *args))
        return lambda: dialog.dropEvent(QDropEvent(QPointF(5, 5), *args))

    def test_drop_a_file(self):
        dialog = open_dialog.OpenSpectrumDialog()
        drop = self.drag(dialog, "C:/data/a.XML")
        self.assertEqual(dialog.zone.property("state"), "over")
        drop()
        self.assertEqual((dialog.result(), dialog.path), (1, "C:/data/a.XML"))

    def test_files_that_cannot_be_opened_are_refused(self):
        dialog = open_dialog.OpenSpectrumDialog()
        for paths in (("C:/data/a.pdf",), ("C:/data/a.xml", "C:/data/b.xml")):
            self.drag(dialog, *paths)()
            self.assertEqual((dialog.zone.property("state"), dialog.result(), dialog.path), ("bad", 0, ""))
            dialog.dragLeaveEvent(QDragLeaveEvent())
            self.assertEqual(dialog.lbl_title.text(), "Drag the file here")

    def test_the_button_opens_the_chosen_file(self):
        def run(dialog):
            with mock.patch.object(open_dialog.QFileDialog, "getOpenFileName", return_value=(chosen, "")):
                dialog.btn_browse.click()
            return dialog.result()

        for chosen, opened in (("", []), ("C:/data/a.csv", [mock.call("C:/data/a.csv")])):
            with mock.patch.object(C.app.OpenSpectrumDialog, "exec", run), \
                    mock.patch.object(self.window, "open_spectrum_file") as open_file:
                self.window.btn_open.click()
            self.assertEqual(open_file.call_args_list, opened)

    def test_welcome_can_be_turned_off_and_on_again(self):
        self.assertTrue(self.window.settings["show_welcome"])
        self.window.show_welcome()
        self.window.welcome.chk_show.setChecked(False)
        with open(self.settings_path, encoding="utf-8") as f:
            self.assertFalse(json.load(f)["show_welcome"])
        self.window.welcome.btn_start.click()
        self.assertIsNone(self.window.welcome)
        self.window.settings_page.restore_defaults()
        self.assertTrue(self.window.settings["show_welcome"])

    def test_links_of_the_welcome(self):
        self.window.show_welcome()
        with mock.patch.object(welcome, "open_page") as page, mock.patch.object(C.app.AboutDialog, "exec") as about:
            for button in (self.window.welcome.btn_feedback, self.window.welcome.btn_donate, self.window.welcome.btn_about):
                button.click()
        self.assertEqual([call.args[0] for call in page.call_args_list], [welcome.FEEDBACK_URL, welcome.DONATE_URL])
        about.assert_called_once()

    def test_updates_are_told_in_the_welcome(self):
        w = self.window
        w.show_welcome()
        dialog = w.welcome
        with mock.patch.object(C.app, "UpdateCheck") as check:
            w.check_updates()
            dialog.btn_check.click()  # while the automatic check is in progress
            check.assert_called_once()
        w._on_update_checked(None)
        self.assertIn("latest version", dialog.lbl_update.text())
        self.assertTrue(dialog.btn_update.isHidden())
        with mock.patch.object(C.app, "UpdateCheck"):
            dialog.btn_check.click()
        w._on_update_checked(OSError("<no network>"))
        self.assertIn("&lt;no network&gt;", dialog.lbl_update.text())
        with mock.patch.object(C.app, "UpdateCheck"):
            w.check_updates()
        w._on_update_checked(updater.Release("9.0.0", "", 0, ""))
        self.assertIn("9.0.0", dialog.lbl_update.text())
        with mock.patch.object(C.app, "open_page") as page:  # from the code, the update is only a link
            dialog.btn_update.click()
        page.assert_called_once()
        self.assertIsNone(w.welcome)


if __name__ == "__main__":
    unittest.main()
