"""PDF report. Run with: python -m unittest discover tests"""
import os
import re
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_regions_page import C, RegionsCase  # noqa: E402
from test_activity import SERIAL, lines  # noqa: E402
from test_professional import file_spectrum  # noqa: E402
from gammanet import activity as act, report  # noqa: E402


class ReportTest(RegionsCase):
    """With the window and the spectra of the tests of the regions."""

    def path(self):
        return os.path.join(self.folder, "report.pdf")

    def save(self, accept=True, path=None, **fields):
        """Press the button and answer its dialogs. Returns the texts that were drawn."""
        texts = []
        draw = report._Drawing.text

        def fill(dialog):
            dialog.title.setText(fields.get("title", dialog.title.text()))
            dialog.notes.setPlainText(fields.get("notes", ""))
            dialog.chk_fits.setChecked(fields.get("fits", True))
            dialog.chk_analysis.setChecked(fields.get("analysis", True))
            dialog.chk_serial.setChecked(fields.get("serial", False))
            return C.app.QDialog.DialogCode.Accepted if accept else C.app.QDialog.DialogCode.Rejected

        with mock.patch.object(C.app.ReportDialog, "exec", fill), \
                mock.patch.object(C.app.QFileDialog, "getSaveFileName", return_value=(path or self.path(), "")), \
                mock.patch.object(C.app.QDesktopServices, "openUrl") as opened, \
                mock.patch.object(report._Drawing, "text", lambda s, rect, t, *a, **k: (texts.append(t), draw(s, rect, t, *a, **k))):
            self.window.btn_report.click()
        self.opened = opened.called
        return texts

    def pages(self):
        with open(self.path(), "rb") as f:
            data = f.read()
        self.assertTrue(data.startswith(b"%PDF"))
        return len(re.findall(rb"/Type\s*/Page\b", data))

    def start(self):
        self.open([(661.7, 3000)])
        self.window.spectrum_origin = ("RC-110-123456", False)
        self.window.btn_regions.click()

    def test_contents(self):
        self.start()
        texts = self.save(title="My sample", fits=True)
        self.assertTrue(self.opened)
        self.assertGreaterEqual(self.pages(), 1)
        for text in ("My sample", "Cs-137 (662)", "RC-110", f"Page 1 of {self.pages()}"):
            self.assertTrue(any(text in t for t in texts), text)
        self.assertFalse(any("123456" in t for t in texts))  # private unless the user asks for it
        self.assertTrue(any("123456" in t for t in self.save(serial=True)))
        self.assertNotIn("Fits", self.save(fits=False))

    def test_the_other_analyses(self):
        with mock.patch.dict(os.environ, GAMMANET_CONFIG_DIR=self.folder):
            act.save_geometries([act.Geometry("jar", SERIAL, act.calibrate("Cs-137", 1000.0, 0.02, lines("Cs-137", 1000.0)))])
            self.window._predict = lambda *_: [("Serie Ra-226", 99.0, 0.3)]
            self.window._show_spectrum(file_spectrum({"Serie Ra-226": 3000}))
            self.window.btn_regions.click()
            self.window.activity_page.spin_mass.setValue(100.0)
            texts = self.save()
            for text in ("Activity", "Composition", "Gamma lines of the identified radionuclides", "Ra-226 series", "Background", "Pb-214", "Detected"):
                self.assertIn(text, texts)
            self.assertTrue(any("kBq" in t for t in texts))   # per kg
            texts = self.save(analysis=False)
            for text in ("Activity", "Composition", "Gamma lines of the identified radionuclides"):
                self.assertNotIn(text, texts)
        self.window._show_spectrum(file_spectrum({"Serie Ra-226": 3000}, background=False))
        texts = self.save()   # without background there is neither activity nor composition
        self.assertNotIn("Composition", texts)
        self.assertNotIn("Activity", texts)
        self.assertIn("Gamma lines of the identified radionuclides", texts)

    def test_long_notes_take_more_pages(self):
        self.start()
        self.save()
        pages = self.pages()
        self.save(notes="word " * 6000 + "\n" + "x" * 5000)
        self.assertGreater(self.pages(), pages + 2)

    def test_many_peaks_and_none(self):
        self.start()
        for energy in range(100, 2600, 60):
            self.page.add_region(energy)
        self.save()
        self.assertGreater(self.pages(), 3)
        self.page.regions, self.page.rows, self.page.fits = [], [], []
        self.page.refresh()
        self.save()

    def test_cancel_and_errors(self):
        with mock.patch.object(C.app.QMessageBox, "information") as notice:
            self.save()
        self.assertTrue(notice.called)
        self.assertFalse(os.path.exists(self.path()))  # there is no spectrum
        self.start()
        self.save(accept=False)
        self.assertFalse(os.path.exists(self.path()))
        with mock.patch.object(C.app.QMessageBox, "critical") as error:
            self.save(path=os.path.join(self.folder, "missing", "report.pdf"))
        self.assertTrue(error.called)
        self.assertFalse(self.opened)

    def test_ticks(self):
        self.assertEqual(report.ticks(0, 1000, 5), [0, 200, 400, 600, 800, 1000])


if __name__ == "__main__":
    unittest.main()
