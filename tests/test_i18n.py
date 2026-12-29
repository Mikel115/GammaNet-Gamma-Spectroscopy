"""
Languages of the interface. Run with: python -m unittest discover tests

The window is created with its own settings file, so the user's one is neither read nor changed.
"""
import ast
import json
import os
import string
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench"), os.path.join(REPO, "tests")]

import common as C  # noqa: E402
from gammanet import i18n  # noqa: E402
from gammanet.isotopes import ISOTOPE_LIBRARY  # noqa: E402
from gammanet.network import Network  # noqa: E402
from gammanet.paths import NETWORK_PATH  # noqa: E402
from fake_network import FakeNetwork  # noqa: E402


def fields(text):
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


class Strict(dict):
    """Translations that fail, instead of falling back to English, when one is missing."""
    def get(self, key, default=None):
        return self[key]


class Translations(unittest.TestCase):
    def test_every_text_in_the_code_is_translated(self):
        nodes = []
        for name in ("app.py", "phenomena.py", "about.py", "spectra.py", "updater.py", "rate_page.py", "spectrogram_page.py",
                     "open_dialog.py", "summary_page.py", "ratios_page.py", "theme_switch.py", "regions_page.py", "refined_page.py", "resolution_dialog.py", "report.py", "composition_page.py", "activity_page.py", "nuclides_page.py", "dose_page.py", "quality_page.py", "batch_page.py", "welcome.py", "calibration_dialog.py"):
            with open(os.path.join(REPO, "gammanet", name), encoding="utf-8") as f:
                nodes += ast.walk(ast.parse(f.read()))
        found = set()
        for node in nodes:
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if name == "tr" or name == "_set_status":
                    args = node.args[:1]
                elif name in ("bind", "label"):
                    args = node.args[1:2]
                elif name == "emit" and node.func.value.attr == "status_changed":
                    args = node.args
                else:
                    continue
                found |= {a.value for a in args if isinstance(a, ast.Constant)}
        self.assertGreater(len(found), 80)
        self.assertEqual(found - set(i18n.ES), set())

    def test_same_placeholders(self):
        for en, es in i18n.ES.items():
            self.assertEqual(fields(en), fields(es), en)

    def test_class_names_have_an_english_one(self):
        names = set(Network(NETWORK_PATH).labels) | {line[0] for line in ISOTOPE_LIBRARY}
        names |= set(C.app.DAUGHTER_TO_CHAIN.values()) | set(C.app.DECAY_CHAIN_MAP)
        for name in names:
            shown = i18n.LABELS_EN.get(name, name)
            self.assertTrue(shown.isascii(), shown)
            self.assertNotIn("Serie ", shown)


class Window(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.addCleanup(i18n.set_language, "en")
        self.path = os.path.join(self.dir.name, "settings.json")
        for patch in (mock.patch.object(C.app, "SETTINGS_PATH", self.path),
                      mock.patch.object(C.app, "user_data_dir", return_value=self.dir.name),  # nor the user's calibration
                      mock.patch.object(i18n, "ES", Strict(i18n.ES))):
            patch.start()
            self.addCleanup(patch.stop)
        self.qt = C.app.QApplication.instance() or C.app.QApplication([])

    def window(self):
        window = C.app.GammaSpecApp()
        self.addCleanup(window.close)
        return window

    @staticmethod
    def choose(window, code):
        combo = next(c for c in window.settings_page.findChildren(C.app.QComboBox) if c.findData(code) >= 0)
        combo.setCurrentIndex(combo.findData(code))

    def test_english_by_default_also_with_older_settings(self):
        self.assertEqual(self.window().btn_reset.text(), "Clear")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"interval_ms": 300}, f)
        window = self.window()
        self.assertEqual((window.btn_reset.text(), window.settings["interval_ms"]), ("Clear", 300))

    def test_a_typed_comma_is_not_taken_as_thousands(self):
        spin = self.window().spin_bg_scale
        self.assertEqual(spin.text(), "x1.0000")
        self.assertEqual(spin.validate("x2,5", 4)[0], C.app.QDoubleSpinBox().validate("z", 1)[0])  # invalid

    def test_change_with_a_spectrum_on_screen_and_remember(self):
        window = self.window()
        window.network = FakeNetwork({"K-40": 0.99})
        e = np.linspace(0, 3000, 1024)
        window.on_new_spectrum(e, np.round(2000 * np.exp(-0.5 * ((e - 1460.8) / 28) ** 2)), 60.0)
        self.choose(window, "es")
        self.assertEqual(window.btn_reset.text(), "Limpiar")
        self.assertEqual(window.lbl_status.text(), "● Desconectado")
        self.assertEqual(window.lbl_rate_title.text(), "Cuentas por minuto")
        self.assertEqual(window.table.horizontalHeaderItem(2).text(), "Área neta")
        self.assertIn("Espectro", window.lbl_legend.text())
        self.assertIn("Sin fondo", window.lbl_bg_info.text())
        self.assertEqual(window.lbl_total_value.text(), i18n.number(window.last_counts.sum()))
        self.assertIn(".", window.lbl_total_value.text())
        window.update_metrics(12345.0, 0.123)
        self.assertEqual((window.lbl_cpm_value.text(), window.lbl_dose_value.text()), ("12.345", "0,123 µSv/h"))
        self.assertRegex(window.table.item(0, 0).text(), r"^1\.4\d\d,\d$")
        self.assertIn("pico", [window.ai_table.item(r, 2).text() for r in range(5)])

        window.settings_page.restore_defaults()  # keeps the language
        again = self.window()
        self.assertEqual(again.btn_reset.text(), "Limpiar")
        self.choose(again, "en")
        self.assertEqual(again.btn_reset.text(), "Clear")
        self.choose(window, "en")
        self.assertEqual((window.lbl_cpm_value.text(), window.lbl_dose_value.text()), ("12,345", "0.123 µSv/h"))
        self.assertEqual(again.table.horizontalHeaderItem(2).text(), "Net area")


if __name__ == "__main__":
    unittest.main()
