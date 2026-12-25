"""Light and dark mode. Run with: python -m unittest discover tests"""
import json
import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_regions_page import C, RegionsCase  # noqa: E402
from gammanet import report, splash, theme  # noqa: E402


def contrast(a, b):
    def light(color):
        parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    high, low = sorted((light(a), light(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class Palettes(unittest.TestCase):
    def test_same_names_and_readable_texts(self):
        self.assertEqual(set(theme.LIGHT), set(theme.DARK))
        for colors in (theme.LIGHT, theme.DARK):
            pairs = [(colors[text], colors[back]) for text in ("C_TEXT", "C_TEXT_DIM") for back in ("C_BG", "C_SIDEBAR", "C_RAISED")]
            pairs += [(colors["C_ON_ACCENT"], colors["C_ACCENT"])]
            pairs += [(text, back) for back, _, text in (colors[n] for n in colors if n.startswith("S_"))]
            for text, back in pairs:
                self.assertGreater(contrast(text, back), 4.5, (text, back))


class Switch(RegionsCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(C.app.apply_theme, self.qt, False)
        self.window.show()
        self.switch = self.window.theme_switch

    def change(self, dark):
        self.switch.click()
        end = time.time() + 10
        while self.window.settings["dark"] != dark and time.time() < end:
            self.qt.processEvents()
        self.assertEqual(self.window.settings["dark"], dark)

    def curves(self):
        w = self.window
        return [item.opts["pen"].color().name() for item in (
            w.curve, w.regions_page.curve, w.composition_page.bg_curve, w.nuclides_page.curve, w.spectrogram_page.curve)]

    def test_changes_everything_and_is_remembered(self):
        self.open([(661.7, 9000)])
        self.assertFalse(theme.is_dark)
        before, spectrum = self.curves(), self.window.curve.getData()[1].copy()
        self.change(True)
        self.assertTrue(theme.is_dark)
        self.assertFalse(set(before) & set(self.curves()))
        self.assertIn(theme.DARK["C_BG"], self.qt.styleSheet())
        self.assertEqual(self.window.plot_widget.backgroundBrush().color().name(), theme.DARK["C_SURFACE"])
        self.assertTrue((self.window.curve.getData()[1] == spectrum).all())     # the measurement is still there
        with open(C.app.SETTINGS_PATH, encoding="utf-8") as f:
            self.assertIs(json.load(f)["dark"], True)
        with mock.patch.object(splash, "SETTINGS_PATH", C.app.SETTINGS_PATH):
            self.assertTrue(splash.saved_dark())
        again = C.app.GammaSpecApp()
        self.addCleanup(again.close)
        self.assertTrue(again.theme_switch.isChecked())
        self.change(False)
        self.assertEqual(self.curves(), before)

    def test_says_what_it_does_in_both_languages(self):
        self.assertEqual(self.switch.toolTip(), "Switch to dark mode")
        self.change(True)
        self.window._on_setting_changed("language", "es")
        self.assertEqual(self.switch.toolTip(), "Cambiar al modo claro")

    def test_two_quick_clicks_leave_it_as_it_was(self):
        self.switch.click()
        self.switch.click()
        end = time.time() + 0.6
        while time.time() < end:
            self.qt.processEvents()
        self.assertFalse(self.window.settings["dark"] or theme.is_dark or self.switch.isChecked())

    def test_the_report_is_always_light(self):
        self.change(True)
        self.assertEqual(report.PAPER.C_TEXT, theme.LIGHT["C_TEXT"])

    def test_without_settings_it_is_light(self):
        with mock.patch.object(splash, "SETTINGS_PATH", os.path.join(self.folder, "none.json")):
            self.assertFalse(splash.saved_dark())


if __name__ == "__main__":
    unittest.main()
