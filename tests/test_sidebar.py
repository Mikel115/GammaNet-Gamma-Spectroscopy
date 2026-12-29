"""Side bar: showing, hiding and remembering it. Run with: python -m unittest discover tests"""
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]

import common as C  # noqa: E402
from gammanet import i18n  # noqa: E402


class SidebarTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()  # the user's settings.json is neither read nor changed
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(C.app, "SETTINGS_PATH", os.path.join(folder.name, "settings.json"))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(i18n.set_language, "en")
        self.qt = C.app.QApplication.instance() or C.app.QApplication([])

    def window(self):
        window = C.app.GammaSpecApp()
        self.addCleanup(window.close)
        return window

    def test_the_button_hides_it_and_the_choice_is_remembered(self):
        window = self.window()
        self.assertFalse(window.sidebar.isHidden())
        window.btn_sidebar.click()
        self.assertTrue(window.sidebar.isHidden())
        self.assertIn("Show the side bar", window.btn_sidebar.toolTip())
        again = self.window()
        self.assertTrue(again.sidebar.isHidden())
        again.btn_sidebar.click()
        self.assertFalse(again.sidebar.isHidden())
        self.assertEqual(again.sidebar.width(), again.sidebar.WIDTH + again.sidebar.GAP)

    def test_the_slide_ends_in_the_last_state_asked_for(self):
        window = self.window()
        window.show()
        for clicks, is_open in ((1, False), (1, True), (2, True), (3, False)):
            for _ in range(clicks):
                window.btn_sidebar.click()
            animation = window.sidebar._animation
            animation.setCurrentTime(animation.duration())
            self.assertEqual(window.sidebar.isVisible(), is_open)

    def test_it_shows_that_the_list_goes_on(self):
        window = self.window()
        window.resize(1300, 700)
        window.show()
        self.qt.processEvents()
        more, bar = window.sidebar.more_below, window.sidebar._scroll.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        self.assertTrue(more.isVisible())
        view = window.sidebar._scroll.viewport().geometry()
        self.assertEqual((more.geometry().bottom(), more.width()), (view.bottom(), view.width()))
        bar.setValue(bar.maximum())
        self.assertFalse(more.isVisible())
        bar.setValue(0)
        self.assertTrue(more.isVisible())
        window.resize(1300, 1600)   # everything fits
        self.qt.processEvents()
        self.assertEqual((bar.maximum(), more.isVisible()), (0, False))

    def test_the_buttons_stay_still_from_one_function_to_another(self):
        window = self.window()
        for widget in window.sidebar.findChildren(C.app.QPushButton) + window.sidebar.findChildren(C.app.QLabel):
            widget.setText("x")     # without the fonts of Windows, the texts do not fit in the width of the bar
        window.resize(1300, 868)    # the options of some functions fit, and those of others do not
        window.show()
        self.qt.processEvents()
        buttons = [button for button, _, _ in window.functions]
        bar = window.sidebar._scroll.verticalScrollBar()
        places = lambda: [button.mapTo(window, button.rect().topLeft()).toTuple() + button.size().toTuple() for button in buttons]
        before, scrolls = places(), set()
        for button in buttons + buttons[::-1]:
            button.click()
            self.assertEqual(places(), before)      # at once, before anything is painted
            self.qt.processEvents()
            self.assertEqual(places(), before)
            self.assertEqual(bar.isEnabled(), bar.maximum() > 0)
            scrolls.add(bar.isEnabled())
        self.assertEqual(scrolls, {False, True})

    def test_the_active_button_can_be_read_under_the_mouse(self):
        window = self.window()
        window.show()
        self.addCleanup(C.app.apply_theme, self.qt, False)
        for dark in (False, True):
            C.app.apply_theme(self.qt, dark)
            button = next(b for b in window.sidebar.findChildren(C.app.QPushButton) if b.isChecked())
            self.qt.processEvents()
            button.setAttribute(C.app.Qt.WidgetAttribute.WA_UnderMouse, True)
            color = button.grab().toImage().pixelColor(button.width() - 12, button.height() // 2)
            self.assertEqual(color.name(), C.app.theme.C_ACCENT)

    def test_nothing_opens_as_a_window_while_the_app_is_built(self):
        """A widget shown before it has a parent flashes on the screen as a small window."""
        shown = []

        class Watch(C.app.QWidget):
            def eventFilter(self, widget, event):
                if event.type() == C.app.QEvent.Type.Show and isinstance(widget, C.app.QWidget) and widget.isWindow():
                    shown.append(widget)
                return False
        watch = Watch()
        self.qt.installEventFilter(watch)
        self.addCleanup(self.qt.removeEventFilter, watch)
        window = self.window()
        self.assertEqual(shown, [])
        window.show()
        self.assertEqual(shown, [window])

    def test_share_and_feedback_are_there_in_every_page(self):
        window = self.window()
        window.show()
        for page in (window.main_page, window.dose_page):
            window._show_function(page)
            self.assertTrue(window.btn_share.isVisible() and window.btn_feedback.isVisible())

    def test_an_option_leaves_the_settings_page(self):
        window = self.window()
        window.btn_settings.click()
        self.assertIs(window.pages.currentWidget(), window.settings_page)
        with mock.patch.object(C.app.QMessageBox, "information"):
            window.btn_export.click()  # there is no spectrum to save
        self.assertIs(window.pages.currentWidget(), window.main_page)

    def test_each_function_shows_its_page_and_its_options(self):
        window = self.window()
        page, button, option = C.app.QWidget(), C.app.QPushButton("Other"), C.app.QPushButton("Option")
        window._add_function(button, page, ((C.app.QLabel("Title"), (option,)),))
        window._show_function(window.main_page)
        spectrum, other = window.functions[0][2], window.functions[-1][2]
        self.assertEqual((spectrum.isHidden(), other.isHidden()), (False, True))
        button.click()
        self.assertIs(window.pages.currentWidget(), page)
        self.assertEqual((spectrum.isHidden(), other.isHidden()), (True, False))
        self.assertEqual((window.btn_spectrum.isChecked(), button.isChecked()), (False, True))
        window.btn_settings.click()
        self.assertFalse(button.isChecked())
        button.click()  # comes back from the settings
        self.assertIs(window.pages.currentWidget(), page)
        button.click()  # a second click does not leave it unmarked
        self.assertTrue(button.isChecked())
        window.btn_spectrum.click()
        self.assertIs(window.pages.currentWidget(), window.main_page)

    def test_background_options_are_off_while_it_is_measured(self):
        window = self.window()
        window.bg_run = {"target_s": 3600, "started": True}
        window._update_bg_strip()
        self.assertFalse(window.btn_side_measure_bg.isEnabled() or window.btn_open.isEnabled())
        window.bg_run = None
        window._update_bg_strip()
        self.assertTrue(window.btn_side_measure_bg.isEnabled() and window.btn_open.isEnabled())


if __name__ == "__main__":
    unittest.main()
