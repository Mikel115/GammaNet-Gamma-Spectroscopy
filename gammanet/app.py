"""
Main window of GammaNet. main.py opens it, after the loading screen.
"""
import csv
import html
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta
from collections import deque
import numpy as np
from scipy.ndimage import gaussian_filter1d
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTableWidget, QTableWidgetItem, QCheckBox,
    QHeaderView, QMessageBox, QFrame, QFileDialog, QSlider, QDoubleSpinBox,
    QDialog, QDialogButtonBox, QGridLayout, QMenu, QSplitter, QStackedWidget,
    QStyledItemDelegate, QStyle, QSpinBox, QComboBox, QInputDialog, QScrollArea
)
from PySide6.QtCore import (
    QCoreApplication, QEvent, QLibraryInfo, QLocale, QPoint, QRectF, QSize, Qt, QThread, QTimer, QTranslator, QUrl, Signal
)
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPainter, QPalette, QPixmap, QShortcut
)
from PySide6.QtSvg import QSvgRenderer
import pyqtgraph as pg

from gammanet import alarm_sound, nuclides, phenomena, theme, updater
from gammanet.about import APP_VERSION, DONATE_URL, FEEDBACK_URL, SPECTRUM_URL, AboutDialog, open_page
from gammanet.background import (
    MAX_AGE_DAYS, MIN_BACKGROUND_S, Background, beta_excess, delete_background, fwhm_kev, load_background,
    peak_areas, rebin, save_background, significant_peaks, small_peaks,
)
from gammanet.calibration_dialog import CalibrationDialog
from gammanet.activity_page import ActivityPage
from gammanet.batch_page import BatchPage
from gammanet.hover_tip import PlotTips, closes
from gammanet.nuclides_page import NuclidesPage
from gammanet.plots import paint_plot
from gammanet.quality_page import QualityPage
from gammanet.dose_page import DosePage
from gammanet.composition_page import CompositionPage, Sample
from gammanet.i18n import LANGUAGES, Texts, label_name, number, set_language, tr
from gammanet.isotopes import identify_peak, label_scores, score_isotopes
from gammanet.network import Network
from gammanet.open_dialog import OpenSpectrumDialog, dropped_file
from gammanet.paths import ICON_LOGO_PATH, LOGO_PATH, NETWORK_PATH, SETTINGS_PATH, SIMULATION_PATH, user_data_dir, write_json
from gammanet.rate_page import Alarm, RatePage
from gammanet.ratios_page import RatiosPage
from gammanet.refined_page import RefinedPage
from gammanet.regions_page import Analysis, RegionsPage
from gammanet.resolution import save as save_resolution
from gammanet.resolution_dialog import ResolutionDialog
from gammanet.report import Report, ReportDialog, write_report
from gammanet.share import detector_model, save_shared_spectrum, shared_spectrum
from gammanet.sidebar import ICON_GAP, Sidebar, line_icon
from gammanet.spectra import EXTENSIONS, Spectrum, read_spectra, write_n42, write_rcspg, write_spe, write_xml
from gammanet.spectrogram import Recorder
from gammanet.spectrogram_page import SpectrogramPage, clock
from gammanet.summary_page import Result, SummaryPage
from gammanet.theme_switch import ThemeSwitch
from gammanet.verdict import CLASS_ISOTOPES, MIN_COUNTS, RADIUM, SEEN_PCT, SURE_PCT, judge, shown_candidates, supported_isotopes
from gammanet.welcome import WelcomeDialog

# Values of Background.source. They are stored in the user's files: do not translate or change them
SOURCE_ASSISTANT = "Medir fondo"
SOURCE_CURRENT = "Medida actual"
SOURCE_SIMULATION = "Simulación"

# Hierarchical grouping of decay chains (parent isotope -> daughters).
# The names are those of the neural network; label_name() gives the one to show
DECAY_CHAIN_MAP = {
    "Serie Th-232": ["Ac-228", "Pb-212", "Bi-212", "Tl-208"],
    "Serie U-238": ["Th-234", "U-235", "Ra-226", "Pb-214", "Bi-214", "Pb-210"],
    "Serie Ra-226": ["Ra-226", "Pb-214", "Bi-214", "Pb-210"],
}
DAUGHTER_TO_CHAIN = {
    "Ac-228": "Serie Th-232",
    "Pb-212": "Serie Th-232",
    "Bi-212": "Serie Th-232",
    "Tl-208": "Serie Th-232",
    "Th-234": "Serie U-238",
    "Ra-226": "Serie Ra-226 / U-238",
    "Pb-214": "Serie Ra-226 / U-238",
    "Bi-214": "Serie Ra-226 / U-238",
    "Pb-210": "Serie Ra-226 / U-238",
}

# Safely load the libusb backend on Windows
try:
    import usb.core
    import usb.backend.libusb1
    import libusb_package
    _LIBUSB_BACKEND = usb.backend.libusb1.get_backend(
        find_library=libusb_package.find_library
    )
except ImportError:
    _LIBUSB_BACKEND = None

try:
    from radiacode import RadiaCode
    from radiacode.transports.usb import DeviceNotFound
    HAS_RADIACODE = True
except ImportError:
    HAS_RADIACODE = False
    DeviceNotFound = None


def usb_error_text(e):
    """What went wrong when connecting over USB, and what the user can do about it."""
    if DeviceNotFound is not None and isinstance(e, DeviceNotFound):
        return tr("No Radiacode was found over USB. Check that it is switched on and connected with a data "
                  "cable, then press \"Connect USB\" again.")
    # libusb found the Radiacode but cannot open it: on Windows it needs the WinUSB driver
    if isinstance(e, NotImplementedError) and sys.platform == "win32":
        return tr("Windows found the Radiacode, but GammaNet cannot open it: it needs the WinUSB driver, "
                  "which you install once with Zadig (https://zadig.akeo.ie).\n\n"
                  "1. Connect the Radiacode and open Zadig.\n"
                  "2. In \"Options\", tick \"List All Devices\".\n"
                  "3. Choose your RadiaCode in the list (USB ID 0483 F123).\n"
                  "4. Choose \"WinUSB\" as the driver and press \"Replace Driver\" or \"Install Driver\".\n"
                  "5. Unplug the Radiacode, plug it in again and press \"Connect USB\".\n\n"
                  "Details: {e}", e=e)
    if type(e).__name__ == "NoBackendError":
        return tr("The USB library (libusb) could not be loaded. Extract the whole .zip again and keep "
                  "GammaNet.exe next to its \"_internal\" folder.")
    if getattr(e, "backend_error_code", None) in (-3, -6):  # LIBUSB_ERROR_ACCESS, LIBUSB_ERROR_BUSY
        return tr("The Radiacode is in use by another program. Close it (for example the official Radiacode "
                  "app) and press \"Connect USB\" again.\n\nDetails: {e}", e=e)
    return tr("USB connection error: {e}", e=e)


def app_style() -> str:
    return f"""
QWidget {{
    color: {theme.C_TEXT};
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}}
QMainWindow, QDialog {{ background-color: {theme.C_BG}; }}
QWidget:disabled {{ color: {theme.C_TEXT_OFF}; }}
QToolTip {{
    background-color: {theme.C_RAISED};
    color: {theme.C_TEXT};
    border: 1px solid {theme.C_BORDER};
    padding: 4px;
}}
QFrame#hoverTip {{ background-color: {theme.C_RAISED}; border: 1px solid {theme.C_BORDER}; }}
QFrame#hoverTip QLabel {{ background: transparent; }}
QFrame#card {{
    background-color: {theme.C_SURFACE};
    border: 1px solid {theme.C_BORDER};
    border-radius: 4px;
}}
QFrame#sidebar {{ background-color: {theme.C_SIDEBAR}; border-radius: 4px; }}
QFrame#sideBottom {{ background-color: {theme.C_SURFACE}; border: 1px solid {theme.C_BORDER}; border-radius: 4px; }}
QScrollArea#sideScroll, QWidget#sideContent {{ background-color: {theme.C_SIDEBAR}; }}
QScrollArea#card, QWidget#sidePanel {{ background-color: {theme.C_SURFACE}; }}
QFrame#separator {{ background-color: {theme.C_BORDER}; }}
QLabel#appTitle {{ font-size: 17px; font-weight: 600; }}
QLabel#panelTitle {{ font-size: 13px; font-weight: 600; padding-top: 4px; }}
QLabel#dim {{ color: {theme.C_TEXT_DIM}; font-size: 12px; }}
QLabel#regionsTitle {{ font-size: 20px; font-weight: 700; }}
QLabel#regionValue {{ font-size: 15px; font-weight: 600; padding-bottom: 5px; border-bottom: 1px solid {theme.C_BORDER}; }}
QLabel#emptyTitle {{ font-size: 18px; font-weight: 600; }}
QLabel#welcomeTitle {{ font-size: 24px; font-weight: 600; }}
QLabel#metricTitle {{ color: {theme.C_TEXT_DIM}; font-size: 12px; }}
QLabel#metricValue {{ font-size: 21px; font-weight: 600; }}
QLabel#statusBadge {{
    background-color: {theme.C_RAISED};
    color: {theme.C_TEXT_DIM};
    border: 1px solid {theme.C_BORDER};
    border-radius: 12px;
    padding: 3px 12px;
    font-size: 12px;
}}
QLabel#statusBadge[state="ok"] {{
    background-color: {theme.S_OK[0]};
    color: {theme.S_OK[2]};
    border-color: {theme.S_OK[1]};
}}
QLabel#statusBadge[state="busy"] {{
    background-color: {theme.S_WARN[0]};
    color: {theme.S_WARN[2]};
    border-color: {theme.S_WARN[1]};
}}
QFrame#bgStrip {{
    background-color: {theme.C_SURFACE};
    border: 1px solid {theme.C_BORDER};
    border-radius: 4px;
}}
QFrame#bgStrip[state="warn"] {{ background-color: {theme.S_WARN[0]}; border-color: {theme.S_WARN[1]}; }}
QFrame#bgStrip[state="alarm"] {{ background-color: {theme.S_ALARM[0]}; border-color: {theme.S_ALARM[1]}; }}
QFrame#bgStrip[state="ok"] {{ background-color: {theme.S_OK[0]}; border-color: {theme.S_OK[1]}; }}
QFrame#dropZone {{ background-color: {theme.C_SURFACE}; border: 2px dashed {theme.C_AXIS}; border-radius: 10px; }}
QFrame#dropZone[state="over"] {{ background-color: {theme.S_BUSY[0]}; border-color: {theme.C_ACCENT}; }}
QFrame#dropZone[state="bad"] {{ background-color: {theme.S_WARN[0]}; border-color: {theme.S_WARN[1]}; }}
QLabel#verdictTitle {{ font-size: 15px; font-weight: 600; }}
QLabel#verdict {{ font-size: 16px; font-weight: 500; }}
QLabel#verdict[state="found"] {{ font-size: 22px; font-weight: 700; color: {theme.C_TEXT}; }}
QFrame#card[state="beta"] {{ background-color: {theme.S_BETA[0]}; border-color: {theme.S_BETA[1]}; }}
QLabel#verdictTitle[state="beta"] {{ color: {theme.S_BETA[2]}; }}
QLabel#verdict[state="beta"] {{ font-size: 20px; font-weight: 600; }}
QLabel#level {{ border-radius: 10px; padding: 2px 10px; font-size: 12px; font-weight: 600;
    background-color: {theme.C_RAISED}; color: {theme.C_TEXT_DIM}; }}
QLabel#level[state="high"] {{ background-color: {theme.S_OK[0]}; color: {theme.S_OK[2]}; }}
QLabel#level[state="medium"] {{ background-color: {theme.S_WARN[0]}; color: {theme.S_WARN[2]}; }}
QLabel#level[state="low"] {{ background-color: {theme.S_ALARM[0]}; color: {theme.S_ALARM[2]}; }}
QLabel#level[state="beta"] {{ background-color: {theme.S_BETA[0]}; color: {theme.S_BETA[2]}; }}
QLabel#resultTitle {{ font-size: 28px; font-weight: 700; }}
QLabel#headerValue {{ font-size: 18px; font-weight: 600; }}
QLabel#factValue {{ font-weight: 600; }}
QLabel#factValue[state="ok"] {{ color: {theme.S_OK[2]}; }}
QLabel#factValue[state="warn"] {{ color: {theme.S_WARN[2]}; }}
QFrame#conclusion {{ background-color: {theme.C_RAISED}; border: 1px solid {theme.C_BORDER}; border-radius: 4px; }}
QFrame#conclusion[state="ok"] {{ background-color: {theme.S_OK[0]}; border-color: {theme.S_OK[1]}; }}
QFrame#conclusion[state="warn"] {{ background-color: {theme.S_WARN[0]}; border-color: {theme.S_WARN[1]}; }}
QLabel#conclusionTitle {{ font-size: 15px; font-weight: 700; }}
QLabel#conclusionTitle[state="ok"] {{ color: {theme.S_OK[2]}; }}
QLabel#conclusionTitle[state="warn"] {{ color: {theme.S_WARN[2]}; }}
QFrame#bgStrip[state="busy"] {{ background-color: {theme.S_BUSY[0]}; border-color: {theme.S_BUSY[1]}; }}
QPushButton {{
    background-color: {theme.C_RAISED};
    border: 1px solid {theme.C_BORDER};
    border-radius: 4px;
    padding: 6px 12px;
}}
QPushButton:hover {{ background-color: {theme.C_HOVER}; border-color: {theme.C_AXIS}; }}
QPushButton:pressed {{ background-color: {theme.C_BORDER}; }}
QPushButton:focus {{ border-color: {theme.C_ACCENT}; }}
QPushButton:disabled {{
    background-color: transparent;
    color: {theme.C_TEXT_OFF};
    border-color: {theme.C_BORDER};
}}
QPushButton#btnPrimary:enabled {{
    background-color: {theme.C_ACCENT};
    border-color: {theme.C_ACCENT};
    color: {theme.C_ON_ACCENT};
    font-weight: 600;
}}
QPushButton#btnPrimary:enabled:hover {{ background-color: {theme.C_ACCENT_HOVER}; }}
QPushButton#btnDanger:enabled {{ color: {theme.C_ALARM}; }}
QPushButton#btnDanger:enabled:hover {{
    background-color: {theme.C_ALARM};
    border-color: {theme.C_ALARM};
    color: {theme.C_ON_ACCENT};
}}
QPushButton#btnLog:checked {{
    background-color: {theme.C_SELECTED};
    border-color: {theme.C_ACCENT};
    color: {theme.C_TEXT};
}}
QPushButton#btnSidebar {{ padding: 0; background-color: transparent; border-color: transparent; }}
QPushButton#btnSidebar:hover {{ background-color: {theme.C_RAISED}; }}
QPushButton#btnSidebar:focus {{ border-color: {theme.C_ACCENT}; }}
QLabel#sideTitle {{ color: {theme.C_TEXT_DIM}; font-size: 12px; padding: 10px 8px 4px 8px; }}
QPushButton#sideButton {{
    background-color: transparent;
    border-color: transparent;
    padding: 6px 8px;
    text-align: left;
}}
QPushButton#sideButton:hover:enabled {{ background-color: {theme.C_HOVER}; }}
QPushButton#sideButton:focus {{ border-color: {theme.C_ACCENT}; }}
QPushButton#sideButton:checked, QPushButton#sideButton:checked:hover:enabled {{ background-color: {theme.C_ACCENT}; color: {theme.C_ON_ACCENT}; font-weight: 600; }}
QRadioButton {{ spacing: 8px; }}
QRadioButton::indicator {{
    width: 12px;
    height: 12px;
    border: 2px solid {theme.C_AXIS};
    border-radius: 8px;
}}
QRadioButton::indicator:hover, QRadioButton::indicator:focus {{ border-color: {theme.C_ACCENT}; }}
QRadioButton::indicator:checked {{
    width: 6px;
    height: 6px;
    border: 5px solid {theme.C_ACCENT};
    background-color: {theme.C_ON_ACCENT};
}}
QMenu {{
    background-color: {theme.C_RAISED};
    border: 1px solid {theme.C_BORDER};
    padding: 4px;
}}
QMenu::item {{ padding: 6px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background-color: {theme.C_ACCENT}; color: {theme.C_ON_ACCENT}; }}
QMenu::item:disabled {{ color: {theme.C_TEXT_OFF}; background-color: transparent; }}
QTableWidget {{
    background-color: transparent;
    alternate-background-color: {theme.C_STRIPE};
    border: none;
    selection-background-color: {theme.C_SELECTED};
    selection-color: {theme.C_TEXT};
}}
QTableWidget::item {{ padding: 0 6px; }}
QHeaderView {{ background-color: transparent; }}
QHeaderView::section {{
    background-color: {theme.C_SURFACE};
    color: {theme.C_TEXT_DIM};
    padding: 4px 9px;
    border: none;
    border-bottom: 1px solid {theme.C_BORDER};
    font-size: 12px;
}}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {theme.C_BORDER};
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: {theme.C_AXIS}; }}
QScrollBar::handle:vertical:disabled {{ background: transparent; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
QSlider#smoothSlider {{ min-width: 80px; max-width: 100px; min-height: 20px; }}
QSlider#smoothSlider::groove:horizontal {{
    height: 4px;
    background: {theme.C_BORDER};
    border-radius: 2px;
}}
QSlider#smoothSlider::sub-page:horizontal {{ background: {theme.C_ACCENT}; border-radius: 2px; }}
QSlider#smoothSlider::sub-page:horizontal:disabled {{ background: {theme.C_BORDER}; }}
QSlider#smoothSlider::handle:horizontal {{
    background: {theme.C_TEXT};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider#smoothSlider::handle:horizontal:disabled {{ background: {theme.C_TEXT_OFF}; }}
"""


def apply_theme(app, dark=False):
    """Light or dark theme: Fusion + palette (for native controls) + style sheet."""
    theme.use(dark)
    if not app.styleSheet():     # the first time: it is slow
        app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light)  # the title bars of Windows
    pal = QPalette()
    role = QPalette.ColorRole
    for r, color in (
        (role.Window, theme.C_BG), (role.Base, theme.C_FIELD), (role.AlternateBase, theme.C_SURFACE),
        (role.Button, theme.C_RAISED), (role.WindowText, theme.C_TEXT), (role.Text, theme.C_TEXT),
        (role.ButtonText, theme.C_TEXT), (role.Highlight, theme.C_ACCENT),
        (role.HighlightedText, theme.C_ON_ACCENT), (role.PlaceholderText, theme.C_TEXT_DIM),
    ):
        pal.setColor(r, QColor(color))
    for r in (role.WindowText, role.Text, role.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, r, QColor(theme.C_TEXT_OFF))
    app.setStyleSheet("")   # changing one for another repaints each widget once per ancestor: four times slower
    app.setPalette(pal)
    app.setStyleSheet(app_style())


def _format_duration(seconds) -> str:
    if not seconds:
        return "--"
    h, rem = divmod(int(seconds), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}"


class PercentBarDelegate(QStyledItemDelegate):
    """Paint a percentage (0-100, in UserRole) as a bar with its value next to it."""

    def paint(self, painter, option, index):
        value = index.data(Qt.ItemDataRole.UserRole)
        if value is None:
            super().paint(painter, option, index)
            return
        painter.save()
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor(theme.C_SELECTED))
        r = QRectF(option.rect).adjusted(6, 0, -6, 0)
        text_w = 48.0
        track = QRectF(r.left(), r.center().y() - 3, r.width() - text_w, 6)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.C_BORDER))
        painter.drawRoundedRect(track, 3, 3)
        frac = max(0.0, min(1.0, float(value) / 100.0))
        if frac * track.width() >= 1.0:
            track.setWidth(max(6.0, frac * track.width()))
            painter.setBrush(QColor(theme.C_ACCENT))
            painter.drawRoundedRect(track, 3, 3)
        painter.setPen(QColor(theme.C_TEXT))
        painter.setFont(option.font)
        painter.drawText(
            r, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), index.data()
        )
        painter.restore()


def _duration_to_seconds(duration_obj):
    """Convert spec.duration (float, int or datetime.timedelta) to seconds."""
    if duration_obj is None:
        return None
    if hasattr(duration_obj, "total_seconds"):
        return float(duration_obj.total_seconds())
    try:
        return float(duration_obj)
    except (TypeError, ValueError):
        return None


def load_spectrum_file(path: str):
    """First spectrum of a file: (energies_kev: np.ndarray, counts: np.ndarray, live_time_s: float | None)."""
    first = read_spectra(path)[0]
    return first.energies, first.counts, first.live_time_s


class UsbDriverInstall(QThread):
    """Install the WinUSB driver in an elevated process, without blocking the window."""
    done = Signal(object)  # result of usb_driver.request_install(), None if the administrator prompt was refused

    def run(self):
        from gammanet import usb_driver
        try:
            code = usb_driver.request_install()
        except Exception:
            code = usb_driver.FAILED
        self.done.emit(code)


class UpdateCheck(QThread):
    """Ask GitHub for a newer version."""
    done = Signal(object)  # updater.Release, None if this is the latest one, or the exception

    def run(self):
        try:
            result = updater.newer_release(APP_VERSION)
        except Exception as e:
            result = e
        self.done.emit(result)


class UpdateDownload(QThread):
    progress = Signal(int)  # percent
    done = Signal(object)   # path of the new GammaNet.exe, or the exception

    def __init__(self, release, folder):
        super().__init__()
        self.release, self.folder = release, folder
        self.cancelled = False
        self._percent = -1

    def run(self):
        try:
            result = updater.download(self.release, self.folder, self._report, lambda: self.cancelled)
        except Exception as e:
            result = e
        self.done.emit(result)

    def _report(self, percent):
        if percent != self._percent:
            self._percent = percent
            self.progress.emit(percent)


class MeanRate:
    """
    Mean of the last readings of the rate. When the rate really changes, the old ones are forgotten at once: that is when
    several readings in a row are far from the mean, to the same side. A single one is noise.
    """
    READINGS, IN_A_ROW = 25, 4

    def __init__(self):
        self._last = deque(maxlen=self.READINGS)   # (cpm, µSv/h)
        self._far = 0      # how many of the last ones are far in a row: above 0 if higher, below if lower
        self.values = None

    def add(self, cpm, dose):
        side = 0
        if self.values is not None and self.values[1] > 0.05:
            side = 1 if dose > 3.5 * self.values[1] else -1 if dose < 0.25 * self.values[1] else 0
        self._far = self._far + side if side * self._far > 0 else side
        self._last.append((cpm, dose))
        if abs(self._far) >= self.IN_A_ROW:
            recent = list(self._last)[-self.IN_A_ROW:]
            self._last.clear()
            self._last.extend(recent)
            self._far = 0
        self.values = tuple(sum(column) / len(self._last) for column in zip(*self._last))


class RadiaCodeWorker(QThread):
    # energies, counts, duration_s (0.0 if unavailable)
    spectrum_updated = Signal(np.ndarray, np.ndarray, float)
    metrics_updated = Signal(float, float)  # cpm, dose_uSv_h, averaged over the last readings
    rate_read = Signal(float, float, float)  # Unix time, cpm and dose_uSv_h of one reading
    status_changed = Signal(str)
    error_occurred = Signal(str)
    driver_needed = Signal(str)  # Windows found the Radiacode, but it needs the WinUSB driver
    device_identified = Signal(str)  # serial number; empty in a simulation or if unknown
    reset_done = Signal()  # spectra emitted from here on belong to the new measurement
    connection_lost = Signal()  # it is trying to connect again

    RETRY_S = 2.0       # between two attempts to connect again
    GIVE_UP_S = 600.0   # without a reading, from the first failure

    def __init__(self, simulate=False, interval_ms=200):
        super().__init__()
        self.simulate = simulate
        self.interval_ms = interval_ms
        self.running = True
        self._reset_requested = False
        self.rc = None

    def request_reset(self):
        self._reset_requested = True

    def run(self):
        if self.simulate:
            self.status_changed.emit("● Simulation (Cs-137 + K-40)")
            self.device_identified.emit("")
            self._run_simulation()
            return

        if not HAS_RADIACODE:
            self.error_occurred.emit(tr("The 'radiacode' library is not installed."))
            return

        try:
            self.status_changed.emit("● Connecting over USB…")
            self.rc = RadiaCode()
            self.status_changed.emit("● Connected over USB")
            try:
                serial = str(self.rc.serial_number()).strip("\x00 \r\n")
            except Exception:
                serial = ""
            self.device_identified.emit(serial)
        except NotImplementedError as e:
            if sys.platform == "win32":
                self.driver_needed.emit(str(e))
            else:
                self.error_occurred.emit(usb_error_text(e))
            return
        except Exception as e:
            if DeviceNotFound is not None and isinstance(e, DeviceNotFound) and sys.platform == "win32":
                from gammanet import usb_driver
                try:
                    present = usb_driver.radiacode_present()
                except Exception:
                    present = False
                if present:  # connected, but with no driver at all
                    self.driver_needed.emit("Windows has no driver for it")
                    return
            self.error_occurred.emit(usb_error_text(e))
            return

        try:
            self._read_device(serial)
        finally:
            self._close_device()

    def _close_device(self):
        """Release the USB device, or it could not be opened again."""
        rc, self.rc = self.rc, None
        try:
            rc.close()
        except Exception:   # already closed, or it is not there any more
            pass

    def _connect_again(self, serial, give_up_at, at_once):
        """Look for the same Radiacode until it answers or the measurement stops. The last error, if it takes too long."""
        while self.running:
            if not at_once:
                self._pause(self.RETRY_S)
            at_once = False
            self._close_device()
            if not self.running:
                break
            try:
                self.rc = RadiaCode()
                if not serial or str(self.rc.serial_number()).strip("\x00 \r\n") == serial:
                    return None
                problem = tr("Another Radiacode is connected.")
            except Exception as e:
                problem = usb_error_text(e)
            if time.monotonic() > give_up_at:
                return problem
        return None

    def _pause(self, seconds):
        """Wait, but not after the measurement stops."""
        end = time.monotonic() + seconds
        while self.running and time.monotonic() < end:
            self.msleep(50)

    def _read_device(self, serial):
        last_metrics_time = 0.0
        mean = MeanRate()

        shown = None  # last spectrum emitted
        lost_at = None  # time.monotonic() of the first failure, until there is a reading again

        while self.running:
            try:
                if self._reset_requested:
                    self.rc.spectrum_reset()
                    self._reset_requested = False  # after it: if it fails, it is done when the connection comes back
                    self.reset_done.emit()
                    shown = None

                spec = self.rc.spectrum()
                dur_s = _duration_to_seconds(getattr(spec, "duration", None)) or 0.0
                reading = (dur_s, spec.a0, spec.a1, spec.a2, spec.counts)
                if lost_at is not None:
                    if shown is not None and (dur_s < shown[0] or sum(spec.counts) < sum(shown[-1])):
                        # It would replace what is on screen, which is not in the Radiacode any more
                        self.error_occurred.emit(tr("The connection came back, but the Radiacode has started a new spectrum. "
                                                    "What was measured before is still on screen. Save it before you connect "
                                                    "again."))
                        break
                    lost_at = None
                    self.status_changed.emit("● Connected over USB")
                if reading != shown:  # the device is read more often than its spectrum changes
                    shown = reading
                    counts = np.array(spec.counts, dtype=float)
                    channels = np.arange(len(counts))
                    energies = spec.a0 + spec.a1 * channels + spec.a2 * (channels ** 2)
                    self.spectrum_updated.emit(energies, counts, dur_s)

                now = time.monotonic()
                if now - last_metrics_time >= 0.5:
                    last_metrics_time = now
                    try:
                        data_buf = self.rc.data_buf()
                        if data_buf:
                            self._emit_rates(data_buf)
                            for record in data_buf:
                                if hasattr(record, "count_rate") and hasattr(record, "dose_rate"):
                                    mean.add(float(record.count_rate) * 60.0, float(record.dose_rate) * 10000.0)
                    except Exception:
                        pass
                    if mean.values is not None:
                        self.metrics_updated.emit(*mean.values)
            except Exception as e:
                # The Radiacode goes on accumulating by itself: with the connection back, nothing is missing
                first = lost_at is None
                if first:
                    lost_at, mean = time.monotonic(), MeanRate()
                    self.connection_lost.emit()
                    self.status_changed.emit("● Connection lost. Reconnecting…")
                problem = self._connect_again(serial, lost_at + self.GIVE_UP_S, at_once=first)
                if problem is None and time.monotonic() > lost_at + self.GIVE_UP_S:
                    problem = str(e)  # it connects, but it cannot be read
                if problem is not None and self.running:
                    self.error_occurred.emit(tr("The connection with the Radiacode was lost and did not come back in "
                                                "{n} minutes.\n\n{e}", n=round(self.GIVE_UP_S / 60), e=problem))
                    break
                continue
            self.msleep(self.interval_ms)

    def _emit_rates(self, records):
        """
        Each reading of the rate, without averaging. The device keeps some from before connecting, and its clock may be
        wrong: their times are counted back from the last one, which is of now.
        """
        readings = [r for r in records if type(r).__name__ == "RealTimeData"]
        now = time.time()
        for r in readings:
            age = (readings[-1].dt - r.dt).total_seconds()
            if 0 <= age <= 60:
                self.rate_read.emit(now - age, float(r.count_rate) * 60.0, float(r.dose_rate) * 10000.0)

    def _run_simulation(self):
        with np.load(SIMULATION_PATH) as data:  # see training/simulation_mode.py
            energies = data["energies"].astype(float)
            rate = sum(data[k].astype(float) for k in data.files if k != "energies")  # counts per second
        counts = np.zeros_like(energies)
        last_metrics_time = 0.0
        sim_start = time.monotonic()
        cpm_history = deque(maxlen=25)
        dose_history = deque(maxlen=25)
        while self.running:
            if self._reset_requested:
                self._reset_requested = False
                counts[:] = 0.0
                sim_start = time.monotonic()
                self.reset_done.emit()

            interval_ms = self.interval_ms
            sample = np.random.poisson(rate * interval_ms / 1000.0)
            counts += sample
            elapsed = max(0.0, time.monotonic() - sim_start)
            self.spectrum_updated.emit(energies, counts.copy(), elapsed)

            now = time.monotonic()
            if now - last_metrics_time >= 0.5:
                last_metrics_time = now
                cps_sim = float(np.sum(sample)) / (interval_ms / 1000.0)
                cpm_sim = cps_sim * 60.0
                dose_sim = cpm_sim * 0.0012
                self.rate_read.emit(time.time(), cpm_sim, dose_sim)
                cpm_history.append(cpm_sim)
                dose_history.append(dose_sim)
                self.metrics_updated.emit(
                    sum(cpm_history) / len(cpm_history),
                    sum(dose_history) / len(dose_history),
                )

            self.msleep(interval_ms)

    def stop(self):
        self.running = False
        self.blockSignals(True)  # what it reads from now on would arrive when the window has already stopped
        self.wait()


def logo_pixmap(height: int, dpr: float = 1.0) -> QPixmap:
    """Logo with a transparent background; null if the file is missing."""
    renderer = QSvgRenderer(ICON_LOGO_PATH if theme.is_dark else LOGO_PATH)
    if not renderer.isValid():
        return QPixmap()
    box = renderer.viewBoxF()
    h = round(height * dpr)
    pixmap = QPixmap(round(h * box.width() / box.height()), h)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(dpr)
    return pixmap


def logo_icon() -> QIcon:
    """Square icon: the logo on a dark background, so it is visible in light and dark task bars."""
    icon = QIcon()
    renderer = QSvgRenderer(ICON_LOGO_PATH)
    if not renderer.isValid():
        return icon
    box = renderer.viewBoxF()
    for size in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.C_ICON_BG))
        painter.drawRoundedRect(QRectF(0, 0, size, size), size * 0.18, size * 0.18)
        w = size * 0.92
        h = w * box.height() / box.width()
        renderer.render(painter, QRectF((size - w) / 2, (size - h) / 2, w, h))
        painter.end()
        icon.addPixmap(pixmap)
    return icon



DEFAULT_SETTINGS = {
    "language": "en",
    "interval_ms": 200,
    "rate_unit": "cpm",
    "confirm_clear": True,
    "show_peak_labels": True,
    "show_ref_lines": True,
    "show_peak_areas": True,
    "show_grid": True,
    "remember_view": False,
    "min_snr": 3.5,
    "check_updates": True,
    # Last view used; only applied with remember_view
    "view_smooth": 1,
    "view_log": False,
    "view_log_mult": 1,
    # Changed with its button, not in the settings page
    "show_sidebar": True,
    "dark": False,
    # Alarm of the time plot, changed in its page
    "alarm_dose_on": False,
    "alarm_dose": 0.5,       # µSv/h
    "alarm_cpm_on": False,
    "alarm_cpm": 3000.0,
    "alarm_sound": True,
    "alarm_tone": "double",
    "alarm_volume": 30,      # %
}
SETTINGS_CHOICES = {"language": tuple(LANGUAGES), "rate_unit": ("cpm", "cps"),
                    "alarm_tone": tuple(alarm_sound.SOUNDS)}
SETTINGS_RANGES = {
    "interval_ms": (100, 5000),
    "min_snr": (2.0, 10.0),
    "view_smooth": (1, 5),
    "view_log_mult": (1, 5),
    "alarm_dose": (0.001, 1e7),
    "alarm_cpm": (0.1, 1e9),
    "alarm_volume": (5, 100),
}


def load_settings() -> dict:
    """Read settings.json; any missing or invalid value keeps its default."""
    settings = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return settings
    if not isinstance(data, dict):
        return settings
    for key, default in DEFAULT_SETTINGS.items():
        value = data.get(key)
        if isinstance(default, bool):
            valid = isinstance(value, bool)
        elif key in SETTINGS_RANGES:
            lo, hi = SETTINGS_RANGES[key]
            valid = type(value) in (int, float) and lo <= value <= hi
        else:
            valid = value in SETTINGS_CHOICES[key]
        if valid:
            settings[key] = type(default)(value)
    return settings


def save_settings(settings: dict):
    write_json(SETTINGS_PATH, settings, indent=2)


class SettingsPage(QWidget):
    """Settings page: every change is emitted immediately, with no save button."""
    changed = Signal(str, object)  # key, value
    closed = Signal()

    def __init__(self, settings: dict):
        super().__init__()
        self._setters = {}
        self.texts = Texts()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        column = QWidget()
        column.setMaximumWidth(760)
        outer.addStretch(1)
        outer.addWidget(column, 100)
        outer.addStretch(1)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        top = QHBoxLayout()
        title = self.texts.label(QLabel(), "Settings")
        title.setObjectName("emptyTitle")
        btn_defaults = self.texts.label(QPushButton(), "Restore defaults")
        self.texts.bind(btn_defaults.setToolTip, "Goes back to the default settings. Does not change the calibration "
                                                 "or the language.")
        btn_defaults.clicked.connect(self.restore_defaults)
        btn_back = self.texts.label(QPushButton(), "Back")
        btn_back.clicked.connect(self.closed)
        top.addWidget(title)
        top.addStretch()
        for btn in (btn_defaults, btn_back):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            top.addWidget(btn)
        layout.addLayout(top)

        self._add_section(layout, "General", (
            ("Language", "", self._combo("language", [(name, code) for code, name in LANGUAGES.items()])),
            ("Check for updates",
             "When the app opens, asks GitHub whether there is a new version. It sends no data about you or your "
             "measurements.",
             self._check("check_updates")),
        ))
        self._add_section(layout, "Measurement", (
            ("Reading interval", "Time between spectrum readings.",
             self._spin("interval_ms", QSpinBox(), 100, " ms")),
            ("Count rate", "Unit of the rate in the side panel.",
             self._combo("rate_unit", (("Per minute (CPM)", "cpm"), ("Per second (CPS)", "cps")))),
            ("Confirm before clearing", "Clearing also erases the spectrum accumulated in the Radiacode.",
             self._check("confirm_clear")),
        ))
        self._add_section(layout, "Plot", (
            ("Peak labels", "Isotope name and energy above each peak.",
             self._check("show_peak_labels")),
            ("Reference lines", "Vertical line at the theoretical energy of each identified peak.",
             self._check("show_ref_lines")),
            ("Area of the peaks", "Colours the counts added up in the net area of each peak.",
             self._check("show_peak_areas")),
            ("Grid", "", self._check("show_grid")),
            ("Remember the view", "When the app opens, restores the smoothing, the log scale and the boost.",
             self._check("remember_view")),
        ))
        self._add_section(layout, "Peak detection", (
            ("Minimum significance",
             "Higher: fewer false positives, but weak peaks are missed. Does not affect the neural network.",
             self._spin("min_snr", QDoubleSpinBox(), 0.5, " σ")),
        ))
        layout.addStretch()

        self.set_values(settings)
        esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        esc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        esc.activated.connect(self.closed)

    def _add_section(self, layout, title, rows):
        title_lbl = self.texts.label(QLabel(), title)
        title_lbl.setObjectName("panelTitle")
        layout.addWidget(title_lbl)
        card = QFrame()
        card.setObjectName("card")
        grid = QGridLayout(card)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(12)
        grid.setColumnStretch(0, 1)
        for row, (name, description, control) in enumerate(rows):
            text = QVBoxLayout()
            text.setSpacing(1)
            text.addWidget(self.texts.label(QLabel(), name))
            if description:
                desc_lbl = self.texts.label(QLabel(), description)
                desc_lbl.setObjectName("dim")
                desc_lbl.setWordWrap(True)
                text.addWidget(desc_lbl)
            self.texts.bind(control.setAccessibleName, name)
            grid.addLayout(text, row, 0)
            grid.addWidget(control, row, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(card)

    def _check(self, key):
        box = QCheckBox()
        box.setCursor(Qt.CursorShape.PointingHandCursor)
        box.toggled.connect(lambda value: self.changed.emit(key, value))
        self._setters[key] = box.setChecked
        return box

    def _spin(self, key, spin, step, suffix):
        spin.setRange(*SETTINGS_RANGES[key])
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        if isinstance(spin, QDoubleSpinBox):
            spin.setDecimals(1)
        spin.setKeyboardTracking(False)
        spin.setFixedWidth(170)
        spin.valueChanged.connect(lambda value: self.changed.emit(key, value))
        self._setters[key] = spin.setValue
        return spin

    def _combo(self, key, options):
        combo = QComboBox()
        for i, (text, value) in enumerate(options):
            combo.addItem(text, value)
            self.texts.bind(lambda shown, i=i: combo.setItemText(i, shown), text)
        combo.setFixedWidth(170)
        combo.currentIndexChanged.connect(lambda _: self.changed.emit(key, combo.currentData()))
        self._setters[key] = lambda value: combo.setCurrentIndex(combo.findData(value))
        return combo

    def set_values(self, settings):
        for key, setter in self._setters.items():
            if key in settings:
                setter(settings[key])

    def restore_defaults(self):
        """Every setting except the language, so that nobody ends up in one they do not read."""
        self.set_values({key: value for key, value in DEFAULT_SETTINGS.items() if key != "language"})


class GammaSpecApp(QMainWindow):
    KEY_ROLE = Qt.ItemDataRole.UserRole + 1   # class or isotope of a row, as the code names it

    def __init__(self):
        super().__init__()
        self.setWindowTitle("GammaNet")
        self.resize(1400, 850)
        self.worker = None
        self._driver_install = None
        self.welcome = None            # WelcomeDialog, while it is open
        self._update_check = None      # UpdateCheck in progress
        self._update_manual = False    # whether the user asked for it
        self._update_download = None   # UpdateDownload in progress
        self._update_state = None      # what the update strip shows: "available", "downloading" or "ready"
        self._update_release = None    # updater.Release
        self._update_percent = 0
        self._update_exe = ""          # downloaded GammaNet.exe
        self.settings = load_settings()
        self._last_cpm = self._last_dose = None
        self.texts = Texts()
        self._qt_translator = QTranslator(self)
        set_language(self.settings["language"])

        self.last_energies = None
        self.last_counts = None
        self.last_duration_s = None
        self.device_energies = None    # energies with the device's own calibration
        self.device_serial = ""        # connected device; empty if there is none
        self.spectrum_origin = ("", False)  # (serial, simulated) of the last spectrum; survives disconnecting
        self.background = None         # active Background, with the device's calibration
        self.background_embedded = False  # whether it comes in the same file as the open spectrum
        self.opened_file = ""          # name of the spectrum opened from a file; empty in a measurement
        self.measured_at = None        # end of the measurement on screen, Unix time; None if unknown
        self.comparison = None         # Spectrum drawn over the current one
        self.background_saved = False  # whether it is stored for its device
        self.timed_run = None          # scheduled measurement: {"seconds", "counts", "folder", "started"}
        self._timed_choice = {"unit": 0, "minutes": 10.0, "counts": 10000, "erase": True, "save": True,
                              "folder": os.path.join(os.path.expanduser("~"), "Documents", "GammaNet")}
        self._timed_path = None        # file saved by the last scheduled measurement
        self._timed_result = None      # how the last one ended, (text, state), until its strip is closed
        self.recorder = Recorder()     # spectrogram of the measurement in progress
        self.alarm = Alarm()
        self._last_rate = 0.0  # time.monotonic() of the last reading
        self._alarm_timer = QTimer(self, singleShot=True, timerType=Qt.TimerType.PreciseTimer)
        self._alarm_timer.timeout.connect(self._sound_alarm)
        self.bg_run = None             # "Measure background" in progress: {"target_s", "started"}
        self._chosen = None            # row clicked in the lists of sources and isotopes: (table, class or isotope)
        self._expected = []            # lines of it that are at no peak: (isotope, keV, relative intensity)
        self._marked = None            # what is marked in the plot because of it: (name to show, number of peaks)
        self.peak_labels = []
        self.peak_lines = []
        self.peak_fills = []
        self._frame_count = 0
        self._base_status = "● Disconnected"  # in English; translated when shown
        self._label_font = QFont("Segoe UI", 9)
        self.network = self._load_network()
        self._identified = []          # classes of the last verdict
        self._sure = []                # those with a high probability, for the peaks that could be one
        self._verdict, self._peaks = None, []   # for the page of the analysis: see Result
        self._drawn_peaks = None    # (channels of the peaks, areas, channels of the spectrum) on the plot, to move them with it
        self._label_fade = QTimer(self)
        self._label_fade.setInterval(40)
        self._label_fade.timeout.connect(self._fade_labels)
        self._explained = []    # (keV, Phenomenon) of the peaks that are not a line of an isotope
        self._peak_context = ({}, None)  # (confidence of each isotope, isotopes of the result): they name the peaks
        self.custom_cal_coeffs = None  # (a0, a1, a2) if there is a custom calibration
        self._load_custom_calibration()

        self._build_ui()
        self._apply_language()
        self._apply_settings()
        self._show_sidebar(self.settings["show_sidebar"], animate=False)
        if self.settings["remember_view"]:
            self.slider_smooth.setValue(self.settings["view_smooth"])
            self.slider_log_mult.setValue(self.settings["view_log_mult"])
            self.chk_log.setChecked(self.settings["view_log"])

    def _apply_language(self):
        """Show the window in the chosen language. Results on screen are redone by refresh_display."""
        lang = self.settings["language"]
        set_language(lang)
        # Swiss English also uses the decimal point, but not the comma for thousands: with the US one,
        # Qt reads a typed "2,5" as 25 instead of rejecting it
        locale = (QLocale(QLocale.Language.Spanish) if lang == "es"
                  else QLocale(QLocale.Language.English, QLocale.Country.Switzerland))
        # Decimal separator of the number boxes: those of this window and those of later dialogs
        self.setLocale(locale)
        QLocale.setDefault(locale)
        # Qt's own texts, such as the Yes and No buttons
        app = QApplication.instance()
        app.removeTranslator(self._qt_translator)
        if self._qt_translator.load(locale, "qtbase", "_", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
            app.installTranslator(self._qt_translator)
        self._refresh_pages()

    def _refresh_pages(self):
        """Put again the texts and the colours of everything, in the language and the theme in use."""
        self.theme_switch.retranslate()
        self.texts.refresh()
        self._show_rate()
        if self.last_counts is not None:
            self.lbl_total_value.setText(number(int(np.sum(self.last_counts))))
        self.settings_page.texts.refresh()
        self.summary_page.retranslate()
        self.regions_page.retranslate()
        self.refined_page.retranslate()
        self.composition_page.retranslate()
        self.activity_page.retranslate()
        self.nuclides_page.retranslate()
        self.ratios_page.retranslate()
        self.dose_page.retranslate()
        self.quality_page.retranslate()
        self.batch_page.retranslate()
        self.rate_page.retranslate()
        self.spectrogram_page.retranslate()
        self._update_alarm_strip()
        self._update_timed_strip()
        self.lbl_status.setText(tr(self._base_status))
        self._update_legend(show_bg=False)
        self._update_compare_button()
        self._update_sidebar_button()
        self._update_bg_strip()
        self._show_update_strip()

    def _set_dark(self, dark):
        if dark == self.settings["dark"]:
            return
        self.settings["dark"] = dark
        self.setUpdatesEnabled(False)
        try:
            apply_theme(QApplication.instance(), dark)
            self._refresh_pages()
            self._apply_settings()
        finally:
            self.setUpdatesEnabled(True)
        self._save_settings()

    def _apply_settings(self):
        s = self.settings
        if self.worker:
            self.worker.interval_ms = s["interval_ms"]
        self.lbl_rate_title.setText(
            tr("Counts per second") if s["rate_unit"] == "cps" else tr("Counts per minute")
        )
        self._show_rate()
        self.rate_page.apply_unit()
        self.btn_labels.setChecked(s["show_peak_labels"])
        self.plot_widget.showGrid(x=s["show_grid"], y=s["show_grid"], alpha=0.10)
        self.refresh_display(force_peaks=True)

    def _on_setting_changed(self, key, value):
        self.settings[key] = value
        if key == "language":
            self._apply_language()
        self._apply_settings()
        self._save_settings()

    def _save_settings(self):
        try:
            save_settings(self.settings)
        except OSError as e:
            QMessageBox.warning(self, tr("Settings"), tr("Could not save settings.json: {e}", e=e))

    def _toggle_settings(self, show):
        self._update_page()
        if show:
            self.settings_page.setFocus()

    def _add_function(self, button, page, sections):
        """Function of the app: its button in the side bar, its page and its options, which show while it is in use."""
        button.setCheckable(True)
        button.clicked.connect(lambda: self._show_function(page))
        self.pages.addWidget(page)
        self.functions.append((button, page, self.sidebar.add_function(button, sections)))

    def _show_function(self, page):
        self.current_function = page
        self.btn_settings.setChecked(False)
        self._update_page()
        self._update_analysis_page()

    def _update_page(self):
        in_settings = self.btn_settings.isChecked()
        self.pages.setCurrentWidget(self.settings_page if in_settings else self.current_function)
        for button, page, options in self.functions:
            button.setChecked(page is self.current_function and not in_settings)
            if page is self.current_function:
                self.sidebar.show_options(options)

    def toggle_sidebar(self):
        self._show_sidebar(not self.sidebar.is_open)
        self.settings["show_sidebar"] = self.sidebar.is_open
        self._save_settings()

    def _show_sidebar(self, show, animate=True):
        self.sidebar.set_open(show, animate)
        self._update_sidebar_button()

    def _update_sidebar_button(self):
        text = tr("Hide the side bar") if self.sidebar.is_open else tr("Show the side bar")
        self.btn_sidebar.setToolTip(f"{text} (Ctrl+B)")
        self.btn_sidebar.setAccessibleName(text)

    def show_welcome(self):
        """Open the welcome window over this one, which cannot be used until it is closed."""
        self.welcome = WelcomeDialog(logo_pixmap(110, self.devicePixelRatioF()), self)
        self.welcome.check_updates.connect(lambda: self.check_updates(manual=True))
        self.welcome.about.connect(self.show_about)
        self.welcome.update_accepted.connect(self._update_step)
        self.welcome.finished.connect(self._on_welcome_closed)
        self.welcome.open()

    def _on_welcome_closed(self):
        self.welcome.deleteLater()
        self.welcome = None

    def show_about(self):
        AboutDialog(logo_pixmap(72, self.devicePixelRatioF()), self.welcome or self).exec()

    def _cal_path(self) -> str:
        return os.path.join(user_data_dir(), "calibration.json")

    def _load_custom_calibration(self):
        path = self._cal_path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            a0 = float(data["a0"])
            a1 = float(data["a1"])
            a2 = float(data.get("a2", 0.0))
            self.custom_cal_coeffs = (a0, a1, a2)
        except Exception:
            self.custom_cal_coeffs = None

    def _apply_custom_calibration(self, energies: np.ndarray) -> np.ndarray:
        # A file has its own calibration, and may come from another device
        if self.custom_cal_coeffs is None or self.opened_file:
            return energies
        a0, a1, a2 = self.custom_cal_coeffs
        ch = np.arange(len(energies), dtype=float)
        return a0 + a1 * ch + a2 * (ch ** 2)

    def calibrate_energy(self):
        if self.device_energies is None or self.last_counts is None:
            QMessageBox.information(self, tr("Energy calibration"), tr("There is no spectrum to calibrate."))
            return
        # With the raw counts: subtracting the background would also take away its K-40, which is useful here
        dialog = CalibrationDialog(self.device_energies, self.last_counts, self._identified, self)
        # The device may have been changed for a file while the dialog was open
        if not dialog.exec() or self.opened_file:
            return
        found = dialog.calibration
        self.custom_cal_coeffs = found.coefficients
        try:
            write_json(self._cal_path(), {
                **dict(zip(("a0", "a1", "a2"), found.coefficients)), "kind": found.kind,
                "sources": sorted({p.source for p in found.peaks}), "error_after_percent": found.error("after")}, indent=2)
        except OSError as e:
            QMessageBox.warning(self, tr("Warning"), tr("Could not save calibration.json: {e}", e=e))
        self.last_energies = self._apply_custom_calibration(self.device_energies)
        self.btn_reset_cal.setEnabled(True)
        self.refresh_display(force_peaks=True)

    def reset_calibration(self):
        path = self._cal_path()
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError as e:  # it would come back the next time that the app opens
                QMessageBox.warning(self, tr("Warning"), tr("Could not delete calibration.json: {e}", e=e))
                return
        self.custom_cal_coeffs = None
        self.btn_reset_cal.setEnabled(False)
        if self.device_energies is not None:
            self.last_energies = self.device_energies
            self.refresh_display(force_peaks=True)
        QMessageBox.information(
            self,
            tr("Calibration restored"),
            tr("calibration.json has been deleted. The original calibration of the device is in use again.")
        )

    @staticmethod
    def _load_network():
        try:
            return Network(NETWORK_PATH)
        except (OSError, KeyError, ValueError):
            return None   # the peaks still work

    def _predict(self, energies, counts, scaled_bg):
        """(class, probability in %, share of the counts) of each class of the network, the most likely first."""
        if self.network is None or np.sum(counts) <= 0:
            return []
        # The network takes the ratio of the times as exact, and a factor set by hand is not
        factor = self._compute_auto_bg_scale() if scaled_bg is not None and self.chk_auto_scale.isChecked() else None
        probabilities, shares = self.network(energies, counts, *((scaled_bg / factor, factor) if factor else ()))
        return sorted(zip(self.network.labels, (100.0 * probabilities).tolist(), shares.tolist()), key=lambda item: -item[1])

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(12)

        self.btn_connect = self.texts.label(QPushButton(), "Connect USB")
        self.btn_connect.setObjectName("btnPrimary")
        self.btn_connect.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_connect.clicked.connect(lambda: self.start_acquisition(simulate=False))

        self.btn_sim = self.texts.label(QPushButton(), "Simulation")
        self.btn_sim.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sim.clicked.connect(lambda: self.start_acquisition(simulate=True))

        self.btn_open = self.texts.label(self._side_button("open"), "Open spectrum…")
        self.texts.bind(self.btn_open.setToolTip, "Opens a spectrum saved with a Radiacode (.xml, .csv, .rcspg or .zip) "
                                                  "to analyse it. You can also drop the file on the window")
        self.btn_open.clicked.connect(self.choose_spectrum_file)
        QShortcut(QKeySequence(QKeySequence.StandardKey.Open), self).activated.connect(self.btn_open.click)

        self.btn_stop = self.texts.label(QPushButton(), "Stop")
        self.btn_stop.setObjectName("btnDanger")
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_acquisition)

        self.btn_reset = self.texts.label(QPushButton(), "Clear")
        self.btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset.setEnabled(False)
        self.btn_reset.clicked.connect(self.reset_spectrum)

        self.btn_measure_bg = self.texts.label(QPushButton(), "Measure background…")
        self.btn_measure_bg.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texts.bind(self.btn_measure_bg.setToolTip, "Measures the background for the time you choose and saves it "
                                                        "for this Radiacode")
        self.btn_measure_bg.clicked.connect(self.measure_background)

        self.btn_side_measure_bg = self.texts.label(self._side_button("measure"), "Measure background…")
        self.texts.bind(self.btn_side_measure_bg.setToolTip, "Measures the background for the time you choose and saves "
                                                             "it for this Radiacode")
        self.btn_side_measure_bg.clicked.connect(self.measure_background)

        self.btn_finish_bg = self.texts.label(QPushButton(), "Finish now")
        self.btn_finish_bg.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_finish_bg.clicked.connect(self._finish_bg_run)

        self.btn_cancel_bg = self.texts.label(QPushButton(), "Cancel")
        self.btn_cancel_bg.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel_bg.clicked.connect(self._cancel_bg_run)

        self.btn_forget_bg = self.texts.label(QPushButton(), "Remove")
        self.btn_forget_bg.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texts.bind(self.btn_forget_bg.setToolTip, "Stops using this background and deletes the saved one")
        self.btn_forget_bg.clicked.connect(self.forget_background)

        self.btn_set_bg = self.texts.label(self._side_button("current"), "Use current")
        self.texts.bind(self.btn_set_bg.setToolTip, "Uses the spectrum being measured as the background")
        self.btn_set_bg.clicked.connect(self.set_background)

        self.btn_load_bg = self.texts.label(self._side_button("file"), "Load file")
        self.texts.bind(self.btn_load_bg.setToolTip, "Load a background spectrum from a Radiacode file (.xml, .csv, .rcspg or .zip)")
        self.btn_load_bg.clicked.connect(self.load_background_file)

        self.chk_sub_bg = self.texts.label(QCheckBox(), "Subtract")
        self.chk_sub_bg.setEnabled(False)
        self.chk_sub_bg.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_sub_bg.stateChanged.connect(lambda: self.refresh_display(force_peaks=True))

        self.chk_show_bg = self.texts.label(QCheckBox(), "Show")
        self.chk_show_bg.setEnabled(False)
        self.chk_show_bg.setChecked(True)
        self.chk_show_bg.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_show_bg.stateChanged.connect(lambda: self.refresh_display(force_peaks=False))

        self.chk_auto_scale = self.texts.label(QCheckBox(), "Auto scale")
        self.chk_auto_scale.setEnabled(False)
        self.chk_auto_scale.setChecked(True)
        self.chk_auto_scale.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texts.bind(
            self.chk_auto_scale.setToolTip,
            "Computes the scale factor (t_sample / t_background) from spec.duration of the Radiacode"
        )
        self.chk_auto_scale.stateChanged.connect(self._on_auto_scale_toggled)

        self.spin_bg_scale = QDoubleSpinBox()
        self.spin_bg_scale.setRange(0.0, 1000.0)
        self.spin_bg_scale.setSingleStep(0.1)
        self.spin_bg_scale.setDecimals(4)  # a long background gives very small factors
        self.spin_bg_scale.setValue(1.0)
        self.spin_bg_scale.setPrefix("x")
        self.spin_bg_scale.setEnabled(False)
        self.texts.bind(self.spin_bg_scale.setToolTip, "Scale factor of the background (t_sample / t_background)")
        self.spin_bg_scale.valueChanged.connect(lambda: self.refresh_display(force_peaks=True))

        self.chk_log = self.texts.label(QPushButton(), "Log scale")
        self.chk_log.setObjectName("btnLog")
        self.chk_log.setCheckable(True)
        self.chk_log.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_log.toggled.connect(self.toggle_log_scale)

        self.lbl_log_mult_title = self.texts.label(QLabel(), "Boost")
        self.lbl_log_mult_title.setObjectName("dim")

        self.slider_log_mult = QSlider(Qt.Orientation.Horizontal)
        self.slider_log_mult.setObjectName("smoothSlider")
        self.slider_log_mult.setMinimum(1)
        self.slider_log_mult.setMaximum(5)
        self.slider_log_mult.setSingleStep(1)
        self.slider_log_mult.setPageStep(1)
        self.slider_log_mult.setValue(1)
        self.slider_log_mult.setEnabled(False)
        self.slider_log_mult.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texts.bind(
            self.slider_log_mult.setToolTip,
            "Visual only, in log mode: multiplies by energy to highlight weak and high-energy peaks (K-40, Bi-214, Tl-208)"
        )
        self.slider_log_mult.valueChanged.connect(self.on_log_mult_changed)

        self.lbl_log_mult_val = QLabel("x1")
        self.lbl_log_mult_val.setObjectName("dim")

        self.btn_export = self.texts.label(self._side_button("save"), "Save…")
        self.texts.bind(self.btn_export.setToolTip, "Saves the spectrum as a Radiacode .xml, which keeps everything, or as "
                                                    ".n42, .spe or .csv for other programs")
        self.btn_export.clicked.connect(self.save_spectrum)

        self.btn_calibrate = self.texts.label(self._side_button("calibrate"), "Calibrate with a source…")
        self.texts.bind(self.btn_calibrate.setToolTip, "Corrects the energies with the lines of the source being measured: "
                                                    "Th-232, Ra-226, K-40, Cs-137, Co-60, Eu-152 or Na-22")
        self.btn_calibrate.clicked.connect(self.calibrate_energy)
        self.btn_reset_cal = self.texts.label(self._side_button("restore"), "Restore original calibration")
        self.texts.bind(self.btn_reset_cal.setToolTip, "Deletes calibration.json and goes back to the original "
                                                       "calibration of the Radiacode")
        self.btn_reset_cal.setEnabled(self.custom_cal_coeffs is not None)
        self.btn_reset_cal.clicked.connect(self.reset_calibration)

        self.btn_recenter = self.texts.label(QPushButton(), "Recentre")
        self.btn_recenter.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texts.bind(self.btn_recenter.setToolTip, "Resets the zoom and centres the spectrum in the view")
        self.btn_recenter.clicked.connect(self.recenter_plot)

        self.btn_labels = self.texts.label(QPushButton(), "Labels")
        self.btn_labels.setObjectName("btnLog")
        self.btn_labels.setCheckable(True)
        self.btn_labels.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texts.bind(self.btn_labels.setToolTip, "Shows or hides the name and the energy above each peak")
        # Through the settings page, which has the same option
        self.btn_labels.toggled.connect(lambda shown: self.settings_page.set_values({"show_peak_labels": shown}))

        self.lbl_status = QLabel()
        self.lbl_status.setObjectName("statusBadge")

        self.lbl_smooth_title = self.texts.label(QLabel(), "Smoothing")
        self.lbl_smooth_title.setObjectName("dim")

        self.slider_smooth = QSlider(Qt.Orientation.Horizontal)
        self.slider_smooth.setObjectName("smoothSlider")
        self.slider_smooth.setMinimum(1)
        self.slider_smooth.setMaximum(5)
        self.slider_smooth.setSingleStep(1)
        self.slider_smooth.setPageStep(1)
        self.slider_smooth.setValue(1)
        self.slider_smooth.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texts.bind(self.slider_smooth.setToolTip, "x1: original histogram | x2–x5: increasingly smoothed line")
        self.slider_smooth.valueChanged.connect(self.on_smooth_changed)

        self.lbl_smooth_val = QLabel("x1")
        self.lbl_smooth_val.setObjectName("dim")

        self.btn_compare = self._side_button("compare")
        self.texts.bind(self.btn_compare.setToolTip, "Draws another saved spectrum over this one, scaled to the same "
                                                     "measurement time")
        self.btn_compare.clicked.connect(self.toggle_comparison)

        self.btn_timed = self.texts.label(self._side_button("timer"), "Scheduled measurement…")
        self.texts.bind(self.btn_timed.setToolTip, "Stops by itself after the time or the counts you choose, warns you and "
                                                   "saves the spectrum")
        self.btn_timed.clicked.connect(self.schedule_measurement)

        self.btn_share = self.texts.label(self._side_button("share", leaves_settings=False), "Share a spectrum…")
        self.btn_share.clicked.connect(self.share_spectrum)
        self.btn_feedback = self.texts.label(self._side_button("feedback", leaves_settings=False), "Send feedback")
        self.btn_feedback.clicked.connect(lambda: open_page(FEEDBACK_URL, self))

        self.btn_settings = self.texts.label(self._side_button("settings", leaves_settings=False), "Settings")
        self.btn_settings.setCheckable(True)
        self.btn_settings.toggled.connect(self._toggle_settings)

        self.btn_help = self.texts.label(self._side_button("help", leaves_settings=False), "Help")
        help_menu = QMenu(self.btn_help)
        self.act_donate = self.texts.label(help_menu.addAction(""), "☕ Support GammaNet")
        self.act_donate.setVisible(bool(DONATE_URL))
        self.act_donate.triggered.connect(lambda: open_page(DONATE_URL, self))
        self.act_update = self.texts.label(help_menu.addAction(""), "Check for updates")
        self.act_update.triggered.connect(lambda: self.check_updates(manual=True))
        self.act_about = self.texts.label(help_menu.addAction(""), "About GammaNet")
        self.act_about.triggered.connect(self.show_about)
        # Not setMenu: with it, the style sheet does not align the button with the others
        self.btn_help.clicked.connect(lambda: help_menu.popup(
            self.btn_help.mapToGlobal(QPoint(0, -help_menu.sizeHint().height()))))

        self.btn_sidebar = QPushButton()
        self.btn_sidebar.setObjectName("btnSidebar")
        self.texts.paint(lambda: self.btn_sidebar.setIcon(
            line_icon("menu", theme.C_TEXT, theme.C_TEXT_OFF, self.devicePixelRatioF(), 20)))
        self.btn_sidebar.setIconSize(QSize(20, 20))
        self.btn_sidebar.setFixedSize(34, 34)
        self.btn_sidebar.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sidebar.clicked.connect(self.toggle_sidebar)
        QShortcut(QKeySequence("Ctrl+B"), self).activated.connect(self.toggle_sidebar)

        # Header: side bar button, title, status and acquisition actions
        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(self.btn_sidebar)
        app_logo = QLabel()
        self.texts.paint(lambda: app_logo.setPixmap(logo_pixmap(30, self.devicePixelRatioF())))
        header.addWidget(app_logo)
        app_title = QLabel("GammaNet")
        app_title.setObjectName("appTitle")
        header.addWidget(app_title)
        header.addSpacing(8)
        header.addWidget(self.lbl_status)
        header.addStretch()
        for widget in (self.btn_connect, self.btn_sim, self.btn_stop, self.btn_reset):
            header.addWidget(widget)
        self.theme_switch = ThemeSwitch(self.settings["dark"])
        self.theme_switch.chosen.connect(self._set_dark)
        header.addSpacing(6)
        header.addWidget(self.theme_switch)
        root_layout.addLayout(header)

        # Below the header, the side bar and the content
        self.sidebar = Sidebar()
        for btn in (self.btn_share, self.btn_feedback, self.btn_settings, self.btn_help):
            self.sidebar.add_bottom_button(btn)
        # Once they are in the bar: shown before, a button opens for a moment as a window of its own
        self.btn_share.setVisible(bool(SPECTRUM_URL))
        self.btn_feedback.setVisible(bool(FEEDBACK_URL))
        body = QHBoxLayout()
        body.setSpacing(0)  # the side bar has its own gap, which slides with it
        body.addWidget(self.sidebar)
        content_layout = QVBoxLayout()
        content_layout.setSpacing(12)
        body.addLayout(content_layout, stretch=1)
        root_layout.addLayout(body, stretch=1)

        # Alarm of the rate, also visible from the other functions
        self.alarm_strip, self.lbl_alarm, alarm_layout = self._make_strip(content_layout)
        self.btn_alarm_view = self.texts.label(QPushButton(), "See the plot")
        self.btn_alarm_view.clicked.connect(lambda: self._show_function(self.rate_page))
        self.btn_alarm_dismiss = self.texts.label(QPushButton(), "Dismiss")
        self.btn_alarm_dismiss.clicked.connect(self._dismiss_alarm)
        # Scheduled measurement: in progress or just finished
        self.timed_strip, self.lbl_timed, timed_layout = self._make_strip(content_layout)
        self.btn_timed_folder = QPushButton()
        self.texts.bind(self.btn_timed_folder.setText, "Show in folder")
        self.btn_timed_folder.clicked.connect(self._show_timed_file)
        self.btn_timed_close = QPushButton()
        self.btn_timed_close.clicked.connect(self._close_timed)
        for strip_layout, btn in ((alarm_layout, self.btn_alarm_view), (alarm_layout, self.btn_alarm_dismiss),
                                  (timed_layout, self.btn_timed_folder), (timed_layout, self.btn_timed_close)):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            strip_layout.addWidget(btn)

        # New version: only visible when there is one
        self.update_strip = QFrame()
        self.update_strip.setObjectName("bgStrip")
        self.update_strip.setProperty("state", "busy")
        update_layout = QHBoxLayout(self.update_strip)
        update_layout.setContentsMargins(12, 6, 8, 6)
        update_layout.setSpacing(8)
        self.lbl_update = QLabel()
        self.lbl_update.setWordWrap(True)
        update_layout.addWidget(self.lbl_update, stretch=1)
        self.btn_update_news = self.texts.label(QPushButton(), "What's new")
        self.btn_update_news.clicked.connect(lambda: open_page(updater.PAGE_URL, self))
        self.btn_update_later = self.texts.label(QPushButton(), "Not now")
        self.btn_update_later.clicked.connect(self._dismiss_update)
        self.btn_update = QPushButton()
        self.btn_update.setObjectName("btnPrimary")
        self.btn_update.clicked.connect(self._update_step)
        for btn in (self.btn_update_news, self.btn_update_later, self.btn_update):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            update_layout.addWidget(btn)
        self.update_strip.hide()
        content_layout.addWidget(self.update_strip)

        # The page of each function and the settings page alternate
        self.main_page = QWidget()
        main_layout = QVBoxLayout(self.main_page)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(12)
        self.settings_page = SettingsPage(self.settings)
        self.settings_page.changed.connect(self._on_setting_changed)
        self.settings_page.closed.connect(lambda: self.btn_settings.setChecked(False))
        self.pages = QStackedWidget()
        self.pages.addWidget(self.settings_page)
        self.functions = []
        self.btn_spectrum = self.texts.label(self._side_button("spectrum", leaves_settings=False), "Spectrum and acquisition")
        self._add_function(self.btn_spectrum, self.main_page, (
            (self.texts.label(QLabel(), "Spectrum"),
             (self.btn_open, self.btn_timed, self.btn_export, self.btn_compare)),
            (self.texts.label(QLabel(), "Background"), (self.btn_side_measure_bg, self.btn_set_bg, self.btn_load_bg)),
            (self.texts.label(QLabel(), "Calibration"), (self.btn_calibrate, self.btn_reset_cal)),
        ))
        pg.setConfigOptions(antialias=True)
        self._build_summary_page()
        self._build_regions_page()
        self._build_refined_page()
        self._build_composition_page()
        self._build_activity_page()
        self._build_nuclides_page()
        self._build_ratios_page()
        self._build_dose_page()
        self._build_batch_page()
        self._build_quality_page()
        self.spectrum_pages = (self.main_page, self.summary_page, self.regions_page, self.refined_page, self.composition_page, self.activity_page, self.nuclides_page, self.ratios_page, self.quality_page)
        self._build_rate_page()
        self._build_spectrogram_page()
        self._show_function(self.main_page)
        content_layout.addWidget(self.pages, stretch=1)

        # Background strip: which one is in use, and what to do if there is none or it is outdated
        self.bg_strip = QFrame()
        self.bg_strip.setObjectName("bgStrip")
        strip_layout = QHBoxLayout(self.bg_strip)
        strip_layout.setContentsMargins(12, 6, 8, 6)
        strip_layout.setSpacing(8)
        self.lbl_bg_info = QLabel()
        self.lbl_bg_info.setWordWrap(True)
        strip_layout.addWidget(self.lbl_bg_info, stretch=1)
        for widget in (self.btn_finish_bg, self.btn_cancel_bg, self.btn_forget_bg, self.btn_measure_bg):
            strip_layout.addWidget(widget)
        main_layout.addWidget(self.bg_strip)
        self._update_bg_strip()

        # Main content
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(12)
        splitter.setChildrenCollapsible(False)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setAcceptDrops(False)  # the window takes the files dropped on it
        self.setAcceptDrops(True)
        self.texts.bind(lambda text: self.plot_widget.setLabel("bottom", text, color=theme.C_TEXT_DIM), "Energy (keV)")
        self.plot_widget.getAxis("bottom").enableAutoSIPrefix(False)
        self.texts.bind(lambda text: self.plot_widget.setLabel("left", text, color=theme.C_TEXT_DIM), "Counts")
        self.plot_widget.getAxis("left").setWidth(64)

        # Overlaid background curve (semi-transparent grey)
        self.bg_curve = self.plot_widget.plot(fillLevel=0)
        self.bg_curve.setZValue(1)

        self.curve = self.plot_widget.plot(stepMode="center", fillLevel=0)
        self.curve.setZValue(2)

        self.compare_curve = self.plot_widget.plot()
        self.compare_curve.setZValue(2.2)

        self.peak_scatter = pg.ScatterPlotItem(size=9)
        self.peak_scatter.setZValue(3)
        self.plot_widget.addItem(self.peak_scatter)

        # Invisible point: reserves room above the maximum for the peak labels
        self.headroom = pg.ScatterPlotItem(size=1, pen=None, brush=pg.mkBrush(0, 0, 0, 0))
        self.plot_widget.addItem(self.headroom)

        self.v_line = pg.InfiniteLine(angle=90, movable=False)
        self.h_line = pg.InfiniteLine(angle=0, movable=False)
        self.plot_widget.addItem(self.v_line, ignoreBounds=True)
        self.plot_widget.addItem(self.h_line, ignoreBounds=True)

        self.cursor_label = pg.TextItem(text="", anchor=(1, 0))
        self.cursor_label.setFont(self._label_font)
        self.plot_widget.addItem(self.cursor_label, ignoreBounds=True)
        self.cursor_label.setZValue(10)
        self.texts.paint(self._paint_spectrum)
        for item in (self.v_line, self.h_line, self.cursor_label):
            item.hide()
        self.plot_widget.getPlotItem().getViewBox().sigRangeChanged.connect(
            lambda *_: self._declutter_labels()
        )

        self.proxy = pg.SignalProxy(
            self.plot_widget.scene().sigMouseMoved, rateLimit=60, slot=self.on_mouse_moved
        )

        self.plot_tips = PlotTips(self.plot_widget, lambda: self.peak_labels)
        self.plot_widget.viewport().installEventFilter(self)

        # Plot card: title + legend, and a notice while there is no data
        plot_card = QFrame()
        plot_card.setObjectName("card")
        plot_layout = QVBoxLayout(plot_card)
        plot_layout.setContentsMargins(12, 10, 12, 8)
        plot_layout.setSpacing(6)
        plot_header = QHBoxLayout()
        plot_title = self.texts.label(QLabel(), "Gamma spectrum")
        plot_title.setObjectName("panelTitle")
        self.lbl_legend = QLabel()
        self.lbl_legend.setObjectName("dim")
        self._update_legend(show_bg=False)
        self.lbl_file = QLabel()
        self.lbl_file.setObjectName("dim")
        self.lbl_file.setTextFormat(Qt.TextFormat.PlainText)  # it shows names taken from files
        plot_header.addWidget(plot_title)
        plot_header.addSpacing(8)
        plot_header.addWidget(self.lbl_file)
        self.lbl_legend.setWordWrap(True)  # in a narrow window, instead of making it wider
        self.lbl_legend.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        plot_header.addSpacing(8)
        plot_header.addWidget(self.lbl_legend, stretch=1)
        plot_layout.addLayout(plot_header)

        empty_page = QWidget()
        empty_layout = QVBoxLayout(empty_page)
        empty_title = self.texts.label(QLabel(), "No spectrum yet")
        empty_title.setObjectName("emptyTitle")
        empty_text = self.texts.label(QLabel(), "Connect the Radiacode over USB, open a saved spectrum or start a simulation.")
        empty_text.setObjectName("dim")
        empty_layout.addStretch()
        for lbl in (empty_title, empty_text):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_layout.addWidget(lbl)
        empty_layout.addStretch()

        self.plot_stack = QStackedWidget()
        self.plot_stack.addWidget(empty_page)
        self.plot_stack.addWidget(self.plot_widget)
        plot_layout.addWidget(self.plot_stack, stretch=1)

        # Verdict: what the network and the peaks say together
        self.verdict_card = QFrame()
        self.verdict_card.setObjectName("card")
        verdict_layout = QVBoxLayout(self.verdict_card)
        verdict_layout.setContentsMargins(14, 10, 14, 10)
        verdict_layout.setSpacing(4)
        verdict_row = QHBoxLayout()
        verdict_row.setSpacing(12)
        self.lbl_verdict_title = QLabel()
        self.lbl_verdict_title.setObjectName("verdictTitle")
        self.lbl_verdict = QLabel()
        self.lbl_verdict.setObjectName("verdict")
        self.lbl_verdict.setWordWrap(True)
        self.lbl_level = QLabel()
        self.lbl_level.setObjectName("level")
        verdict_row.addWidget(self.lbl_verdict, stretch=1)
        verdict_row.addWidget(self.lbl_level)
        self.lbl_reasons = QLabel()
        self.lbl_reasons.setObjectName("dim")
        self.lbl_reasons.setWordWrap(True)
        verdict_layout.addWidget(self.lbl_verdict_title)
        verdict_layout.addLayout(verdict_row)
        verdict_layout.addWidget(self.lbl_reasons)
        self.verdict_card.hide()
        plot_column = QWidget()
        column_layout = QVBoxLayout(plot_column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(12)
        column_layout.addWidget(self.verdict_card)
        column_layout.addWidget(plot_card, stretch=1)

        # Controls of the plot, below it: the background and the view, each in its row to fit in a narrow window
        controls = QFrame()
        controls.setObjectName("card")
        rows = QVBoxLayout(controls)
        rows.setContentsMargins(12, 8, 12, 8)
        rows.setSpacing(8)
        lbl_bg = self.texts.label(QLabel(), "Background")
        lbl_bg.setObjectName("dim")
        for widgets in (
            (lbl_bg, self.chk_sub_bg, self.chk_show_bg, self.chk_auto_scale, self.spin_bg_scale, None, self.btn_recenter),
            (self.lbl_smooth_title, self.slider_smooth, self.lbl_smooth_val, None, self.btn_labels, self.chk_log, self.lbl_log_mult_title,
             self.slider_log_mult, self.lbl_log_mult_val),
        ):
            row = QHBoxLayout()
            row.setSpacing(8)
            for widget in widgets:
                if widget is None:
                    row.addStretch()
                else:
                    row.addWidget(widget)
            rows.addLayout(row)
        column_layout.addWidget(controls)
        splitter.addWidget(plot_column)

        # Side panel: metrics + tables
        side_panel = QWidget()
        side_panel.setObjectName("sidePanel")
        side_panel.setMinimumWidth(370)
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(14, 12, 14, 12)
        side_layout.setSpacing(6)

        metrics_layout = QGridLayout()
        metrics_layout.setHorizontalSpacing(16)
        metrics_layout.setVerticalSpacing(0)
        self.lbl_rate_title = QLabel()
        self.lbl_cpm_value = QLabel("--")
        self.lbl_dose_value = QLabel("-- µSv/h")
        self.lbl_total_value = QLabel("--")
        self.lbl_time_value = QLabel("--")
        for i, (name_lbl, value_lbl) in enumerate((
            (self.lbl_rate_title, self.lbl_cpm_value),
            (self.texts.label(QLabel(), "Estimated dose"), self.lbl_dose_value),
            (self.texts.label(QLabel(), "Total counts"), self.lbl_total_value),
            (self.texts.label(QLabel(), "Measurement time"), self.lbl_time_value),
        )):
            row, col = divmod(i, 2)
            name_lbl.setObjectName("metricTitle")
            value_lbl.setObjectName("metricValue")
            metrics_layout.addWidget(name_lbl, row * 3, col)
            metrics_layout.addWidget(value_lbl, row * 3 + 1, col)
        metrics_layout.setRowMinimumHeight(2, 6)
        metrics_layout.setColumnStretch(0, 1)
        metrics_layout.setColumnStretch(1, 1)
        side_layout.addLayout(metrics_layout)
        side_layout.addSpacing(6)

        self.lbl_ai_title = self.texts.label(
            QLabel(),
            "Source or chain (neural network)"
            if self.network is not None
            else "Source or chain (neural network not loaded)"
        )
        self.ai_table = self._make_table(["Source", "Probability", "Evidence"], {1: 120, 2: 110}, bar_col=1, rows=5)
        self.cand_table = self._make_table(["Isotope", "Confidence", "Lines"], {1: 120, 2: 56}, bar_col=1, rows=5)
        self.table = self._make_table(["keV", "Height", "Net area", "Isotope", "ΔE"], {0: 60, 1: 56, 2: 104, 4: 46})
        for tbl in (self.ai_table, self.cand_table):
            tbl.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
            tbl.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
            tbl.cellClicked.connect(lambda row, _, tbl=tbl: self._choose_row(tbl, row))
        cand_title = self.texts.label(QLabel(), "Evidence per isotope")
        peaks_title = self.texts.label(QLabel(), "Detected peaks")
        for title_lbl, tbl, stretch in (
            (self.lbl_ai_title, self.ai_table, 0),
            (cand_title, self.cand_table, 0),
            (peaks_title, self.table, 1),
        ):
            title_lbl.setObjectName("panelTitle")
            side_layout.addWidget(title_lbl)
            side_layout.addWidget(tbl, stretch)

        side_scroll = QScrollArea()  # in a low window it scrolls, instead of making the window taller than the screen
        side_scroll.setObjectName("card")
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setMinimumWidth(side_panel.minimumWidth() + 12)
        side_scroll.setWidget(side_panel)
        side_scroll.viewport().setAutoFillBackground(False)
        side_panel.setAutoFillBackground(False)
        splitter.addWidget(side_scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([980, 400])
        main_layout.addWidget(splitter, stretch=1)

    def _build_summary_page(self):
        self.summary_page = SummaryPage()
        self.btn_summary = self.texts.label(self._side_button("summary", leaves_settings=False), "Analysis")
        copy = lambda icon, text, original: self._copy_of(icon, text, original)
        self.btn_summary_report = self.texts.label(self._side_button("file"), "PDF report…")
        self.btn_summary_report.clicked.connect(self.save_report)
        self._add_function(self.btn_summary, self.summary_page, (
            (self.texts.label(QLabel(), "Spectrum"), (
                copy("open", "Open spectrum…", self.btn_open), copy("timer", "Scheduled measurement…", self.btn_timed), self.btn_summary_report)),
            (self.texts.label(QLabel(), "Background"), (
                copy("measure", "Measure background…", self.btn_side_measure_bg), copy("file", "Load file", self.btn_load_bg))),
        ))
        self.summary_page.asked.connect(self._on_summary_asked)

    def _copy_of(self, icon, text, original):
        """Another button for what `original` does."""
        button = self.texts.label(self._side_button(icon), text)
        button.clicked.connect(original.click)
        return button

    def _on_summary_asked(self, what):
        {"measure": self.btn_side_measure_bg, "timed": self.btn_timed, "activity": self.btn_activity, "composition": self.btn_composition,
         "nuclides": self.btn_nuclides, "regions": self.btn_regions, "report": self.btn_summary_report}[what].click()

    def _update_summary(self):
        sample = self._sample()
        if self.bg_run is not None or sample is None or self._verdict is None:
            self.summary_page.show_result(None, None, measuring_background=self.bg_run is not None)
            return
        level = self.lbl_level.isVisibleTo(self.verdict_card)
        self.summary_page.show_result(sample, Result(
            self._verdict, self.lbl_verdict.text(), self.lbl_level.text() if level else "",
            self.lbl_level.property("state") or "" if level else "", self.lbl_reasons.text(), list(self._peaks),
            self.activity_page.geometry_for(sample)))

    def _build_regions_page(self):
        self.regions_page = RegionsPage()
        self.btn_regions = self.texts.label(self._side_button("regions", leaves_settings=False), "Regions")
        self.btn_regions_open = self.texts.label(self._side_button("open"), "Open spectrum…")
        self.btn_regions_open.clicked.connect(self.btn_open.click)
        self.btn_regions_csv = self.texts.label(self._side_button("save"), "Save as .csv…")
        self.btn_regions_csv.clicked.connect(self.save_regions)
        self.btn_report = self.texts.label(self._side_button("file"), "PDF report…")
        self.btn_report.clicked.connect(self.save_report)
        self._add_function(self.btn_regions, self.regions_page, (
            (self.texts.label(QLabel(), "Regions"), (self.btn_regions_open, self.btn_regions_csv, self.btn_report)),
        ))

    def _build_refined_page(self):
        self.refined_page = RefinedPage(self._line_at, lambda: self._sure)
        self.refined_page.btn_measure.clicked.connect(self.measure_resolution)
        self.btn_refined = self.texts.label(self._side_button("refined", leaves_settings=False), "Refined peaks")
        self.btn_refined_open = self.texts.label(self._side_button("open"), "Open spectrum…")
        self.btn_refined_open.clicked.connect(self.btn_open.click)
        self.btn_refined_csv = self.texts.label(self._side_button("save"), "Save as .csv…")
        self.btn_refined_csv.clicked.connect(self.save_refined)
        self._add_function(self.btn_refined, self.refined_page, (
            (self.texts.label(QLabel(), "Refined peaks"), (self.btn_refined_open, self.btn_refined_csv)),
        ))

    def _build_composition_page(self):
        self.composition_page = CompositionPage()
        self.btn_composition = self.texts.label(self._side_button("composition", leaves_settings=False), "Composition")
        self.btn_composition_open = self.texts.label(self._side_button("open"), "Open spectrum…")
        self.btn_composition_open.clicked.connect(self.btn_open.click)
        self.btn_composition_csv = self.texts.label(self._side_button("save"), "Save as .csv…")
        self.btn_composition_csv.clicked.connect(self.save_composition)
        self._add_function(self.btn_composition, self.composition_page, (
            (self.texts.label(QLabel(), "Composition"), (self.btn_composition_open, self.btn_composition_csv)),
        ))

    def _build_activity_page(self):
        self.activity_page = ActivityPage()
        self.btn_activity = self.texts.label(self._side_button("activity", leaves_settings=False), "Activity")
        self.btn_activity_open = self.texts.label(self._side_button("open"), "Open spectrum…")
        self.btn_activity_open.clicked.connect(self.btn_open.click)
        self.btn_activity_csv = self.texts.label(self._side_button("save"), "Save as .csv…")
        self.btn_activity_csv.clicked.connect(self.save_activity)
        self._add_function(self.btn_activity, self.activity_page, (
            (self.texts.label(QLabel(), "Activity"), (self.btn_activity_open, self.btn_activity_csv)),
        ))

    def _build_nuclides_page(self):
        self.nuclides_page = NuclidesPage()
        self.btn_nuclides = self.texts.label(self._side_button("nuclides", leaves_settings=False), "Nuclides")
        self.btn_nuclides_open = self.texts.label(self._side_button("open"), "Open spectrum…")
        self.btn_nuclides_open.clicked.connect(self.btn_open.click)
        self._add_function(self.btn_nuclides, self.nuclides_page, (
            (self.texts.label(QLabel(), "Nuclides"), (self.btn_nuclides_open,)),
        ))

    def _build_ratios_page(self):
        self.ratios_page = RatiosPage()
        self.btn_ratios = self.texts.label(self._side_button("ratios", leaves_settings=False), "Isotope ratios")
        self._add_function(self.btn_ratios, self.ratios_page, ())

    def _build_dose_page(self):
        self.dose_page = DosePage()
        self.btn_dose = self.texts.label(self._side_button("shield", leaves_settings=False), "Shielding and dose")
        self._add_function(self.btn_dose, self.dose_page, ())

    def _build_batch_page(self):
        self.batch_page = BatchPage(lambda: (self.network, self.settings["min_snr"], self.activity_page.geometry))
        self.batch_page.open_requested.connect(self._open_from_batch)
        self.btn_batch = self.texts.label(self._side_button("batch", leaves_settings=False), "Batch analysis")
        self.btn_batch_files = self.texts.label(self._side_button("file"), "Choose files…")
        self.btn_batch_folder = self.texts.label(self._side_button("open"), "Choose a folder…")
        self.btn_batch_csv = self.texts.label(self._side_button("save"), "Save as .csv…")
        self.btn_batch_clear = self.texts.label(self._side_button("clear"), "Empty the table")
        for btn in (self.btn_batch_files, self.batch_page.btn_first):
            btn.clicked.connect(self.choose_batch_files)
        self.btn_batch_folder.clicked.connect(self.choose_batch_folder)
        self.btn_batch_csv.clicked.connect(self.save_batch)
        self.btn_batch_clear.clicked.connect(self.batch_page.clear)
        self._add_function(self.btn_batch, self.batch_page, (
            (self.texts.label(QLabel(), "Batch analysis"),
             (self.btn_batch_files, self.btn_batch_folder, self.btn_batch_csv, self.btn_batch_clear)),
        ))

    def _build_quality_page(self):
        self.quality_page = QualityPage()
        self.btn_quality = self.texts.label(self._side_button("quality", leaves_settings=False), "Quality control")
        self.btn_quality_open = self.texts.label(self._side_button("open"), "Open spectrum…")
        self.btn_quality_open.clicked.connect(self.btn_open.click)
        self.btn_quality_csv = self.texts.label(self._side_button("save"), "Save as .csv…")
        self.btn_quality_csv.clicked.connect(self.save_quality)
        self._add_function(self.btn_quality, self.quality_page, (
            (self.texts.label(QLabel(), "Quality control"), (self.btn_quality_open, self.btn_quality_csv)),
        ))

    def _build_rate_page(self):
        self.rate_page = RatePage(self.settings)
        self.rate_page.changed.connect(self._on_page_setting)
        self.btn_rate = self.texts.label(self._side_button("rate", leaves_settings=False), "Time plot")
        self.btn_rate_csv = self.texts.label(self._side_button("save"), "Save as .csv…")
        self.btn_rate_csv.clicked.connect(self.save_rates)
        self.btn_rate_clear = self.texts.label(self._side_button("clear"), "Empty the plot")
        self.btn_rate_clear.clicked.connect(self.rate_page.clear)
        self._add_function(self.btn_rate, self.rate_page, (
            (self.texts.label(QLabel(), "Time plot"), (self.btn_rate_csv, self.btn_rate_clear)),
        ))

    def _build_spectrogram_page(self):
        self.spectrogram_page = SpectrogramPage(
            lambda s: self._apply_custom_calibration(s.energies) if s.live else s.energies)
        self.spectrogram_page.analyse.connect(self._analyse_section)
        self.btn_spectrogram = self.texts.label(self._side_button("spectrogram", leaves_settings=False), "Spectrogram")
        self.btn_open_rcspg = self.texts.label(self._side_button("open"), "Open spectrogram…")
        self.btn_open_rcspg.clicked.connect(self.open_spectrogram)
        self.btn_save_rcspg = self.texts.label(self._side_button("save"), "Save spectrogram…")
        self.btn_save_rcspg.clicked.connect(self.save_spectrogram)
        self._add_function(self.btn_spectrogram, self.spectrogram_page, (
            (self.texts.label(QLabel(), "Spectrogram"), (self.btn_open_rcspg, self.btn_save_rcspg)),
        ))

    @staticmethod
    def _make_strip(layout):
        """Hidden strip for a notice above the pages: (strip, label, layout for its buttons)."""
        strip = QFrame()
        strip.setObjectName("bgStrip")
        strip_layout = QHBoxLayout(strip)
        strip_layout.setContentsMargins(12, 6, 8, 6)
        strip_layout.setSpacing(8)
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        strip_layout.addWidget(label, stretch=1)
        strip.hide()
        layout.addWidget(strip)
        return strip, label, strip_layout

    @staticmethod
    def _set_state(widget, state):
        """Colours of the style sheet for `state`."""
        if widget.property("state") != state:
            widget.setProperty("state", state)
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _paint_spectrum(self):
        paint_plot(self.plot_widget)
        # 1 px: Qt takes about six times longer to draw a wider line
        self.bg_curve.setPen(pg.mkPen(color=self._alpha(theme.C_BACKGROUND, 150), width=1))
        self.bg_curve.setBrush(pg.mkBrush(self._alpha(theme.C_BACKGROUND, 25)))
        self.curve.setPen(pg.mkPen(color=theme.C_ACCENT, width=1))
        self.curve.setBrush(pg.mkBrush(self._alpha(theme.C_ACCENT, 45)))
        self.compare_curve.setPen(pg.mkPen(color=theme.C_COMPARE, width=1))
        self.peak_scatter.setBrush(pg.mkBrush(theme.C_PEAK))
        self.peak_scatter.setPen(pg.mkPen(theme.C_SURFACE, width=1.5))
        for line in (self.v_line, self.h_line):
            line.setPen(pg.mkPen(self._alpha(theme.C_TEXT_DIM, 120), width=1))
        self.cursor_label.setColor(theme.C_TEXT)
        self.cursor_label.fill = pg.mkBrush(self._alpha(theme.C_RAISED, 235))
        self.cursor_label.border = pg.mkPen(theme.C_BORDER, width=1)
        self.cursor_label.update()

    @staticmethod
    def _alpha(color, alpha):
        c = QColor(color)
        c.setAlpha(alpha)
        return c

    def _side_button(self, icon, leaves_settings=True):
        """Button of the side bar. What most of them do is seen in the main view, so they leave the settings page."""
        btn = QPushButton()
        self.texts.paint(lambda: btn.setIcon(line_icon(
            icon, theme.C_TEXT_DIM, theme.C_TEXT_OFF, self.devicePixelRatioF(), gap=ICON_GAP, on_color=theme.C_ON_ACCENT)))
        btn.setIconSize(QSize(18 + ICON_GAP, 18))
        if leaves_settings:
            btn.clicked.connect(lambda: self.btn_settings.setChecked(False))
        return btn

    def _make_table(self, headers, widths, bar_col=None, rows=None):
        """Read-only table; `widths` fixes columns and the rest take up the free space."""
        tbl = QTableWidget(0, len(headers))
        tbl.setHorizontalHeaderLabels(headers)
        for col, text in enumerate(headers):
            self.texts.bind(tbl.horizontalHeaderItem(col).setText, text)
        header = tbl.horizontalHeader()
        header.setHighlightSections(False)
        header.setFixedHeight(28)
        for col in range(len(headers)):
            if col in widths:
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
                tbl.setColumnWidth(col, widths[col])
            else:
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
            tbl.horizontalHeaderItem(col).setTextAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
        tbl.verticalHeader().setVisible(False)
        tbl.verticalHeader().setMinimumSectionSize(20)
        tbl.verticalHeader().setDefaultSectionSize(25)
        tbl.setShowGrid(False)
        tbl.setAlternatingRowColors(True)
        tbl.setWordWrap(False)
        tbl.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        if bar_col is not None:
            tbl.setItemDelegateForColumn(bar_col, PercentBarDelegate(tbl))
        if rows:
            tbl.setFixedHeight(rows * 25 + 30)
        else:
            tbl.setMinimumHeight(80)
        return tbl

    @staticmethod
    def _set_cell(tbl, row, col, text, percent=None):
        item = QTableWidgetItem(text)
        item.setToolTip(text)
        if percent is not None:
            item.setData(Qt.ItemDataRole.UserRole, float(percent))
        tbl.setItem(row, col, item)

    def _update_legend(self, show_bg):
        entries = [(theme.C_ACCENT, "━", tr("Spectrum"))]
        if show_bg:
            entries.append((theme.C_BACKGROUND, "━", tr("Background")))
        if self.comparison is not None:
            name = self.comparison.name
            entries.append((theme.C_COMPARE, "━", html.escape(name if len(name) <= 28 else name[:27] + "…")))
        entries += [(theme.C_PEAK, "●", tr("Identified peak")), (theme.C_PEAK, "○", tr("Unidentified"))]
        if self._marked is not None:
            name, found = self._marked
            entries.append((theme.C_MARK, "●", tr("Peaks of {name}", name=name) if found else tr("No peaks of {name}", name=name)))
            if self._expected:
                entries.append((theme.C_MARK, "┆", tr("Expected, but not detected")))
        self.lbl_legend.setText("&nbsp;&nbsp;&nbsp; ".join(  # a line can only end between two entries
            f'<span style="color:{color}">{mark}</span>&nbsp;{name.replace(" ", "&nbsp;")}' for color, mark, name in entries
        ))

    def _choose_row(self, table, row):
        """Mark in the plot the peaks of a source or an isotope. A second click takes the marks off."""
        chosen = (table, table.item(row, 0).data(self.KEY_ROLE))
        self._chosen = None if chosen == self._chosen else chosen
        self.refresh_display(force_peaks=True)

    def _chosen_isotopes(self):
        """Isotopes of the chosen row. The lists change during a measurement: it only counts while it is in them."""
        self._marked, isotopes = None, set()
        for table in (self.ai_table, self.cand_table):
            table.clearSelection()
            for row in range(table.rowCount()):
                key = table.item(row, 0).data(self.KEY_ROLE)
                if self._chosen == (table, key):
                    table.selectRow(row)
                    self._marked = (label_name(key), 0)
                    isotopes = CLASS_ISOTOPES.get(key, {key}) if table is self.ai_table else {key}
        return isotopes

    def _declutter_labels(self):
        """Hide labels that would overlap, giving priority to the most relevant peaks."""
        for line in self.peak_lines:
            if getattr(line, "label", None) is not None:
                line.label.setVisible(self.settings["show_peak_labels"])
        if not self.peak_labels:
            return
        if not self.settings["show_peak_labels"]:
            for lbl in self.peak_labels:
                lbl.hide()
            return
        px_w, px_h = self.plot_widget.getPlotItem().getViewBox().viewPixelSize()
        if px_w <= 0 or px_h <= 0:
            return
        # Markers count too: no label may cover a neighbouring peak
        placed = [
            QRectF(lbl.pos().x() / px_w - 5, -lbl.pos().y() / px_h - 5, 10, 10)
            for lbl in self.peak_labels
        ]
        for lbl in self.peak_labels:  # already sorted by priority
            size = lbl.boundingRect()
            rect = QRectF(
                lbl.pos().x() / px_w - size.width() / 2, -lbl.pos().y() / px_h - 1.25 * size.height(),
                size.width(), size.height(),
            )
            # One that is shown stays until it overlaps clearly, so that it does not come and go with the noise
            room = rect.adjusted(3, 3, -3, -3) if lbl.isVisible() else rect
            free = not any(room.intersects(other) for other in placed)
            if free and not lbl.isVisible():
                lbl.setOpacity(0.25)
                self._label_fade.start()
            lbl.setVisible(free)
            if free:
                placed.append(rect)

    def _set_status(self, text, state=""):
        self._base_status = text
        self.lbl_status.setText(tr(text))
        self.lbl_status.setProperty("state", state)
        self.lbl_status.style().unpolish(self.lbl_status)
        self.lbl_status.style().polish(self.lbl_status)

    def start_acquisition(self, simulate=False):
        if self.worker:
            self.stop_acquisition()

        self.worker = RadiaCodeWorker(simulate=simulate, interval_ms=self.settings["interval_ms"])
        self.worker.device_identified.connect(self._on_device_identified)
        self.worker.reset_done.connect(self._on_reset_done)
        self.worker.spectrum_updated.connect(self.on_new_spectrum)
        self.worker.metrics_updated.connect(self.update_metrics)
        self.worker.rate_read.connect(self._on_rate)
        self.worker.status_changed.connect(self._update_status)
        self.worker.connection_lost.connect(self._on_connection_lost)
        self.worker.error_occurred.connect(self.handle_error)
        self.worker.driver_needed.connect(self._offer_usb_driver)
        self.recorder.reset()
        self.spectrogram_page.show_spectrogram(None)
        self.alarm.restart()
        self._update_alarm_strip()
        self.worker.start()

        self.btn_connect.setEnabled(False)
        self.btn_sim.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_reset.setEnabled(True)

    def _update_status(self, text):
        if self.worker is None:
            return  # it was waiting to be shown when the measurement stopped
        if "Connected" in text or "Simulation" in text:
            self._set_status(text, "ok")
        else:
            self._set_status(text, "busy")

    def _on_connection_lost(self):
        """The worker goes on trying to connect. The spectrum stays; the rate is not known until then."""
        if self.worker is None:
            return
        self.rate_page.history.add_gap()
        self._last_cpm = None
        self._last_dose = None
        self._show_rate()

    def stop_acquisition(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
            self.rate_page.history.add_gap()
            self._alarm_timer.stop()
        self.device_serial = ""
        self._end_bg_run()
        if self.timed_run is not None:
            self.timed_run = None
            self._update_timed_strip()
        self.btn_connect.setEnabled(True)
        self.btn_sim.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_reset.setEnabled(False)
        self._set_status("● Stopped")

    def reset_spectrum(self):
        if self.settings["confirm_clear"]:
            answer = QMessageBox.question(
                self, tr("Clear"),
                tr("Erase the spectrum? The one accumulated in the Radiacode is erased too."),
                defaultButton=QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        if self.worker:
            self.worker.request_reset()
            self._clear_peak_labels()
            self.peak_scatter.setData([], [])
            self.table.setRowCount(0)
            self.cand_table.setRowCount(0)
            self.ai_table.setRowCount(0)

    # --- Spectra saved in files ---
    def dragEnterEvent(self, event):
        if self.bg_run is None and dropped_file(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = dropped_file(event)
        if path:
            event.acceptProposedAction()
            # Afterwards, so that the dialogs do not block the program the file comes from
            QTimer.singleShot(0, lambda: self.open_spectrum_file(path))

    def choose_spectrum_file(self):
        dialog = OpenSpectrumDialog(self)
        if dialog.exec():
            self.open_spectrum_file(dialog.path)
        dialog.deleteLater()

    def _read_spectrum(self, path, error_title):
        """The spectrum of a file, asking which one if it has several; None if there is none to use."""
        try:
            spectra = read_spectra(path)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, error_title, str(e))
            return None
        if len(spectra) == 1:
            return spectra[0]
        names = [f"{i}. {s.name}" for i, s in enumerate(spectra, 1)]
        name, accepted = QInputDialog.getItem(
            self, tr("Choose a spectrum"), tr("The file has {n} spectra:", n=len(spectra)), names, 0, False)
        return spectra[names.index(name)] if accepted else None

    def open_spectrum_file(self, path):
        """Show and analyse a saved spectrum. A measurement in progress stops here, but goes on in the Radiacode."""
        if self.bg_run is not None:
            return
        spectrum = self._read_spectrum(path, tr("Error opening the spectrum"))
        if spectrum is None or self.bg_run is not None:
            return
        self._show_spectrum(spectrum)
        self.spectrogram_page.show_spectrogram(spectrum.spectrogram)

    def _show_spectrum(self, spectrum):
        if self.worker:
            self.stop_acquisition()
            # The last readings may still be queued: they must not arrive after the file and replace it
            QCoreApplication.sendPostedEvents(None, QEvent.Type.MetaCall.value)
        self._set_status("● Saved spectrum", "ok")
        if self.current_function not in self.spectrum_pages:  # they also show the spectrum
            self._show_function(self.main_page)
        self.btn_settings.setChecked(False)

        self.opened_file, self.measured_at = spectrum.name, spectrum.measured_at
        self.lbl_file.setText(spectrum.name if spectrum.measured_at is None else
                              f"{spectrum.name} · {datetime.fromtimestamp(spectrum.measured_at):%Y-%m-%d %H:%M}")
        self.btn_calibrate.setEnabled(False)
        self.device_energies = self.last_energies = spectrum.energies
        self.spectrum_origin = (spectrum.serial or "", False)
        self.last_counts = spectrum.counts
        self.last_duration_s = spectrum.live_time_s
        total = float(np.sum(spectrum.counts))
        self.lbl_total_value.setText(number(int(total)))
        self.lbl_time_value.setText(_format_duration(self.last_duration_s))
        self._last_cpm = total * 60.0 / self.last_duration_s if self.last_duration_s else None
        self._last_dose = None  # the files do not have it
        self._show_rate()
        self.plot_stack.setCurrentWidget(self.plot_widget)

        self._choose_background_for(spectrum)
        no_scale = self.background is not None and self.last_duration_s is None
        if no_scale:  # the wrong one would remove real peaks, or leave those of the background
            self.chk_auto_scale.setChecked(False)
            self.chk_auto_scale.setEnabled(False)
            self.chk_sub_bg.setChecked(False)
            self.spin_bg_scale.setEnabled(True)
            self.spin_bg_scale.setValue(1.0)
        self.refresh_display(force_peaks=True)
        self.recenter_plot()
        if no_scale:
            QMessageBox.information(
                self, tr("Open spectrum"),
                tr("The file does not say how long the measurement took, so the background is not subtracted. To "
                   "subtract it, set the x factor by hand (sample time divided by background time) and tick Subtract."),
            )

    def _choose_background_for(self, spectrum):
        """The background saved with the spectrum; if there is none, the one of its device."""
        embedded, serial, current = spectrum.background, spectrum.serial, self.background
        if embedded is not None:
            self._use_background(Background(
                embedded.energies, embedded.counts, embedded.live_time_s, serial=embedded.serial or serial,
                measured_at=embedded.measured_at, source=embedded.name,
            ), store=False)
            self.background_embedded = True
        elif (current is not None and not self.background_embedded and current.source != SOURCE_SIMULATION
              and (not serial or current.serial in (None, serial))):
            self._enable_bg_controls(auto_possible=current.live_time_s is not None)
        else:
            stored = load_background(serial) if serial else None
            self._use_background(stored, store=False)
            self.background_saved = stored is not None
        self._update_bg_strip()

    def _close_file(self):
        """A measurement replaces the spectrum of the file."""
        self.opened_file = ""
        self.lbl_file.clear()
        self.btn_calibrate.setEnabled(True)
        self._last_cpm = None
        self._show_rate()
        if self.background is not None:
            self._enable_bg_controls(auto_possible=self.background.live_time_s is not None)

    # --- Comparison with another spectrum ---
    def toggle_comparison(self):
        if self.comparison is not None:
            self._compare_with(None)
            return
        if self.last_counts is None:
            QMessageBox.information(self, tr("Compare"), tr("Open or measure a spectrum first."))
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Spectrum to compare with"), "",
            tr("Radiacode spectra ({types})", types=" ".join(f"*{ext}" for ext in EXTENSIONS)),
        )
        spectrum = self._read_spectrum(path, tr("Error opening the spectrum")) if path else None
        if spectrum is not None:
            self._compare_with(spectrum)

    def _compare_with(self, spectrum):
        self.comparison = spectrum
        self._update_compare_button()
        self.refresh_display(force_peaks=True)

    def _update_compare_button(self):
        self.btn_compare.setText(tr("Compare…") if self.comparison is None else tr("Stop comparing"))

    def _get_scaled_comparison(self):
        """
        The other spectrum on the energies of this one and scaled to its time, or to its counts if one of the times is
        unknown. If the background is being subtracted, it is subtracted from both: its own one, or else the active one.
        """
        other = self.comparison
        counts = other.counts.copy()
        counts[-4:] = 0.0  # overflow channels
        if self.chk_sub_bg.isChecked() and self.background is not None and self.bg_run is None:
            bg = other.background or self.background
            if other.live_time_s and bg.live_time_s:
                bg_energies = self._background_energies() if bg is self.background else bg.energies
                counts -= rebin(other.energies, bg_energies, bg.counts) * (other.live_time_s / bg.live_time_s)
                counts = np.clip(counts, 0.0, None)
        if other.live_time_s and self.last_duration_s:
            scale = self.last_duration_s / other.live_time_s
        else:
            scale = float(np.sum(self._get_effective_counts()[:-4])) / max(float(np.sum(counts)), 1.0)
        return rebin(self.last_energies, other.energies, counts) * scale

    # --- New versions ---
    def check_updates(self, manual=False):
        """Look for a new version. When the app does it by itself, it only speaks if there is one."""
        if self._update_state in ("downloading", "ready"):
            return
        self._update_manual |= manual  # also if the automatic check is still in progress
        if manual and self.welcome is not None:
            self.welcome.show_update(tr("Looking for a new version…"))
        if self._update_check is not None:
            return
        self._update_check = UpdateCheck()
        self._update_check.done.connect(self._on_update_checked)
        self._update_check.start()

    def _on_update_checked(self, result):
        self._update_check.wait()  # it has just emitted its result
        self._update_check = None
        manual, self._update_manual = self._update_manual, False
        if isinstance(result, updater.Release):
            self._update_release = result
            self._update_state = "available"
            self._show_update_strip()
            if self.welcome is not None:
                self.welcome.show_update(self.lbl_update.text(), self.btn_update.text())
        elif manual:
            text = (tr("You have the latest version ({v}).", v=APP_VERSION) if result is None else
                    tr("Could not check for a new version: {e}", e=result))
            if self.welcome is not None:
                self.welcome.show_update(html.escape(text))
            elif result is None:
                QMessageBox.information(self, tr("Check for updates"), text)
            else:
                QMessageBox.warning(self, tr("Check for updates"), text)

    def _show_update_strip(self):
        state = self._update_state
        self.update_strip.setVisible(state is not None)
        if state is None:
            return
        version = html.escape(self._update_release.version)
        if state == "available":
            text = tr("<b>GammaNet {v} is available.</b> You have {mine}.", v=version, mine=APP_VERSION)
            automatic = self._update_release.url and updater.program_dir()
            button = (tr("Update ({mb} MB)", mb=round(self._update_release.size / 1e6)) if automatic
                      else tr("Download page"))
        elif state == "downloading":
            text = tr("<b>Downloading GammaNet {v}:</b> {percent}%. You can go on measuring.",
                      v=version, percent=self._update_percent)
            button = tr("Cancel")
        else:
            text = tr("<b>GammaNet {v} is ready.</b> The app will close and open again in a few seconds.", v=version)
            button = tr("Restart and update")
        self.lbl_update.setText(text)
        self.btn_update.setText(button)
        self.btn_update_later.setVisible(state != "downloading")

    def _dismiss_update(self):
        self._update_state = None
        self._show_update_strip()

    def _update_step(self):
        """Button of the update strip: download, cancel or install, depending on where the update is."""
        if self._update_state == "downloading":
            self._update_download.cancelled = True
            return
        if self._update_state == "ready":
            self._install_update()
            return
        folder = updater.program_dir()
        if not (folder and self._update_release.url):
            open_page(updater.PAGE_URL, self)
            return
        self._update_state, self._update_percent = "downloading", 0
        self._update_download = UpdateDownload(self._update_release, folder)
        self._update_download.progress.connect(self._on_update_progress)
        self._update_download.done.connect(self._on_update_downloaded)
        self._update_download.start()
        self._show_update_strip()

    def _on_update_progress(self, percent):
        self._update_percent = percent
        self._show_update_strip()

    def _on_update_downloaded(self, result):
        self._update_download.wait()  # it has just emitted its result
        self._update_download = None
        failed = isinstance(result, Exception)
        self._update_state = "available" if failed else "ready"
        self._update_exe = "" if failed else result
        self._show_update_strip()
        if failed and not isinstance(result, updater.Cancelled):
            QMessageBox.warning(self, tr("Update"), tr(
                "The new version could not be downloaded: {e}\n\nTry again later, or download it from:\n{url}",
                e=result, url=updater.PAGE_URL))

    def _install_update(self):
        if self.bg_run is not None:
            QMessageBox.information(self, tr("Update"),
                                    tr("The background is being measured. Finish or cancel it before updating."))
            return
        if self.timed_run is not None:
            QMessageBox.information(self, tr("Update"),
                                    tr("There is a scheduled measurement. Wait until it ends, or cancel it, before updating."))
            return
        try:
            updater.start_install(self._update_exe, self.settings["language"])
        except OSError as e:
            QMessageBox.warning(self, tr("Update"), tr("The update could not start: {e}", e=e))
            return
        self.close()

    def _on_auto_scale_toggled(self):
        has_bg = self.background is not None
        self.spin_bg_scale.setEnabled(has_bg and not self.chk_auto_scale.isChecked())
        self.refresh_display(force_peaks=True)

    def _compute_auto_bg_scale(self):
        """Return (t_sample / t_background) if both times exist and are valid."""
        if (
            self.last_duration_s is not None and self.last_duration_s > 0
            and self.background is not None and self.background.live_time_s
        ):
            return float(self.last_duration_s) / float(self.background.live_time_s)
        return None

    def _enable_bg_controls(self, auto_possible: bool):
        self.chk_sub_bg.setEnabled(True)
        self.chk_sub_bg.setChecked(True)
        self.chk_show_bg.setEnabled(True)
        self.chk_auto_scale.setEnabled(auto_possible)
        if auto_possible:
            self.chk_auto_scale.setChecked(True)
            self.spin_bg_scale.setEnabled(False)
        else:
            self.chk_auto_scale.setChecked(False)
            self.spin_bg_scale.setEnabled(True)
            self.spin_bg_scale.setValue(1.0)

    def _use_background(self, bg, store=True):
        """Make `bg` the active background (None removes it) and store it for its device."""
        self.background = bg
        self.background_embedded = False
        self.background_saved = False
        if bg is None:
            for chk in (self.chk_sub_bg, self.chk_show_bg, self.chk_auto_scale):
                chk.setEnabled(False)
            self.spin_bg_scale.setEnabled(False)
        else:
            if store and bg.serial:
                try:
                    save_background(bg)
                    self.background_saved = True
                except OSError as e:
                    QMessageBox.warning(self, tr("Background"), tr("The background will be used now, but it could not be saved: {e}", e=e))
            self._enable_bg_controls(auto_possible=bg.live_time_s is not None)
        self._update_bg_strip()
        self.refresh_display(force_peaks=True)

    def _on_device_identified(self, serial):
        """Load the background of the device that has just been connected."""
        if self.worker is None:
            return  # stopped before it could answer
        self.device_serial = serial
        stored = load_background(serial) if serial else None
        current = self.background
        # A file without a serial number, loaded by hand, stays for this session
        keep = (current is not None and current.serial is None and current.source != SOURCE_SIMULATION
                and not self.background_embedded)
        if not keep:
            self._use_background(stored, store=False)
            self.background_saved = stored is not None
        self._update_bg_strip()

    def set_background(self):
        if self.last_counts is None or self.last_energies is None:
            QMessageBox.information(self, tr("Background"), tr("There is no spectrum yet to use as the background."))
            return
        serial, simulated = self.spectrum_origin
        self._use_background(Background(
            self.device_energies.copy(), self.last_counts.copy(), self.last_duration_s,
            serial=serial or None, measured_at=self.measured_at,
            source=self.opened_file or (SOURCE_SIMULATION if simulated else SOURCE_CURRENT),
        ))

    def load_background_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Load background spectrum"),
            "",
            tr("Radiacode spectra ({types})", types=" ".join(f"*{ext}" for ext in EXTENSIONS)),
        )
        if not path:
            return
        loaded = self._read_spectrum(path, tr("Error loading the background"))
        if loaded is None:
            return

        serial = loaded.serial
        other_device = bool(serial and self.device_serial and serial != self.device_serial)
        self._use_background(
            Background(loaded.energies, loaded.counts, loaded.live_time_s,
                       serial=serial or self.device_serial or None, measured_at=loaded.measured_at,
                       source=os.path.basename(path)),
            store=not other_device,
        )
        if other_device:
            QMessageBox.warning(
                self, tr("Background from another device"),
                tr("This background was measured with another Radiacode. It will be used now, but not saved. It is "
                   "best to measure the background with the connected device."),
            )
        elif self.background.live_time_s is None:
            QMessageBox.information(
                self, tr("Background loaded"),
                tr("The file does not say how long the measurement took. Set the x factor by hand: sample time divided "
                   "by background time."),
            )

    def forget_background(self):
        bg = self.background
        if bg is None:
            return
        if self.background_saved:
            answer = QMessageBox.question(
                self, tr("Remove background"), tr("Remove this background and delete the one saved for this Radiacode?"),
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            try:
                delete_background(bg.serial)
            except OSError as e:
                QMessageBox.warning(self, tr("Remove background"), tr("Could not delete the saved background: {e}", e=e))
                return
        self._use_background(None)

    # --- "Measure background" assistant ---
    def measure_background(self):
        if self.worker is None or not self.device_serial:
            QMessageBox.information(self, tr("Measure background"), tr("Connect the Radiacode over USB first."))
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Measure background"))
        dlg.setMinimumWidth(460)
        layout = QVBoxLayout(dlg)
        layout.setSpacing(12)
        text = QLabel(
            tr("1. Leave the Radiacode in the place where you measure samples.<br>2. Move any source at least 2 metres "
               "away.<br>3. Choose the time. Several hours are recommended: the longer, the less "
               "noise.<br><br><b>Starting erases the spectrum accumulated in the Radiacode.</b>")
        )
        text.setWordWrap(True)
        layout.addWidget(text)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Measurement time")))
        row.addStretch()
        hours = QDoubleSpinBox()
        hours.setRange(0.5, 72.0)
        hours.setSingleStep(0.5)
        hours.setDecimals(1)
        hours.setValue(8.0)
        hours.setSuffix(tr(" hours"))
        hours.setFixedWidth(140)
        row.addWidget(hours)
        layout.addLayout(row)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("Erase and start"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        # The device may have been disconnected while the dialog was open
        if dlg.exec() == QDialog.DialogCode.Accepted and self.worker is not None and self.device_serial:
            self._start_bg_run(hours.value() * 3600.0)

    def _start_bg_run(self, target_s):
        self.bg_run = {"target_s": float(target_s), "started": False}
        self.worker.request_reset()
        self._update_bg_strip()
        self._show_function(self.main_page)   # where its progress is, and the button to cancel it

    def _on_reset_done(self):
        if self.bg_run is not None:
            self.bg_run["started"] = True
        if self.timed_run is not None:
            self.timed_run["started"] = True
        self._update_bg_strip()

    def _finish_bg_run(self):
        """Store what has been measured so far as the background."""
        if self.bg_run is None:
            return
        if not self.bg_run["started"] or (self.last_duration_s or 0) < MIN_BACKGROUND_S:
            QMessageBox.information(
                self, tr("Measure background"),
                tr("At least {n} minutes are needed for the background to be useful.", n=MIN_BACKGROUND_S // 60),
            )
            return
        self.bg_run = None
        self._use_background(Background(
            self.device_energies.copy(), self.last_counts.copy(), self.last_duration_s,
            serial=self.device_serial, measured_at=time.time(), source=SOURCE_ASSISTANT,
        ))
        self.lbl_bg_info.setText(
            self.lbl_bg_info.text() + tr("<br><b>Background ready.</b> Press Clear before measuring a sample.")
        )

    def _cancel_bg_run(self):
        self._end_bg_run()
        self.refresh_display(force_peaks=True)

    def _end_bg_run(self):
        interrupted, self.bg_run = self.bg_run is not None, None
        self._update_bg_strip()
        if interrupted:
            self.lbl_bg_info.setText(
                self.lbl_bg_info.text() + tr("<br>Background measurement interrupted. The Radiacode keeps "
                                             "accumulating: if you do not clear it or bring sources near, you can "
                                             "press <b>Use current</b> later.")
            )

    def _update_bg_strip(self):
        """Describe the active background, or the measurement in progress, and suggest the next step."""
        bg, run = self.background, self.bg_run
        state = ""
        if run is not None:
            done = (self.last_duration_s or 0.0) if run["started"] else 0.0
            state = "busy"
            text = tr(
                "<b>Measuring the background:</b> {done} of {target}. Keep all sources away.",
                done=_format_duration(done) if done else "0:00:00", target=_format_duration(run["target_s"]),
            )
        elif bg is None:
            state = "warn"
            text = (
                tr("<b>No background.</b> Measure your own for a few hours, in the place where you use the Radiacode "
                   "and with any source at least 2 metres away.")
            )
        else:
            parts = [
                tr("measured on {date:%Y-%m-%d}", date=datetime.fromtimestamp(bg.measured_at)) if bg.measured_at else tr("unknown date"),
                tr("duration {time}", time=_format_duration(bg.live_time_s)) if bg.live_time_s else tr("unknown duration"),
                tr("{n} counts", n=number(int(np.sum(bg.counts)))),
            ]
            if bg.source == SOURCE_SIMULATION:
                parts.append(tr("Simulation"))
            elif bg.source not in (SOURCE_ASSISTANT, SOURCE_CURRENT, ""):
                parts.append(html.escape(bg.source))
            parts.append(tr("saved for this device") if self.background_saved else tr("this session only"))
            text = tr("<b>Active background:</b> ") + " · ".join(parts)
            warnings = []
            if bg.is_old() and not self.background_embedded:  # an old spectrum goes with an old background
                warnings.append(tr("It is more than {n} days old: it is best to measure it again.", n=MAX_AGE_DAYS))
            if self.device_serial and self.device_energies is not None and not bg.same_calibration(self.device_energies):
                warnings.append(tr("The calibration of the Radiacode has changed since then: it is best to measure it "
                                   "again."))
            if warnings:
                state = "warn"
                text += "<br>" + " ".join(warnings)
        self.lbl_bg_info.setText(text)
        for btn in (self.btn_finish_bg, self.btn_cancel_bg):
            btn.setVisible(run is not None)
        self.btn_measure_bg.setVisible(run is None and state == "warn")  # otherwise, in the side bar
        self.btn_forget_bg.setVisible(run is None and bg is not None)
        for btn in (self.btn_set_bg, self.btn_load_bg, self.btn_open, self.btn_timed, self.btn_open_rcspg):
            btn.setEnabled(run is None)
        for btn in (self.btn_side_measure_bg, self.btn_measure_bg):
            btn.setEnabled(run is None and self.timed_run is None)
        if self.worker is not None:
            self.btn_reset.setEnabled(run is None)
        if self.bg_strip.property("state") != state:
            self.bg_strip.setProperty("state", state)
            self.bg_strip.style().unpolish(self.bg_strip)
            self.bg_strip.style().polish(self.bg_strip)

    def save_spectrum(self):
        """As .xml, .n42 or .spe, with the raw counts, or as .csv, with what is on screen."""
        title = tr("Save spectrum")
        if self.last_energies is None or self.last_counts is None:
            QMessageBox.information(self, title, tr("There is no spectrum to save."))
            return
        spectrum = self._current_spectrum()  # the measurement goes on while the dialog is open
        on_screen = self._get_effective_counts()
        path, chosen = QFileDialog.getSaveFileName(
            self, title, re.sub(r'[\\/:*?"<>|]', "_", spectrum.name),
            ";;".join((tr("Radiacode spectrum") + " (*.xml)", "ANSI N42.42 (*.n42)", "IAEA SPE (*.spe)", tr("Table") + " (*.csv)")),
        )
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        writers = {".xml": write_xml, ".n42": write_n42, ".spe": write_spe, ".csv": None}
        if ext not in writers:
            ext = next((e for e in writers if f"*{e}" in chosen), ".xml")
            path += ext
        try:
            if writers[ext]:
                writers[ext](path, spectrum)
                return
            with open(path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([tr("channel"), tr("energy_keV"), tr("counts")])
                for ch, (e, c) in enumerate(zip(spectrum.energies, on_screen)):
                    writer.writerow([ch, f"{e:.2f}", f"{c:.2f}"])
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, tr("Error saving the spectrum"), str(e))

    def _current_spectrum(self):
        """The spectrum on screen and its background, with the calibration in use."""
        serial, simulated = self.spectrum_origin
        when = f"{datetime.fromtimestamp(self.measured_at):%Y-%m-%d_%H-%M-%S}" if self.measured_at else ""
        spectrum = Spectrum(
            self.last_energies, self.last_counts, self.last_duration_s,
            self.opened_file or ("GammaNet_simulation_" if simulated else "GammaNet_") + when,
            serial or None, self.measured_at,
        )
        bg = self.background
        if bg is not None and self.bg_run is None:
            name = bg.source if bg.source not in (SOURCE_ASSISTANT, SOURCE_CURRENT, SOURCE_SIMULATION, "") else "Background"
            spectrum.background = Spectrum(self._background_energies(), bg.counts, bg.live_time_s, name, bg.serial, bg.measured_at)
        return spectrum

    def share_spectrum(self):
        """Save the spectrum for the form and open it. Nothing is sent from here."""
        title = tr("Share a spectrum")
        if self.last_counts is None or self.device_energies is None:
            QMessageBox.information(self, title, tr("There is no spectrum to share."))
            return
        if self.spectrum_origin[1]:
            QMessageBox.information(self, title, tr("This spectrum is simulated. Only real measurements are useful."))
            return
        box = QMessageBox(QMessageBox.Icon.Information, title, tr(
            "GammaNet will save a file and open a form in the browser. You attach the file there and say what you "
            "measured. Nothing is sent until you submit the form.\n\n"
            "The file has the spectrum, the calibration, the measurement time, the detector model and your background if "
            "you have one. "
            "It does not have the serial number or the date."), QMessageBox.StandardButton.Cancel, self)
        btn_save = box.addButton(tr("Save and open the form"), QMessageBox.ButtonRole.AcceptRole)
        box.button(QMessageBox.StandardButton.Cancel).setText(tr("Cancel"))
        # The measurement goes on while the dialogs are open: what is saved is the spectrum of this moment
        data = shared_spectrum(self.device_energies, self.last_counts, self.last_duration_s, self.background,
                               None if self.opened_file else self.custom_cal_coeffs, APP_VERSION, self.spectrum_origin[0])
        box.exec()
        if box.clickedButton() is not btn_save:
            return
        path, _ = QFileDialog.getSaveFileName(self, title, "gammanet_spectrum.json", "JSON (*.json)")
        if not path:
            return
        try:
            save_shared_spectrum(path, data)
        except OSError as e:
            QMessageBox.critical(self, tr("Error exporting"), str(e))
            return
        open_page(SPECTRUM_URL, self)

    def toggle_log_scale(self, checked):
        is_log = bool(checked)
        self.slider_log_mult.setEnabled(is_log)
        self.plot_widget.setLogMode(x=False, y=is_log)
        # In log scale the fill starts at 10^-1, the lowest value drawn
        self.curve.setFillLevel(-1 if is_log else 0)
        self.bg_curve.setFillLevel(-1 if is_log else 0)
        self.refresh_display(force_peaks=True)

    def on_log_mult_changed(self, value):
        self.lbl_log_mult_val.setText(f"x{value}")
        self.refresh_display(force_peaks=True)

    def on_smooth_changed(self, value):
        self.lbl_smooth_val.setText(f"x{value}")
        self.refresh_display(force_peaks=False)

    def recenter_plot(self):
        vb = self.plot_widget.getPlotItem().getViewBox()
        vb.autoRange()
        vb.enableAutoRange(axis="xy", enable=True)

    def handle_error(self, msg):
        self._end_timed_run(finished=False)
        self.stop_acquisition()
        QMessageBox.critical(self, tr("Error"), msg)

    def _offer_usb_driver(self, detail):
        """Install the WinUSB driver for the Radiacode, after asking, and connect again."""
        self.stop_acquisition()
        answer = QMessageBox.question(
            self, tr("USB driver"),
            tr("Windows found the Radiacode, but GammaNet cannot open it: it needs the WinUSB driver.\n\n"
               "Install it now? GammaNet installs it as Zadig does, and Windows will ask for administrator "
               "permission. The driver changes for every program on this computer: the official Radiacode app may "
               "stop seeing it over USB (Bluetooth keeps working) until you roll the driver back in Device "
               "Manager."),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if answer != QMessageBox.Yes:
            QMessageBox.information(self, tr("USB driver"), usb_error_text(NotImplementedError(detail)))
            return
        self._set_status("● Installing the USB driver…", "busy")
        self.btn_connect.setEnabled(False)
        self.btn_sim.setEnabled(False)
        self._driver_install = UsbDriverInstall()
        self._driver_install.done.connect(lambda code: self._on_usb_driver_installed(code, detail))
        self._driver_install.start()

    def _on_usb_driver_installed(self, code, detail):
        from gammanet import usb_driver
        self._driver_install.wait()  # it has just emitted its result
        self._driver_install = None
        self.btn_connect.setEnabled(True)
        self.btn_sim.setEnabled(True)
        if code == usb_driver.OK:
            self.start_acquisition(simulate=False)
            return
        self._set_status("● Stopped")
        if code is None:
            return  # the user refused the administrator prompt
        problem = tr("The driver could not be installed (error {code}). What happened is in {log}.",
                     code=code, log=usb_driver.LOG)
        QMessageBox.warning(self, tr("USB driver"),
                            problem + "\n\n" + usb_error_text(NotImplementedError(detail)))

    def _clear_peak_labels(self):
        for lbl in self.peak_labels:
            self.plot_widget.removeItem(lbl)
        self.peak_labels.clear()
        for line in self.peak_lines:
            self.plot_widget.removeItem(line)
        self.peak_lines.clear()
        for item in self.peak_fills:
            self.plot_widget.removeItem(item)
        self.peak_fills.clear()

    @staticmethod
    def _place_label(label, energy, y, at_once=False):
        """
        Over the peak. It goes up with it at once, and down little by little, so that the noise does not shake it.
        `at_once`: down too. For what is not a reading, such as another scale: with a saved spectrum no reading would come.
        """
        before = label.pos()
        if not at_once and label.isVisible() and y < before.y() and abs(before.x() - energy) < 0.5 * fwhm_kev(energy):
            y += 0.5 * (before.y() - y)
        label.setPos(energy, y)

    def _follow_spectrum(self, energies, shown, display_counts, weight, is_log):
        """Move what marks the peaks to the new height of the spectrum. They are only searched once every few readings."""
        peaks, filled, channels = self._drawn_peaks
        if len(energies) != channels:
            return
        heights = np.log10(display_counts) if is_log else display_counts
        data = self.peak_scatter.data
        self.peak_scatter.setData(energies[peaks], heights[peaks], brush=list(data["brush"]), pen=list(data["pen"]), size=data["size"].copy())
        for label in self.peak_labels:
            self._place_label(label, float(energies[label.channel]), float(heights[label.channel]))
        for fill, area in zip(self.peak_fills, filled):
            x, top, base = self._area_edges(energies, shown, area, weight, is_log)
            fill.curves[0].setData(x, top)
            fill.curves[1].setData(x, base)
        self._declutter_labels()
        self.plot_tips.update()

    def _fade_labels(self):
        """The labels that have just been given a place appear little by little."""
        rising = [label for label in self.peak_labels if label.opacity() < 1.0]
        for label in rising:
            label.setOpacity(min(1.0, label.opacity() + 0.25))
        if not rising:
            self._label_fade.stop()

    @staticmethod
    def _area_edges(energies, shown, area, weight, is_log):
        region = slice(area.first, area.last + 1)
        top, base = shown[region], area.base * weight[region]
        if is_log:
            top, base = np.log10(np.maximum(top, 0.1)), np.log10(np.maximum(base, 0.1))
        return energies[region], np.maximum(top, base), base

    def _mark_area(self, energies, shown, area, weight, is_log, color):
        """Fill the counts of the net area: between the spectrum, as it is `shown`, and the line under the peak."""
        x, top, base = self._area_edges(energies, shown, area, weight, is_log)
        fill = pg.FillBetweenItem(pg.PlotCurveItem(x, top), pg.PlotCurveItem(x, base),
                                  brush=pg.mkBrush(self._alpha(color, 80)))
        fill.setZValue(1)
        self.plot_widget.addItem(fill, ignoreBounds=True)
        self.peak_fills.append(fill)

    def _background_energies(self):
        """With the same device calibration, the custom one is valid for the background too."""
        bg = self.background
        return self._apply_custom_calibration(bg.energies) if bg.same_calibration(self.device_energies) else bg.energies

    def _get_scaled_background(self):
        """
        Return the background aligned in energy and scaled, or None if there is no background.
        The factor applied stays in the scale box. While a new background is being measured the old one is not used.
        """
        if self.background is None or self.last_counts is None or self.bg_run is not None:
            return None
        bg_aligned = rebin(self.last_energies, self._background_energies(), self.background.counts)

        if self.chk_auto_scale.isChecked():
            auto_s = self._compute_auto_bg_scale()
            if auto_s is not None:
                scale = auto_s
                self.spin_bg_scale.blockSignals(True)
                self.spin_bg_scale.setValue(scale)
                self.spin_bg_scale.blockSignals(False)
            else:
                scale = float(self.spin_bg_scale.value())
        else:
            scale = float(self.spin_bg_scale.value())

        return bg_aligned * scale

    def _get_effective_counts(self):
        if self.last_counts is None:
            return None
        if self.chk_sub_bg.isChecked() and self.background is not None:
            scaled_bg = self._get_scaled_background()
            if scaled_bg is not None:
                return np.clip(self.last_counts - scaled_bg, 0.0, None)
        return self.last_counts

    def update_metrics(self, cpm, dose_usv_h):
        self._last_cpm, self._last_dose = cpm, dose_usv_h
        self._show_rate()

    def _show_rate(self):
        self.lbl_dose_value.setText("-- µSv/h" if self._last_dose is None else f"{number(self._last_dose, 3)} µSv/h")
        if self._last_cpm is None:
            self.lbl_cpm_value.setText("--")
            return
        if self.settings["rate_unit"] == "cps":
            self.lbl_cpm_value.setText(number(self._last_cpm / 60.0, 1))
        else:
            self.lbl_cpm_value.setText(number(self._last_cpm))

    def on_new_spectrum(self, energies, counts, duration_s=0.0):
        if self.opened_file:
            self._close_file()
        new_calibration = self.device_energies is None or not np.array_equal(energies, self.device_energies)
        self.device_energies = energies
        if self.worker is not None:  # the last reading may arrive after stopping: it is still from the same device
            self.spectrum_origin = (self.device_serial, self.worker.simulate)
        self.last_energies = self._apply_custom_calibration(energies)
        self.last_counts = counts
        self.last_duration_s = duration_s if duration_s > 0 else None
        self.measured_at = time.time()
        self.lbl_total_value.setText(number(int(np.sum(counts))))
        self.lbl_time_value.setText(_format_duration(self.last_duration_s))
        self.plot_stack.setCurrentWidget(self.plot_widget)
        if self.bg_run is not None:
            if self.bg_run["started"] and (self.last_duration_s or 0.0) >= self.bg_run["target_s"]:
                self._finish_bg_run()
            else:
                self._update_bg_strip()
        elif new_calibration:
            self._update_bg_strip()
        self.refresh_display()
        seconds = duration_s if duration_s > 0 else time.monotonic()
        if self.recorder.add(energies, counts, seconds, self.measured_at, self.device_serial):
            self._show_recording()
        self._check_timed_run()

    def refresh_display(self, force_peaks=False):
        if self.last_energies is None or self.last_counts is None:
            return

        # Trim the last 4 channels (overflow) when drawing and analysing
        if len(self.last_energies) > 10:
            energies = self.last_energies[:-4]
            raw_bg = self._get_scaled_background()
            scaled_bg = raw_bg[:-4] if raw_bg is not None else None
            raw_counts = self.last_counts[:-4]
            counts = self._get_effective_counts()[:-4]
        else:
            energies = self.last_energies
            scaled_bg = self._get_scaled_background()
            raw_counts = self.last_counts
            counts = self._get_effective_counts()
        is_log = self.chk_log.isChecked()
        log_mult = self.slider_log_mult.value() if is_log else 1

        if is_log and log_mult > 1:
            weight = np.power(1.0 + (log_mult - 1) * (np.clip(energies, 0, None) / 500.0), 0.75 * (log_mult - 1))
            vis_counts = counts * weight
            vis_bg = (scaled_bg * weight) if scaled_bg is not None else None
        else:
            weight = np.ones(len(energies))
            vis_counts = counts
            vis_bg = scaled_bg

        display_counts = np.clip(vis_counts, 0.1, None) if is_log else vis_counts
        smooth_level = self.slider_smooth.value()
        sigma_map = {2: 1.0, 3: 2.0, 4: 3.5, 5: 5.5}

        if self.comparison is not None:
            compared = self._get_scaled_comparison()[:len(energies)]
            if log_mult > 1:
                compared = compared * weight
            if smooth_level > 1:
                compared = gaussian_filter1d(compared, sigma=sigma_map[smooth_level], mode="nearest")
            self.compare_curve.setData(energies, np.clip(compared, 0.1, None) if is_log else compared)
        else:
            self.compare_curve.setData([], [])

        if self.chk_show_bg.isChecked() and vis_bg is not None:
            if smooth_level > 1:
                bg_for_plot = gaussian_filter1d(vis_bg, sigma=sigma_map[smooth_level], mode="nearest")
            else:
                bg_for_plot = vis_bg
            bg_display = np.clip(bg_for_plot, 0.1, None) if is_log else bg_for_plot
            self.bg_curve.setData(energies, bg_display)
            self.bg_curve.show()
            self._update_legend(show_bg=True)
        else:
            self.bg_curve.setData([], [])
            self.bg_curve.hide()
            self._update_legend(show_bg=False)

        if smooth_level == 1:
            self.curve.setBrush(pg.mkBrush(self._alpha(theme.C_ACCENT, 45)))
            if len(energies) > 1:
                de = np.diff(energies)
                edges = np.concatenate(([energies[0] - de[0] / 2], energies[:-1] + de / 2, [energies[-1] + de[-1] / 2]))
                self.curve.setData(edges, display_counts, stepMode="center")
            else:
                self.curve.setData(energies, display_counts, stepMode=None)
        else:
            smooth_counts = gaussian_filter1d(vis_counts, sigma=sigma_map[smooth_level], mode="nearest")
            smooth_display = np.clip(smooth_counts, 0.1, None) if is_log else smooth_counts
            self.curve.setBrush(pg.mkBrush(self._alpha(theme.C_ACCENT, 45)))
            self.curve.setData(energies, smooth_display, stepMode=None)
        shown = display_counts if smooth_level == 1 else smooth_display

        top = max(float(np.max(display_counts)), 1.0)
        top_y = np.log10(top) + 0.6 if is_log else top * 1.14
        self.headroom.setData([float(energies[len(energies) // 2])], [top_y])

        self._frame_count += 1
        if not force_peaks and (self._frame_count % 3 != 0) and self.peak_labels:
            self._follow_spectrum(energies, shown, display_counts, weight, is_log)
            return

        old_labels, self.peak_labels = self.peak_labels, []
        self._clear_peak_labels()

        total_counts = float(np.sum(raw_counts))
        if total_counts < MIN_COUNTS:  # until then, everything would be mostly noise
            for label in old_labels:
                self.plot_widget.removeItem(label)
            self.peak_scatter.setData([], [])
            self.table.setRowCount(0)
            self.cand_table.setRowCount(0)
            self.ai_table.setRowCount(0)
            self._show_verdict(judge([], [], total_counts))
            self._peak_context, self._peaks, self._explained, self._marked = ({}, None), [], [], None
            self._update_analysis_page()
            return

        bg_scale = float(self.spin_bg_scale.value())
        subtracted = scaled_bg is not None and self.chk_sub_bg.isChecked()
        peaks, net_peak_c, areas = significant_peaks(
            energies, raw_counts, min_snr=self.settings["min_snr"],
            scaled_bg=scaled_bg if subtracted else None, bg_scale=bg_scale,
        )

        raw_peak_e = energies[peaks]
        candidates = score_isotopes(raw_peak_e, net_peak_c) if len(peaks) else []
        predictions = self._predict(energies, raw_counts, scaled_bg)  # it receives the raw spectrum, and the background apart
        excess = total_counts / max(float(np.sum(scaled_bg)), 1.0) - 1.0 if scaled_bg is not None else None
        beta = scaled_bg is not None and beta_excess(energies, raw_counts, scaled_bg, bg_scale) is not None
        verdict = judge(predictions, candidates, total_counts, excess, beta)
        supported = supported_isotopes(verdict)
        candidate_scores = label_scores(candidates, supported)

        matched_iso_names = {iso for iso, confidence in candidate_scores.items() if confidence >= 20}
        chain_evidence = {}
        for chain_name, daughters in DECAY_CHAIN_MAP.items():
            hits = [d for d in daughters if d in matched_iso_names]
            if hits:
                chain_evidence[chain_name] = ", ".join(hits)

        self._sure = [label for label, pct, _ in predictions if pct >= SURE_PCT]
        self.ai_table.setRowCount(len(predictions[:5]))
        for r, (label, pct, _) in enumerate(predictions[:5]):
            evidence = chain_evidence.get(label) or (tr("peak") if label in matched_iso_names else "-")
            self._set_cell(self.ai_table, r, 0, label_name(label))
            self.ai_table.item(r, 0).setData(self.KEY_ROLE, label)
            self._set_cell(self.ai_table, r, 1, f"{number(pct, 1)}%", percent=pct)
            self._set_cell(self.ai_table, r, 2, evidence)

        self._show_verdict(verdict, excess)
        self._peak_context = (candidate_scores, supported)

        matches = [identify_peak(e, candidate_scores=candidate_scores, supported=supported) for e in raw_peak_e]
        explained, matches = self._explain(raw_peak_e, net_peak_c, matches, supported)
        self._peaks = [(float(e), float(net), label_name(match[0]) if match else phenomena.name(what) if what else "")
                       for e, net, match, what in zip(raw_peak_e, net_peak_c, matches, explained)]
        top_candidates = shown_candidates(candidates, matches, supported)[:5]
        self.cand_table.setRowCount(len(top_candidates))
        for r, cand in enumerate(top_candidates):
            iso_name = cand["isotope"]
            parent = DAUGHTER_TO_CHAIN.get(iso_name)
            display_name = f"{label_name(iso_name)} ({label_name(parent)})" if parent else label_name(iso_name)
            self._set_cell(self.cand_table, r, 0, display_name)
            self.cand_table.item(r, 0).setData(self.KEY_ROLE, iso_name)
            self._set_cell(self.cand_table, r, 1, f'{cand["confidence"]:.0f}%', percent=cand["confidence"])
            self._set_cell(self.cand_table, r, 2, f'{len(cand["matched_lines"])}/{cand["total_lines"]}')

        # Only shown: they do not count for the result
        small = small_peaks(energies[:-4], raw_counts[:-4], peaks, self.settings["min_snr"],
                            scaled_bg[:-4] if subtracted else None, bg_scale)
        if len(small):
            rows = dict(zip(peaks.tolist(), zip(net_peak_c, areas, matches)))
            peaks = np.sort(np.concatenate((peaks, small)))
            raw_peak_e = energies[peaks]
            scores = label_scores(score_isotopes(raw_peak_e), supported)
            all_areas = peak_areas(energies, raw_counts, peaks, scaled_bg if subtracted else None, bg_scale)
            net_peak_c, areas, matches = zip(*(
                rows.get(p) or (0.0, area, identify_peak(energies[p], candidate_scores=scores, supported=supported))
                for p, area in zip(peaks.tolist(), all_areas)))
            explained, matches = self._explain(raw_peak_e, net_peak_c, matches, supported)
        self._explained = [(float(e), what) for e, what in zip(raw_peak_e, explained) if what]
        peak_e = energies[peaks]
        peak_c = np.log10(display_counts[peaks]) if is_log else display_counts[peaks]

        chosen = self._chosen_isotopes()
        of_chosen = [identify_peak(e, candidate_scores=candidate_scores, supported=chosen) if chosen else None for e in raw_peak_e]
        marked = [m is not None and m[0] in chosen for m in of_chosen]
        self._expected = nuclides.expected_lines(chosen, float(energies[-1]), [
            e for peak, m, is_marked in zip(raw_peak_e, of_chosen, marked) if is_marked for e in (float(peak), m[1])])
        if self._marked is not None:
            self._marked = (self._marked[0], sum(marked))
        self._update_legend(show_bg=self.bg_curve.isVisible())

        new_labels = []  # (marked, identified, net counts, label)
        filled = []      # areas that are coloured
        peak_brushes = []
        self.table.clearSpans()
        self.table.setRowCount(len(peaks))
        for row, idx in enumerate(peaks):
            e_val = energies[idx]
            c_val = int(counts[idx])
            y_pos = np.log10(display_counts[idx]) if is_log else display_counts[idx]
            match, what = matches[row], explained[row]
            color = theme.C_MARK if marked[row] else theme.C_PEAK

            self._set_cell(self.table, row, 0, number(e_val, 1))
            self._set_cell(self.table, row, 1, number(c_val))
            area = areas[row]
            self._set_cell(self.table, row, 2, f"{number(area.area)} ± {max(area.percent, 1):.0f}%" if area else "-")
            self.table.item(row, 2).setToolTip(
                tr("Counts of the peak above the line under it, with their statistical error (1 sigma).")
                if area else tr("The peak does not stand out enough to measure its area."))
            if area and self.settings["show_peak_areas"]:
                self._mark_area(energies, shown, area, weight, is_log, color)
                filled.append(area)
            if match:
                iso, line_e, _, diff = match
                iso = label_name(iso)
                self._set_cell(self.table, row, 3, f"{iso} ({line_e:.0f})")
                self._set_cell(self.table, row, 4, f"±{number(diff, 1 if diff < 9.95 else 0)}")
                tag_html = f'<b>{iso}</b><br><span style="color:{theme.C_TEXT_DIM}">{e_val:.0f} keV</span>'
            else:
                self._set_cell(self.table, row, 3, phenomena.name(what) if what else tr("Unknown"))
                self._set_cell(self.table, row, 4, "-")
                tag_html = f'<span style="color:{theme.C_TEXT_DIM}">{e_val:.0f} keV</span>'
                if what:
                    self.table.setSpan(row, 3, 1, 2)    # some names do not fit in one column
                    short = "Compton" if what.kind == phenomena.COMPTON else phenomena.name(what)   # the line itself is close
                    tag_html = f"{short}<br>{tag_html}"
            if marked[row]:   # in the plot, the line of the chosen source, which may be at the same place as that of another
                iso, line_e = label_name(of_chosen[row][0]), of_chosen[row][1]
                tag_html = f'<b>{iso}</b><br><span style="color:{theme.C_TEXT_DIM}">{e_val:.0f} keV</span>'
            peak_brushes.append(pg.mkBrush(color if match or what or marked[row] else theme.C_SURFACE))

            # The label of the last time, if there is one: a new one in each reading would flicker
            text_item = min(old_labels, key=lambda label: abs(label.pos().x() - e_val), default=None)
            if text_item is not None and abs(text_item.pos().x() - e_val) < 0.5 * fwhm_kev(e_val):
                old_labels.remove(text_item)
            else:
                text_item = pg.TextItem(anchor=(0.5, 1.25))
                text_item.html = ""
                text_item.hide()    # until it has a place
                text_item.setZValue(2.5)
                self.plot_widget.addItem(text_item, ignoreBounds=True)
            text_item.fill = pg.mkBrush(self._alpha(theme.C_SURFACE, 215))
            tag_html = f'<div style="text-align:center; color:{color if marked[row] else theme.C_TEXT}">{tag_html}</div>'
            if text_item.html != tag_html:
                text_item.setHtml(tag_html)
                text_item.html = tag_html
            about = what or phenomena.of_line(match)
            tip = self._phenomenon_tip(about) if about and not marked[row] else ""
            text_item.tip = tip     # see PlotTips
            if tip:
                self.table.item(row, 3).setToolTip(tip)
            text_item.setFont(self._label_font)
            text_item.channel = int(idx)
            self._place_label(text_item, e_val, y_pos, at_once=force_peaks)
            new_labels.append((marked[row], match is not None, net_peak_c[row], text_item))

            if match and self.settings["show_ref_lines"]:
                ref_line = pg.InfiniteLine(
                    pos=line_e,
                    angle=90,
                    movable=False,
                    pen=pg.mkPen(color=self._alpha(color, 90), width=1),
                )
                self.plot_widget.addItem(ref_line)
                self.peak_lines.append(ref_line)

        # The name goes along the line, at two heights in turn: there may be many, close together. In linear scale
        # they go higher, because almost all the labels of the peaks are at the bottom
        heights = (0.03, 0.30) if is_log else (0.50, 0.76)
        for i, (iso, line_e, _) in enumerate(sorted(self._expected, key=lambda line: line[1])):
            line = pg.InfiniteLine(pos=line_e, angle=90, movable=False, label=f"{label_name(iso)} · {line_e:.0f} keV",
                                   labelOpts={"position": heights[i % 2], "color": theme.C_MARK, "rotateAxis": (1, 0), "anchors": [(0, 0.5), (0, 0.5)],
                                              "fill": pg.mkBrush(self._alpha(theme.C_SURFACE, 215))},
                                   pen=pg.mkPen(color=self._alpha(theme.C_MARK, 230), width=1, style=Qt.PenStyle.DashLine))
            line.label.setFont(self._label_font)
            self.plot_widget.addItem(line)
            self.peak_lines.append(line)

        self.peak_scatter.setData(
            peak_e, peak_c, brush=peak_brushes,
            pen=[pg.mkPen(theme.C_MARK if m else theme.C_PEAK, width=1.5) for m in marked], size=[13 if m else 9 for m in marked],
        )
        for label in old_labels:
            self.plot_widget.removeItem(label)
        self._drawn_peaks = (peaks, filled, len(energies))
        # One that is already shown keeps its place unless the other is clearly higher: otherwise, two that are close and
        # alike would take turns
        new_labels.sort(key=lambda item: (*item[:2], item[2] * (1.5 if item[3].isVisible() else 1.0)), reverse=True)
        self.peak_labels = [item[3] for item in new_labels]
        self._declutter_labels()
        self.plot_tips.update()
        self._update_analysis_page()

    def _explain(self, energies, heights, matches, supported):
        """The phenomenon of each peak, or None, and `matches` without the names that it replaces."""
        found = phenomena.explain(energies, heights, matches, supported, self.spectrum_origin[0])
        return found, [None if what else match for what, match in zip(found, matches)]

    @staticmethod
    def _phenomenon_tip(what):
        title = f"<b>{phenomena.name(what)}</b><br>" if what.kind in phenomena.MISTAKEN else ""
        return f"<p>{title}{phenomena.describe(what)}</p>"    # as a paragraph, it is split into lines

    # --- Regions of interest, composition and activity ---
    def _update_analysis_page(self):
        """Give the spectrum on screen to the page of analysis that is in use, if there is one."""
        if self.current_function is self.main_page:
            return
        if self.current_function is self.summary_page:
            self._update_summary()
        elif self.current_function is self.regions_page:
            self._update_regions()
        elif self.current_function is self.dose_page:   # with the becquerels of the page of the activity
            self.activity_page.show_sample(self._sample())
            self.dose_page.show_activities({source: a.value for source, a in self.activity_page.results.items() if a and a.value})
        elif self.current_function in self.spectrum_pages:
            self.current_function.show_sample(self._sample())

    def _sample(self):
        """The spectrum on screen, or None if there is none."""
        if self.last_counts is None or self.last_energies is None or len(self.last_counts) <= 10:
            return None
        background = self._get_scaled_background()
        return Sample(
            self.last_energies[:-4], self.last_counts[:-4], None if background is None else background[:-4],
            float(self.spin_bg_scale.value()), self.last_duration_s, self.spectrum_origin[0], list(self._identified),
            self.worker is not None, self.measured_at, float(np.sum(self.last_counts[-4:])),
        )

    def _save_table(self, page, title, name):
        """Ask where, and write the .csv of a page."""
        path, _ = QFileDialog.getSaveFileName(
            self, title, f"GammaNet_{datetime.now():%Y-%m-%d_%H-%M-%S}_{name}.csv", tr("Table") + " (*.csv)")
        if path:
            try:
                page.save_csv(path)
            except OSError as e:
                QMessageBox.critical(self, title, str(e))

    def save_activity(self):
        title = tr("Save the activities")
        if self.activity_page.can_save():
            self._save_table(self.activity_page, title, "activity")
        else:
            QMessageBox.information(self, title, tr("There are no activities to save."))

    def save_quality(self):
        title = tr("Save the quality control")
        if self.quality_page.can_save():
            self._save_table(self.quality_page, title, "quality")
        else:
            QMessageBox.information(self, title, tr("There are no measurements to save."))

    # --- Batch analysis ---
    def choose_batch_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("Choose files…"), "",
            tr("Radiacode spectra ({types})", types=" ".join(f"*{ext}" for ext in EXTENSIONS)))
        if paths:
            self.batch_page.add_files(paths)

    def choose_batch_folder(self):
        folder = QFileDialog.getExistingDirectory(self, tr("Choose a folder…"))
        if folder:
            self.batch_page.add_files([folder])
            if not self.batch_page.results and not self.batch_page._queue:
                QMessageBox.information(self, tr("Batch analysis"), tr("There are no spectra in that folder."))

    def save_batch(self):
        title = tr("Save the table")
        if self.batch_page.results:
            self._save_table(self.batch_page, title, "batch")
        else:
            QMessageBox.information(self, title, tr("There are no spectra to save."))

    def _open_from_batch(self, spectrum):
        if self.bg_run is None:
            self._show_spectrum(spectrum)
            self.spectrogram_page.show_spectrogram(spectrum.spectrogram)

    def save_composition(self):
        title = tr("Save the composition")
        if self.composition_page.result is None:
            QMessageBox.information(self, title, tr("There is no composition to save."))
            return
        self._save_table(self.composition_page, title, "composition")

    def _explained_at(self, energy):
        """What explains the peak at an energy without being the line of an isotope (see phenomena.py), or None."""
        return next((what for e, what in self._explained if abs(energy - e) < 0.5 * fwhm_kev(e)), None)

    def _line_at(self, energy):
        """Name of the gamma line at an energy, given what the spectrum has, or an empty text."""
        if what := self._explained_at(energy):
            return phenomena.name(what)
        scores, supported = self._peak_context
        match = identify_peak(energy, candidate_scores=scores, supported=supported)
        return f"{label_name(match[0])} ({match[1]:.0f})" if match else ""

    def save_refined(self):
        title = tr("Save the refined peaks")
        if self.refined_page.can_save():
            self._save_table(self.refined_page, title, "refined")
        else:
            QMessageBox.information(self, title, tr("There are no refined peaks to save."))

    def measure_resolution(self):
        """Measure how wide the peaks of the detector are with the spectrum on screen, and keep it for that detector."""
        sample = self._sample()
        if sample is None or not sample.serial or self.spectrum_origin[1]:
            QMessageBox.information(self, tr("Resolution of the detector"), tr(
                "It needs a spectrum with the serial number of the detector: one measured now, or a .xml of a Radiacode."))
            return
        dialog = ResolutionDialog(self.refined_page.tails, sample, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.measured is None:
            return
        try:
            save_resolution(dialog.measured)
        except OSError as e:
            QMessageBox.critical(self, tr("Resolution of the detector"), str(e))
            return
        self.refined_page.refresh()

    def _update_regions(self):
        if self.last_counts is None or self.last_energies is None or len(self.last_counts) <= 10:
            self.regions_page.show_analysis(None)
            return
        background = self._get_scaled_background() if self.chk_sub_bg.isChecked() else None

        def about(energy):
            what = self._explained_at(energy)
            return self._phenomenon_tip(what) if what else ""

        level = self.lbl_level.isVisibleTo(self.verdict_card)
        self.regions_page.show_analysis(Analysis(
            self.last_energies[:-4], self.last_counts[:-4], None if background is None else background[:-4],
            float(self.spin_bg_scale.value()), self.last_duration_s, self.settings["min_snr"], self._line_at,
            tr("Measuring the background") if self.bg_run is not None else self.lbl_verdict.text(),
            self.lbl_level.text() if level else "", self.lbl_level.property("state") or "" if level else "", about,
        ))

    def save_regions(self):
        title = tr("Save the regions")
        if not any(fit.peaks for fit in self.regions_page.fits):
            QMessageBox.information(self, title, tr("There are no fitted peaks to save."))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, title, f"GammaNet_{datetime.now():%Y-%m-%d_%H-%M-%S}_regions.csv", tr("Table") + " (*.csv)")
        if path:
            try:
                self.regions_page.save_csv(path)
            except OSError as e:
                QMessageBox.critical(self, title, str(e))

    def save_report(self):
        """PDF with what is on the page of the regions."""
        title = tr("PDF report")
        self._update_regions()   # it may be asked for in another page
        if self.regions_page.analysis is None or self.bg_run is not None:
            QMessageBox.information(self, title, tr("There is no spectrum for the report.") if self.bg_run is None else
                                    tr("Wait until the background has been measured."))
            return
        report = self._report()  # the measurement goes on while the dialogs are open
        dialog = ReportDialog(report.title, report.serial, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        report.title = dialog.title.text().strip() or report.title
        report.notes = dialog.notes.toPlainText().strip()
        report.include_fits = dialog.chk_fits.isChecked()
        if not dialog.chk_analysis.isChecked():
            report.composition, report.activities, report.evidence = None, {}, []
        if not dialog.chk_serial.isChecked():
            report.serial = ""
        path, _ = QFileDialog.getSaveFileName(
            self, title, re.sub(r'[\\/:*?"<>|]', "_", report.title) + ".pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            write_report(path, report)
        except OSError as e:
            QMessageBox.critical(self, title, str(e))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _report(self):
        serial, simulated = self.spectrum_origin
        date = lambda when: f"{datetime.fromtimestamp(when):%Y-%m-%d %H:%M}" if when else "–"
        a, total, seconds = self.regions_page.analysis, float(np.sum(self.last_counts)), self.last_duration_s
        background = tr("Not subtracted")
        if a.background is not None:
            measured = " · ".join(text for text in (
                date(self.background.measured_at) if self.background.measured_at else "",
                clock(self.background.live_time_s) if self.background.live_time_s else "") if text)
            background = tr("Subtracted") + (f" ({measured})" if measured else "")
        facts = [
            (tr("Measured"), date(self.measured_at)),
            (tr("Detector"), tr("Simulation") if simulated else detector_model(serial) or "–"),
            (tr("Measurement time"), clock(seconds) if seconds else "–"),
            (tr("Total counts"), number(total)),
            (tr("Mean count rate"), f"{number(total / seconds * 60)} cpm" if seconds else "–"),
            (tr("Background"), background),
            (tr("Calibration"), tr("Of the file") if self.opened_file else
             tr("Of the Radiacode") if self.custom_cal_coeffs is None else tr("With a source, in GammaNet")),
        ]
        name = self.opened_file or (a.title if self._identified else tr("Gamma spectrum"))
        report = Report(a, list(self.regions_page.fits), self.lbl_reasons.text(), facts, serial or "", name)
        # What the other pages of analysis say of the same spectrum
        sample = self._sample()
        for page in (self.composition_page, self.activity_page):
            page.show_sample(sample)
            page.refresh()
        report.composition = self.composition_page.result
        if self.activity_page.results:
            report.activities, report.geometry = dict(self.activity_page.results), self.activity_page.geometry.name
            report.grams = self.activity_page.spin_mass.value()
        for label in self._identified:
            for isotope in nuclides.OF_CLASS.get(label, (label,)):
                lines = nuclides.evidence(isotope, *sample.spectrum()) if isotope in nuclides.LINES else []
                if lines:
                    report.evidence.append((isotope, lines))
        return report

    # --- Verdict ---
    def _show_verdict(self, verdict, excess=None):
        """The answer in words: what there is, how sure it is and why. `excess`: see judge."""
        self._verdict, self._identified = verdict, [f.label for f in verdict.findings]
        self.verdict_card.setVisible(self.bg_run is None)  # while the background is measured there is no sample
        names = lambda findings: ", ".join(label_name(f.label) for f in findings)
        level, reasons = "", []
        radon = tr("{names}: slightly above your background. It may be just a change in the radon of the air.", names=label_name(RADIUM))
        if verdict.state == "few":
            title = tr("Not enough counts yet")
        elif verdict.state == "nothing":
            title = tr("Nothing identified yet") if verdict.missing_counts else tr("No source identified")
            reasons.append(radon if verdict.radon else
                           tr("The neural network does not recognise anything with a probability of {percent}% or more.",
                              percent=f"{SEEN_PCT:.0f}"))
        elif verdict.state == "unknown":
            title = tr("Unknown gamma source")
            reasons.append(tr("The neural network sees a source that is none of those it knows ({percent}%). The energies "
                              "of its peaks can tell you which one it is.", percent=f"{verdict.unknown:.0f}"))
        elif verdict.state == "beta":
            title = tr("Possible pure β emitter")
            if excess is not None:
                reasons.append(tr("{percent}% more counts than your background, without peaks that explain them. Typical of beta "
                                  "emitters such as Sr-90, but it can also be a shielded gamma source.", percent=f"{100 * excess:.0f}"))
            else:
                reasons.append(tr("The neural network recognises the spectrum without peaks of the beta emitters, such as Sr-90 "
                                  "({percent}%), but it can also be a shielded gamma source.", percent=f"{verdict.beta:.0f}"))
        elif verdict.state == "background":
            title = tr("Only natural background")
            reasons.append(radon if verdict.radon else
                           tr("The sample adds nothing to your background that the neural network recognises."))
        else:
            level = verdict.findings[0].level
            main = [f for f in verdict.findings if f.level == level]
            title = " + ".join(label_name(f.label) for f in main)
            reasons.append(tr("Neural network: {names}.", names=", ".join(
                f"{label_name(f.label)} {f.probability:.0f}%" for f in main)))
            confirmed = [f for f in main if f.peaks]
            if confirmed:
                reasons.append(tr("Peaks that support it: {names}.", names=", ".join(
                    dict.fromkeys(label_name(p) for f in confirmed for p in f.peaks))))
            if len(confirmed) < len(main):
                reasons.append(tr("No peak supports {names}.", names=names([f for f in main if not f.peaks])))
            rest = [f for f in verdict.findings if f not in main]
            if rest:
                reasons.append(tr("Less sure: {names}.", names=names(rest)))
            if verdict.unknown:
                reasons.append(tr("There may also be a source that GammaNet does not know."))
            if verdict.radon:
                reasons.append(radon)
            unchecked = [f for f in verdict.findings if f.unchecked]
            if unchecked:
                reasons.append(tr("{names} may come from the natural background: measure yours to find out.",
                                  names=names(unchecked)))
        if verdict.possible:
            reasons.append(tr("Perhaps, but not sure: {names}.", names=", ".join(
                f"{label_name(label)} ({pct:.0f}%)" for label, pct in verdict.possible)))
        if verdict.missing_counts:
            wait = ""
            if self.worker is not None and self._last_cpm:
                wait = f" (≈ {clock(verdict.missing_counts / self._last_cpm * 60)})"
            n = number(int(verdict.missing_counts))
            reasons.append(tr("{n} more counts are needed for a first result{wait}.", n=n, wait=wait)
                           if verdict.state == "few" else
                           tr("{n} more counts are needed for a reliable result{wait}.", n=n, wait=wait))
        unnamed = verdict.state in ("beta", "unknown")  # nothing is identified: it must not look like an isotope
        self.lbl_verdict_title.setText(tr("Excess without gamma peaks") if verdict.state == "beta" else
                                       tr("Unidentified source") if unnamed else tr("Identified isotope(s)"))
        for widget in (self.verdict_card, self.lbl_verdict_title, self.lbl_verdict):
            self._set_state(widget, "beta" if unnamed else "found" if verdict.state == "found" else "")
        self.lbl_verdict.setText(title)
        self.lbl_reasons.setText(" ".join(reasons))
        self.lbl_level.setVisible(bool(level) or unnamed)
        if unnamed:
            self.lbl_level.setText(tr("Isotope not identified"))
            self._set_state(self.lbl_level, "beta")
        if level:
            self.lbl_level.setText({"high": tr("High confidence"), "medium": tr("Medium confidence"),
                                    "low": tr("Low confidence")}[level])
            self._set_state(self.lbl_level, level)

    # --- Scheduled measurement ---
    def schedule_measurement(self):
        title = tr("Scheduled measurement")
        if self.worker is None:
            QMessageBox.information(self, title, tr("Connect the Radiacode over USB first."))
            return
        choice = self._timed_choice
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setMinimumWidth(460)
        layout = QVBoxLayout(dlg)
        layout.setSpacing(12)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Stop at")))
        row.addStretch()
        minutes = QDoubleSpinBox()
        minutes.setRange(0.1, 60 * 24 * 7)
        minutes.setDecimals(1)
        minutes.setValue(choice["minutes"])
        counts = QSpinBox()
        counts.setRange(100, 1_000_000_000)
        counts.setSingleStep(1000)
        counts.setGroupSeparatorShown(True)
        counts.setValue(choice["counts"])
        unit = QComboBox()
        unit.addItems([tr("minutes"), tr("counts")])
        for widget in (minutes, counts, unit):
            widget.setFixedWidth(130)
            row.addWidget(widget)

        def show_unit(index):
            minutes.setVisible(index == 0)
            counts.setVisible(index == 1)
        unit.currentIndexChanged.connect(show_unit)
        unit.setCurrentIndex(choice["unit"])
        show_unit(choice["unit"])
        layout.addLayout(row)
        erase = QCheckBox(tr("Start from zero (erases the spectrum accumulated in the Radiacode)"))
        erase.setChecked(choice["erase"])
        layout.addWidget(erase)
        note = QLabel()
        note.setObjectName("dim")
        note.setWordWrap(True)
        save = QCheckBox(tr("Save the spectrum when it finishes, in:"))
        save.setChecked(choice["save"])
        layout.addWidget(save)
        row = QHBoxLayout()
        folder = QLabel(choice["folder"])
        folder.setObjectName("dim")
        folder.setTextFormat(Qt.TextFormat.PlainText)
        folder.setWordWrap(True)
        change = QPushButton(tr("Change…"))

        def choose():
            path = QFileDialog.getExistingDirectory(dlg, title, folder.text())
            if path:
                folder.setText(os.path.normpath(path))
        change.clicked.connect(choose)
        save.toggled.connect(change.setEnabled)
        change.setEnabled(save.isChecked())
        row.addWidget(folder, stretch=1)
        row.addWidget(change)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("Start"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(note)
        layout.addWidget(buttons)

        def check():
            """What is already measured counts too, unless it starts from zero: it could end at once."""
            seconds, total = self._measured()
            reached = seconds >= minutes.value() * 60.0 if unit.currentIndex() == 0 else total >= counts.value()
            by_time = unit.currentIndex() == 0
            target = minutes.value() * 60.0 if by_time else counts.value()
            done = 0.0 if erase.isChecked() else seconds if by_time else total
            lines = [] if erase.isChecked() else [
                tr("What is already measured counts: {time}, {n} counts.", time=_format_duration(seconds),
                   n=number(int(total))) + (" " + tr("Choose more than that.") if reached else "")]
            lines.append(self._finish_time(done, target, by_time))
            note.setText("\n".join(filter(None, lines)))
            buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(erase.isChecked() or not reached)
        for signal in (minutes.valueChanged, counts.valueChanged, unit.currentIndexChanged, erase.toggled):
            signal.connect(check)
        timer = QTimer(dlg)  # the measurement goes on while the dialog is open
        timer.timeout.connect(check)
        timer.start(1000)
        check()
        # The device may have been disconnected while the dialog was open
        if dlg.exec() != QDialog.DialogCode.Accepted or self.worker is None:
            return
        self._timed_choice = {"unit": unit.currentIndex(), "minutes": minutes.value(), "counts": counts.value(),
                              "erase": erase.isChecked(), "save": save.isChecked(), "folder": folder.text()}
        self._start_timed_run()

    def _start_timed_run(self):
        choice = self._timed_choice
        self.timed_run = {
            "seconds": choice["minutes"] * 60.0 if choice["unit"] == 0 else None,
            "counts": choice["counts"] if choice["unit"] == 1 else None,
            "folder": choice["folder"] if choice["save"] else None,
            "started": not choice["erase"],
        }
        if choice["erase"]:
            self.worker.request_reset()  # the old readings that are still to come do not count
        self._update_timed_strip()

    def _measured(self):
        """(seconds, counts) of the spectrum on screen."""
        if self.last_counts is None:
            return 0.0, 0.0
        return self.last_duration_s or 0.0, float(np.sum(self.last_counts))

    def _timed_progress(self):
        """(done, target) of the scheduled measurement, in seconds or in counts."""
        run = self.timed_run
        seconds, counts = self._measured() if run["started"] else (0.0, 0.0)
        done = seconds if run["seconds"] else counts
        return done, run["seconds"] or run["counts"]

    def _finish_time(self, done, target, by_time):
        """When it will end, by the clock of the computer. With counts, if the rate stays as it is now."""
        if done >= target or not (by_time or self._last_cpm):
            return ""
        now = datetime.now()
        try:
            end = now + timedelta(seconds=(target - done) if by_time else (target - done) / self._last_cpm * 60)
        except OverflowError:
            return ""
        end += timedelta(seconds=30)  # to the nearest minute
        return tr("Approximate end: {time}.",
                  time=end.strftime("%H:%M" if end.date() == now.date() else "%Y-%m-%d %H:%M"))

    def _check_timed_run(self):
        if self.timed_run is None:
            return
        done, target = self._timed_progress()
        if self.timed_run["started"] and done >= target:
            self._end_timed_run(finished=True)
            self.stop_acquisition()
        else:
            self._update_timed_strip()

    def _end_timed_run(self, finished):
        """Save what has been measured and say so. If it was interrupted by an error, what there is is saved too."""
        run, self.timed_run = self.timed_run, None
        if run is None:
            return
        self._timed_path = None
        text = tr("<b>Measurement finished:</b> {time}, {n} counts.") if finished else tr(
            "<b>Measurement interrupted:</b> {time}, {n} counts.")
        measured = run["started"] and self.last_counts is not None
        text = text.format(time=_format_duration(self.last_duration_s) if measured else "0:00:00",
                           n=number(int(np.sum(self.last_counts))) if measured else "0")
        state = "ok" if finished else "warn"
        if run["folder"] and measured:
            try:
                path = self._timed_path = self._autosave(run["folder"])
                text += " " + tr("Saved in {path}", path=html.escape(path))
            except (OSError, ValueError) as e:
                state = "warn"
                text += " " + tr("It could not be saved: {e}", e=html.escape(str(e)))
        self._update_timed_strip(text, state)
        QApplication.alert(self)
        QApplication.beep()

    def _autosave(self, folder):
        os.makedirs(folder, exist_ok=True)
        spectrum = self._current_spectrum()
        base = os.path.join(folder, re.sub(r'[\\/:*?"<>|]', "_", spectrum.name))
        path, i = base + ".xml", 2
        while os.path.exists(path):
            path, i = f"{base}_{i}.xml", i + 1
        write_xml(path, spectrum)
        return path

    def _update_timed_strip(self, result=None, state="ok"):
        """Progress of the scheduled measurement or, with `result`, how it ended, until it is closed."""
        if result is not None:
            self._timed_result = (result, state)
        elif self.timed_run is not None:
            self._timed_result = None
        result = self._timed_result
        self.btn_timed_folder.setVisible(result is not None and self._timed_path is not None)
        self.timed_strip.setVisible(self.timed_run is not None or result is not None)
        self.btn_timed.setEnabled(self.timed_run is None and self.bg_run is None)
        for btn in (self.btn_side_measure_bg, self.btn_measure_bg):
            btn.setEnabled(self.timed_run is None and self.bg_run is None)
        if self.timed_run is not None:
            done, target = self._timed_progress()
            show = clock if self.timed_run["seconds"] else lambda n: number(int(n))
            self.lbl_timed.setText(
                tr("<b>Scheduled measurement:</b> {done} of {target}.", done=show(done), target=show(target))
                if self.timed_run["seconds"] else
                tr("<b>Scheduled measurement:</b> {done} of {target} counts.", done=show(done), target=show(target)))
            finish = self._finish_time(done, target, bool(self.timed_run["seconds"]))
            if finish:
                self.lbl_timed.setText(f"{self.lbl_timed.text()} {finish}")
            self.btn_timed_close.setText(tr("Cancel"))
            self._set_state(self.timed_strip, "busy")
        elif result is not None:
            self.lbl_timed.setText(result[0])
            self.btn_timed_close.setText(tr("Close"))
            self._set_state(self.timed_strip, result[1])

    def _show_timed_file(self):
        """Open the folder of the saved spectrum, with the file selected where the system allows it."""
        path = self._timed_path
        folder = os.path.dirname(path)
        if not os.path.isdir(folder):
            QMessageBox.warning(self, tr("Scheduled measurement"), tr("The folder no longer exists: {path}", path=folder))
        elif os.path.exists(path) and sys.platform == "win32":
            subprocess.Popen(f'explorer /select,"{os.path.normpath(path)}"')
        elif os.path.exists(path) and sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _close_timed(self):
        """Cancel the scheduled end, without stopping the measurement, or close the result."""
        self.timed_run = self._timed_result = None
        self._update_timed_strip()

    # --- Time plot and alarm ---
    def _on_page_setting(self, key, value):
        self.settings[key] = value
        self._save_settings()

    def _on_rate(self, when, cpm, dose):
        self._last_rate = time.monotonic()
        self.rate_page.add(when, cpm, dose)
        if self.alarm.add(when, cpm, dose, self.rate_page.levels()):
            self.rate_page.mark_alarm(when)
            QApplication.alert(self)
        if not self._alarm_timer.isActive():
            self._sound_alarm()
        self._update_alarm_strip()

    def _sound_alarm(self):
        """Repeats itself while the alarm lasts, unless the readings stop coming."""
        if (self.alarm.active and not self.alarm.dismissed and self.settings["alarm_sound"]
                and time.monotonic() - self._last_rate < 5.0):
            alarm_sound.play(self.settings["alarm_tone"], self.settings["alarm_volume"])
            self._alarm_timer.start(round(alarm_sound.period(self.settings["alarm_tone"]) * 1000))

    def _alarm_values(self, values):
        per_cpm, unit = (1 / 60, "CPS") if self.settings["rate_unit"] == "cps" else (1.0, "CPM")
        return ", ".join(f"{number(value, 3)} µSv/h" if q == "dose" else f"{number(value * per_cpm)} {unit}" for q, value in values)

    def _update_alarm_strip(self):
        alarm = self.alarm
        self.alarm_strip.setVisible(alarm.started_at is not None and not alarm.dismissed)
        if alarm.started_at is None:
            return
        if alarm.active:
            text = tr("<b>Alarm:</b> {now}. The limit is {limit}.",
                      now=self._alarm_values((q, mean) for q, mean, _ in alarm.exceeded),
                      limit=self._alarm_values((q, level) for q, _, level in alarm.exceeded))
        else:
            text = tr("<b>The alarm went off at {time}.</b> Maximum: {values}.",
                      time=f"{datetime.fromtimestamp(alarm.started_at):%H:%M:%S}",
                      values=self._alarm_values(alarm.highest.items()))
        self.lbl_alarm.setText(text)
        self._set_state(self.alarm_strip, "alarm" if alarm.active else "warn")

    def _dismiss_alarm(self):
        self.alarm.dismiss()
        self._update_alarm_strip()

    def save_rates(self):
        title = tr("Save the time plot")
        if not self.rate_page.history.rows:
            QMessageBox.information(self, title, tr("There are no readings to save."))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, title, f"GammaNet_{datetime.now():%Y-%m-%d_%H-%M-%S}_rate.csv", tr("Table") + " (*.csv)")
        if path:
            try:
                self.rate_page.save_csv(path)
            except OSError as e:
                QMessageBox.critical(self, title, str(e))

    # --- Spectrogram ---
    def _show_recording(self):
        """Show the recording in progress in its page."""
        recording = self.recorder.spectrogram
        if self.spectrogram_page.spectrogram is not recording:
            self.spectrogram_page.show_spectrogram(recording)
        else:
            self.spectrogram_page.refresh()

    def open_spectrogram(self):
        title = tr("Open spectrogram")
        path, _ = QFileDialog.getOpenFileName(self, title, "", tr("Radiacode spectrograms ({types})", types="*.rcspg *.zip"))
        spectrum = self._read_spectrum(path, title) if path else None
        if spectrum is None or self.bg_run is not None:
            return
        if spectrum.spectrogram is None:
            QMessageBox.information(self, title, tr("This file has no spectrogram. Open it in Analysis."))
            return
        self._show_spectrum(spectrum)
        self.spectrogram_page.show_spectrogram(spectrum.spectrogram)
        self._show_function(self.spectrogram_page)

    def save_spectrogram(self):
        title, spectrogram = tr("Save spectrogram"), self.spectrogram_page.spectrogram
        if spectrogram is None or not spectrogram.samples:
            QMessageBox.information(self, title, tr("There is no spectrogram to save."))
            return
        name = spectrogram.name or f"GammaNet_{datetime.now():%Y-%m-%d_%H-%M-%S}"
        data = replace(spectrogram, name=name, samples=list(spectrogram.samples),  # it goes on being recorded
                       energies=self.spectrogram_page.calibrated(spectrogram))
        path, _ = QFileDialog.getSaveFileName(self, title, re.sub(r'[\\/:*?"<>|]', "_", name),
                                              tr("Radiacode spectrograms ({types})", types="*.rcspg"))
        if not path:
            return
        try:
            write_rcspg(path if path.lower().endswith(".rcspg") else path + ".rcspg", data)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, title, str(e))

    def _analyse_section(self, spectrogram, start, end):
        """The spectrum of a section, as if it were a file."""
        section = spectrogram.section(start, end)
        if section is None or self.bg_run is not None:
            return
        if self.worker is not None:
            answer = QMessageBox.question(self, tr("Identify isotopes"), tr(
                "To analyse a section, GammaNet stops reading the Radiacode, which keeps accumulating. Continue?"))
            if answer != QMessageBox.StandardButton.Yes:
                return
        counts, seconds, ended_at = section
        name = (spectrogram.name or tr("Spectrogram")) + f" {clock(start)}–{clock(end)}"
        self._show_spectrum(Spectrum(self.spectrogram_page.calibrated(spectrogram), counts, seconds, name,
                                     spectrogram.serial, ended_at))

    def eventFilter(self, watched, event):
        if watched is self.plot_widget.viewport() and closes(event):
            self.plot_tips.move(None)
        return super().eventFilter(watched, event)

    def on_mouse_moved(self, evt):
        pos = evt[0]
        self.plot_tips.move(pos if self.plot_widget.underMouse() else None)   # it may arrive after leaving
        if self.plot_widget.sceneBoundingRect().contains(pos):
            mouse_point = self.plot_widget.plotItem.vb.mapSceneToView(pos)
            x, y = mouse_point.x(), mouse_point.y()
            self.v_line.setPos(x)
            self.h_line.setPos(y)
            y_real = (10 ** y) if self.chk_log.isChecked() else y
            counts_text = tr("{n} counts", n=number(y_real, 1))
            self.cursor_label.setText(f" {number(x, 1)} keV   {counts_text} ")
            view_range = self.plot_widget.viewRange()
            self.cursor_label.setPos(view_range[0][1], view_range[1][1])
            self.v_line.show()
            self.h_line.show()
            self.cursor_label.show()
        else:
            self.v_line.hide()
            self.h_line.hide()
            self.cursor_label.hide()

    def closeEvent(self, event):
        self.stop_acquisition()
        self.plot_tips.tip.close_now()
        self.hide()  # what follows may take a few seconds
        if self._update_download is not None:
            self._update_download.cancelled = True
        for thread in (self._update_check, self._update_download, self._driver_install):
            if thread is not None:
                thread.blockSignals(True)  # its result has no window to be shown in
                thread.wait()
        if self.settings["remember_view"]:
            self.settings["view_smooth"] = self.slider_smooth.value()
            self.settings["view_log"] = self.chk_log.isChecked()
            self.settings["view_log_mult"] = self.slider_log_mult.value()
            self._save_settings()
        event.accept()


def run(app, loading):
    """Open the main window in place of the loading screen, and wait until it closes. Returns the exit code."""
    app.setWindowIcon(logo_icon())
    apply_theme(app, load_settings()["dark"])
    window = GammaSpecApp()
    loading.advance(100)
    window.show()
    loading.close()
    window.show_welcome()
    if updater.program_dir():
        threading.Thread(target=updater.clean_up, args=(updater.program_dir(),), daemon=True).start()
    if window.settings["check_updates"]:
        window.check_updates()
    return app.exec()
