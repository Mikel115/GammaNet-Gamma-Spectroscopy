"""
Loading screen. It appears as soon as Qt is ready, and the slow libraries are imported while it is on screen.
"""
import importlib

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QWidget

from gammanet.theme import C_ACCENT, C_BG, C_BORDER, C_TEXT

# (module, share of the progress bar), in the order in which the app uses them
SLOW_MODULES = (("numpy", 15), ("scipy.ndimage", 15), ("scipy.signal", 25), ("pyqtgraph", 25))


class Splash(QWidget):
    def __init__(self, logo_path: str):
        super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(380, 230)
        self.setWindowTitle("GammaNet")
        self._logo = QSvgRenderer(logo_path)
        self._percent = 5
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.move(screen.availableGeometry().center() - self.rect().center())

    def advance(self, percent: int):
        self._percent = min(100, self._percent + percent)
        self.repaint()  # at once: the next import blocks the window
        QApplication.processEvents()

    def import_slow_modules(self):
        for name, percent in SLOW_MODULES:
            importlib.import_module(name)
            self.advance(percent)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(C_BORDER))
        painter.setBrush(QColor(C_BG))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12, 12)
        if self._logo.isValid():
            box = self._logo.viewBoxF()
            width = 86 * box.width() / box.height()
            self._logo.render(painter, QRectF((self.width() - width) / 2, 34, width, 86))
        painter.setPen(QColor(C_TEXT))
        font = QFont("Segoe UI", 15)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.drawText(QRectF(0, 134, self.width(), 32), int(Qt.AlignmentFlag.AlignCenter), "GammaNet")
        painter.setPen(Qt.PenStyle.NoPen)
        track = QRectF(50, 190, self.width() - 100, 4)
        painter.setBrush(QColor(C_BORDER))
        painter.drawRoundedRect(track, 2, 2)
        track.setWidth(track.width() * self._percent / 100)
        painter.setBrush(QColor(C_ACCENT))
        painter.drawRoundedRect(track, 2, 2)
