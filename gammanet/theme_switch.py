"""Switch between the light and the dark mode: a circle, with a sun or a moon inside, that slides to the other side."""
from PySide6.QtCore import QByteArray, QEasingCurve, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton, QStyle

from gammanet import theme
from gammanet.i18n import tr

SUN = ('<circle cx="12" cy="12" r="4.2" fill="{c}"/><path d="M12 2.8v2.4M12 18.8v2.4M2.8 12h2.4M18.8 12h2.4M5.5 5.5l1.7 1.7'
       'M16.8 16.8l1.7 1.7M5.5 18.5l1.7-1.7M16.8 7.2l1.7-1.7"/>')
MOON = '<path fill="{c}" d="M19.5 14.6A8 8 0 0 1 9.4 4.5a8 8 0 1 0 10.1 10.1z"/>'
SUN_COLOR, MOON_COLOR = "#b87400", "#0b4f52"


def _mix(a, b, share):
    a, b = QColor(a), QColor(b)
    return QColor(*(round(x + (y - x) * share) for x, y in zip(a.getRgb(), b.getRgb())))


class ThemeSwitch(QAbstractButton):
    """Checked in the dark mode. `chosen` is emitted when the circle arrives, so painting the window does not stop it."""
    chosen = Signal(bool)
    WIDTH, HEIGHT, MARGIN = 58, 30, 3
    DURATION_MS = 180

    def __init__(self, dark):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(dark)
        self.setFixedSize(self.WIDTH, self.HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._place = 1.0 if dark else 0.0       # of the circle: 0 on the left, 1 on the right
        self._icons = [QSvgRenderer(QByteArray((
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">{shape.format(c=color)}</svg>').encode()))
            for shape, color in ((SUN, SUN_COLOR), (MOON, MOON_COLOR))]
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(self.DURATION_MS)
        self._animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._animation.valueChanged.connect(self._move)
        self._animation.finished.connect(lambda: self.chosen.emit(self.isChecked()))
        self.clicked.connect(self._slide)

    def retranslate(self):
        text = tr("Switch to light mode") if self.isChecked() else tr("Switch to dark mode")
        self.setToolTip(text)
        self.setAccessibleName(text)

    def sizeHint(self):
        return QSize(self.WIDTH, self.HEIGHT)

    def _move(self, place):
        self._place = float(place)
        self.update()

    def _slide(self):
        target = 1.0 if self.isChecked() else 0.0
        self._animation.stop()
        if self.isVisible() and self.style().styleHint(QStyle.StyleHint.SH_Widget_Animation_Duration):
            self._animation.setStartValue(self._place)
            self._animation.setEndValue(target)
            self._animation.start()
        else:
            self._move(target)
            self.chosen.emit(self.isChecked())

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        strong = self.hasFocus() or self.underMouse()
        painter.setPen(QPen(QColor(theme.C_ACCENT if strong else theme.C_BORDER), 2 if self.hasFocus() else 1.2))
        painter.setBrush(_mix(theme.LIGHT["C_HOVER"], theme.DARK["S_BUSY"][1], self._place))
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        size = self.HEIGHT - 2 * self.MARGIN - 2
        circle = QRectF(self.MARGIN + 1 + self._place * (self.WIDTH - 2 * self.MARGIN - 2 - size), self.MARGIN + 1, size, size)
        painter.setPen(QPen(QColor(theme.C_AXIS), 0.8))
        painter.setBrush(_mix("#ffffff", "#e3eeec", self._place))
        painter.drawEllipse(circle)
        self._icons[self._place > 0.5].render(painter, circle.adjusted(3.5, 3.5, -3.5, -3.5))
