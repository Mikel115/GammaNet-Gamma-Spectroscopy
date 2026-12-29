"""Explanation that unfolds under what the mouse points at. Unlike QToolTip, it opens at once and does not appear in one go."""
from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtWidgets import QFrame, QLabel, QStyle

OPEN_MS, CLOSE_MS = 220, 130
WAIT_MS = 120          # so that they do not open when the mouse only goes past
GAP = 6                # to what it explains
START = 0.35           # share of the height with which it starts to open


class HoverTip(QFrame):
    """A window of its own: while it moves, what is behind does not have to be drawn again."""
    WIDTH = 380

    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowTransparentForInput)
        self.setObjectName("hoverTip")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.label = QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setWordWrap(True)
        self.label.setMargin(10)
        self.is_open = False
        self._place, self._above, self._shown = QRect(), False, 0.0
        self._wait = QTimer(self, singleShot=True, interval=WAIT_MS)
        self._wait.timeout.connect(self._open)
        self._animation = QVariantAnimation(self)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self._step)
        self._animation.finished.connect(self._finish)

    @property
    def text(self):
        return self.label.text()

    def point_at(self, text: str, target: QRect):
        """`target`: what is explained, in the screen. It can be called with every movement of the mouse."""
        if self.is_open and text == self.text:
            return
        if self.is_open or self._shown > 0.0:   # from one to another, without waiting
            self._prepare(text, target)
            self._open()
        elif text != self.text or not self._wait.isActive():
            self._prepare(text, target)
            self._wait.start()

    def leave(self):
        self._wait.stop()
        if self.is_open:
            self.is_open = False
            self._run(0.0, CLOSE_MS)

    def close_now(self):
        self._wait.stop()
        self._animation.stop()
        self.is_open, self._shown = False, 0.0
        self.hide()

    def _prepare(self, text, target):
        self.label.setText(text)
        self.label.setFixedWidth(self.WIDTH)
        height = self.label.heightForWidth(self.WIDTH)
        self.label.setFixedHeight(height)
        size = self.label.size()
        screen = (self.parentWidget().screen() if self.parentWidget() else self.screen()).availableGeometry()
        left = max(screen.left(), min(target.center().x() - size.width() // 2, screen.right() - size.width()))
        self._above = target.bottom() + GAP + size.height() > screen.bottom()
        top = target.top() - GAP - size.height() if self._above else target.bottom() + GAP
        self._place = QRect(QPoint(left, max(screen.top(), top)), size)

    def _open(self):
        self.is_open = True
        self._run(1.0, OPEN_MS)

    def _run(self, end, duration):
        self._animation.stop()
        if not self.style().styleHint(QStyle.StyleHint.SH_Widget_Animation_Duration):   # animations off in the system
            self._step(end)
            self._finish()
            return
        self._animation.setStartValue(self._shown)
        self._animation.setEndValue(end)
        self._animation.setDuration(duration)
        self._step(self._shown)
        self._animation.start()

    def _step(self, shown):
        """From 0, closed, to 1. It unfolds from the side of what it explains."""
        self._shown = float(shown)
        height = round(self._place.height() * (START + (1.0 - START) * self._shown))
        top = self._place.bottom() + 1 - height if self._above else self._place.top()
        self.setGeometry(self._place.left(), top, self._place.width(), height)
        self.setWindowOpacity(self._shown)
        if not self.isVisible():
            self.show()

    def _finish(self):
        if not self.is_open:
            self.hide()


class PlotTips:
    """Shows the `tip` of the label of a plot that is under the mouse. `labels`: function that gives them."""
    MARGIN = 6      # px around the label where it stays open, because the labels move with the spectrum

    def __init__(self, plot, labels):
        self.plot, self.labels, self.tip = plot, labels, HoverTip(plot)
        self._mouse = None      # QPointF of the scene

    def move(self, position: QPointF | None):
        self._mouse = position
        self.update()

    def update(self):
        """Also when the labels change and the mouse does not move."""
        label = self._label()
        if label is None:
            self.tip.leave()
            return
        rect = label.textItem.sceneBoundingRect()
        view = self.plot.mapFromScene(rect).boundingRect()
        self.tip.point_at(label.tip, QRect(self.plot.viewport().mapToGlobal(view.topLeft()), view.size()))

    def _label(self):
        if self._mouse is None or not self.plot.isVisible():
            return None
        for label in self.labels():
            if not label.isVisible() or not label.tip:
                continue
            margin = self.MARGIN if self.tip.is_open and label.tip == self.tip.text else 0
            if QRectF(label.textItem.sceneBoundingRect()).adjusted(-margin, -margin, margin, margin).contains(self._mouse):
                return label
        return None


def closes(event) -> bool:
    """True if the mouse has left, or what it pointed at is no longer in front."""
    return event.type() in (QEvent.Type.Leave, QEvent.Type.Hide, QEvent.Type.WindowDeactivate)
