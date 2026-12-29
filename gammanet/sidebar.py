"""Side bar with the options of the app, which slides in and out, and its line icons."""
from PySide6.QtCore import QByteArray, QCoreApplication, QEasingCurve, QEvent, QPointF, QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QPushButton, QScrollArea, QStyle, QVBoxLayout, QWidget

from gammanet import theme

# Strokes on a 24x24 grid
ICONS = {
    "ratios": '<circle cx="7.5" cy="7.5" r="3.5"/><circle cx="16.5" cy="16.5" r="3.5"/><path d="M18.5 5.5l-13 13"/>',
    "summary": '<rect x="4" y="3" width="16" height="18" rx="1.5"/><path d="M8 16v-3M12 16V8M16 16v-5"/>',
    "menu": '<path d="M4 6h16M4 12h16M4 18h16"/>',
    "spectrum": '<path d="M4 4v16h16"/><path d="M7 16.5c2.5 0 2.5-9.5 4.5-9.5s2 9.5 4 9.5c1.5 0 1.5-4 2.5-4s1 4 2 4"/>',
    "regions": '<path d="M4 4v16h16"/><path d="M8 4v12M17 4v12" stroke-dasharray="2 2.4"/><path d="M9 16c2 0 2-8 3.5-8s1.5 8 3.5 8"/>',
    "refined": '<path d="M4 4v16h16"/><path d="M7 20c3 0 2.5-9 5-9s3 9 7 9" stroke-dasharray="2 2.4"/><path d="M10 20V7M15 20v-9"/>',
    "composition": '<path d="M4 4v16h16"/><path d="M7 20c2 0 2.5-11 4.5-11s2 11 4 11M12 20c1.5 0 2-6 3.5-6s1.5 6 3.5 6"/>',
    "activity": '<circle cx="12" cy="12" r="1.5"/><ellipse cx="12" cy="12" rx="9" ry="3.8" transform="rotate(45 12 12)"/>'
                '<ellipse cx="12" cy="12" rx="9" ry="3.8" transform="rotate(-45 12 12)"/>',
    "nuclides": '<rect x="4" y="4" width="16" height="16" rx="1.5"/><path d="M9 16v-7l6 7V9"/>',
    "shield": '<path d="M12 3.5l7.5 2.8v5.2c0 4.5-3 7.6-7.5 9.5-4.5-1.9-7.5-5-7.5-9.5V6.3z"/><path d="M12 8v5M9.5 10.5h5"/>',
    "batch": '<path d="M8 3.5h8.5l3.5 3.5v10H8zM16 3.5V7h4"/><path d="M8 7H4v13.5h12V17"/>',
    "quality": '<path d="M4 4v16h16"/><path d="M7 8h12M7 16h12" stroke-dasharray="2 2.4"/><path d="M7 13l3-2 3 2.5 3-3.5 3 2"/>',
    "rate": '<path d="M4 4v16h16"/><path d="M7 14l3-4 3 3 3-6 3 3"/>',
    "spectrogram": '<rect x="4" y="4" width="16" height="16" rx="1.5"/><path d="M4 9.3h16M4 14.6h16M9 4v16M15 4v16"/>',
    "timer": '<path d="M7 3.5h10M7 20.5h10M8 3.5v3.5l4 5 4-5v-3.5M8 20.5v-3.5l4-5 4 5v3.5"/>',
    "clear": '<path d="M5 7h14M10 4h4M7 7l1 13h8l1-13"/>',
    "open": '<path d="M3 18.5V6a1.5 1.5 0 0 1 1.5-1.5H9l2.5 3h8A1.5 1.5 0 0 1 21 9v9.5a1.5 1.5 0 0 1-1.5 1.5h-15'
            'A1.5 1.5 0 0 1 3 18.5z"/>',
    "save": '<path d="M12 4v11M7.5 11l4.5 4.5 4.5-4.5M4 20h16"/>',
    "compare": '<path d="M3 19c4 0 4-13 7-13s3 13 7 13M9 19c3 0 3.5-8 6-8s3 8 6 8"/>',
    "share": '<path d="M12 15.5V4M7.5 8.5L12 4l4.5 4.5M5 13v5.5A1.5 1.5 0 0 0 6.5 20h11'
             'a1.5 1.5 0 0 0 1.5-1.5V13"/>',
    "feedback": '<path d="M5.5 4.5h13A1.5 1.5 0 0 1 20 6v9a1.5 1.5 0 0 1-1.5 1.5H11L7 20v-3.5H5.5A1.5 1.5 0 0 1 4 15V6'
                'a1.5 1.5 0 0 1 1.5-1.5zM8 9h8M8 12h5"/>',
    "measure": '<circle cx="12" cy="13.5" r="7.5"/><path d="M12 9.5v4l2.5 2M9.5 3h5"/>',
    "current": '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="1.5"/>'
               '<path d="M12 2.5V5M12 19v2.5M2.5 12H5M19 12h2.5"/>',
    "file": '<path d="M6.5 3.5H14l4.5 4.5v12.5h-12zM14 3.5V8h4.5"/>',
    "calibrate": '<path d="M4 7h8M18 7h2M4 17h2M12 17h8"/><circle cx="15" cy="7" r="2.5"/>'
                 '<circle cx="9" cy="17" r="2.5"/>',
    "restore": '<path d="M4.5 4.5V10H10M5 10a7.8 7.8 0 1 1-.8 4.5"/>',
    "settings": '<path d="M18.4 10.5 20.9 10.8 20.9 13.2 18.4 13.5 17.6 15.5 19.2 17.5 17.5 19.2 15.5 17.6 13.5 18.4 13.2 20.9 10.8 20.9 10.5 18.4 '
                '8.5 17.6 6.5 19.2 4.8 17.5 6.4 15.5 5.6 13.5 3.1 13.2 3.1 10.8 5.6 10.5 6.4 8.5 4.8 6.5 6.5 4.8 8.5 6.4 '
                '10.5 5.6 10.8 3.1 13.2 3.1 13.5 5.6 15.5 6.4 17.5 4.8 19.2 6.5 17.6 8.5z"/><circle cx="12" cy="12" r="2.8"/>',
    "help": '<circle cx="12" cy="12" r="8.5"/><path d="M9.5 9.7a2.5 2.5 0 1 1 3.6 2.3c-.7.4-1.1.8-1.1 1.6'
            'M12 16.5v.1"/>',
}
ICON_GAP = 6  # extra space between the icon and the text of a button, which Qt has no setting for


def line_icon(name: str, color: str, off_color: str, dpr: float = 1.0, size: int = 18, gap: int = 0,
              on_color: str = "") -> QIcon:
    """Icon of ICONS in `color`, or in `off_color` when its button is disabled, with `gap` empty pixels on its
    right. In `on_color`, if given, while its button is checked."""
    icon = QIcon()
    on, off = QIcon.State.On, QIcon.State.Off
    for mode, state, stroke in ((QIcon.Mode.Normal, off, color), (QIcon.Mode.Disabled, off, off_color),
                                (QIcon.Mode.Normal, on, on_color or color)):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{stroke}" '
               f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
        px = round(size * dpr)
        pixmap = QPixmap(round((size + gap) * dpr), px)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        QSvgRenderer(QByteArray(svg.encode())).render(painter, QRectF(0, 0, px, px))
        painter.end()
        pixmap.setDevicePixelRatio(dpr)
        icon.addPixmap(pixmap, mode, state)
    return icon


class MoreBelow(QWidget):
    """Over the lower edge of a scroll area: the list fades out, with an arrow, while it goes on further down."""
    HEIGHT = 44

    def __init__(self, area: QScrollArea):
        super().__init__(area)
        self._area = area
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)  # the options under it still work
        self.hide()
        area.viewport().installEventFilter(self)
        area.verticalScrollBar().valueChanged.connect(self._update)
        area.verticalScrollBar().rangeChanged.connect(self._update)

    def _update(self):
        view, bar = self._area.viewport().geometry(), self._area.verticalScrollBar()
        self.setGeometry(view.x(), view.bottom() + 1 - self.HEIGHT, view.width(), self.HEIGHT)
        self.setVisible(bar.value() < bar.maximum())
        self.raise_()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            self._update()
        return False

    def paintEvent(self, event):
        painter = QPainter(self)
        fade = QLinearGradient(0, 0, 0, self.height())
        for at, alpha in ((0.0, 0), (0.6, 235), (1.0, 255)):
            color = QColor(theme.C_SIDEBAR)
            color.setAlpha(alpha)
            fade.setColorAt(at, color)
        painter.fillRect(self.rect(), fade)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(theme.C_ACCENT), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        x, y = self.width() / 2, self.height() - 7.0
        painter.drawPolyline(QPolygonF([QPointF(x - 7, y - 6), QPointF(x, y), QPointF(x + 7, y - 6)]))


class Sidebar(QWidget):
    """
    The functions of the app on top, below them the options of the one in use, and at the bottom those of the app. Its width goes from 0 to WIDTH plus GAP, the space that separates it from the
    content, while the panel inside keeps its own width: the buttons slide instead of being squeezed.
    """
    WIDTH = 244
    GAP = 12
    DURATION_MS = 160

    def __init__(self):
        super().__init__()
        self.is_open = True
        self.panel = QWidget(self)
        blocks = QVBoxLayout(self.panel)
        blocks.setContentsMargins(0, 0, 0, 0)
        blocks.setSpacing(self.GAP)
        # Two separate blocks, so that the buttons of the app are not taken for the end of the list that scrolls
        top, self.bottom = QFrame(), QFrame()
        top.setObjectName("sidebar")
        self.bottom.setObjectName("sideBottom")
        self._bottom_layout = QVBoxLayout(self.bottom)
        for frame, layout, stretch in ((top, QVBoxLayout(top), 1), (self.bottom, self._bottom_layout, 0)):
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(2)
            blocks.addWidget(frame, stretch)
        # In a low window the functions and their options scroll; the buttons at the bottom are always there
        content = QWidget()
        content.setObjectName("sideContent")
        inner = QVBoxLayout(content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(2)
        self._scroll = QScrollArea()
        self._scroll.setObjectName("sideScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(content)
        # The place of the scroll bar is always kept: if not, the buttons would change width from one function to another
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        bar = self._scroll.verticalScrollBar()
        bar.rangeChanged.connect(lambda low, high: bar.setEnabled(high > low))     # disabled, its handle is not seen
        bar.setEnabled(bar.maximum() > bar.minimum())
        top.layout().addWidget(self._scroll)
        self.more_below = MoreBelow(self._scroll)
        self._functions = QVBoxLayout()
        self._functions.setSpacing(2)
        inner.addLayout(self._functions)
        inner.addSpacing(8)
        line = QFrame()
        line.setObjectName("separator")
        line.setFixedHeight(1)
        inner.addWidget(line)
        self._options = QVBoxLayout()
        inner.addLayout(self._options)
        inner.addStretch()
        self._animation = QVariantAnimation(self)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self.setFixedWidth)
        self._animation.finished.connect(self._finish)
        self.setFixedWidth(self.WIDTH + self.GAP)

    def add_function(self, button: QPushButton, sections) -> QWidget:
        """Add a function and its options: `sections` has pairs of title and buttons. Returns the widget with them."""
        self._add_button(self._functions, button)
        options = QWidget()
        layout = QVBoxLayout(options)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        for title, buttons in sections:
            title.setObjectName("sideTitle")
            layout.addWidget(title)
            for btn in buttons:
                self._add_button(layout, btn)
        self._options.addWidget(options)
        return options

    def show_options(self, options: QWidget):
        """Show the `options` of a function, given by add_function, instead of those of the others."""
        self.setUpdatesEnabled(False)   # nothing is painted until each button is in its place
        try:
            others = [self._options.itemAt(i).widget() for i in range(self._options.count())]
            for other in others:
                if other is not options:
                    other.hide()
            options.show()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        finally:
            self.setUpdatesEnabled(True)

    def add_bottom_button(self, button: QPushButton):
        self._add_button(self._bottom_layout, button)

    @staticmethod
    def _add_button(layout, button):
        button.setObjectName("sideButton")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(button)

    def set_open(self, is_open: bool, animate: bool = True):
        self.is_open = is_open
        self._animation.stop()
        if is_open:
            self.show()
        if animate and self.isVisible() and self.style().styleHint(QStyle.StyleHint.SH_Widget_Animation_Duration):
            self._animation.setStartValue(self.width())
            self._animation.setEndValue(self.WIDTH + self.GAP if is_open else 0)
            self._animation.setDuration(self.DURATION_MS)
            self._animation.start()
        else:
            self._finish()

    def _finish(self):
        self.setFixedWidth(self.WIDTH + self.GAP if self.is_open else 0)
        self.setVisible(self.is_open)  # hidden, its buttons do not take the keyboard focus

    def minimumSizeHint(self):
        return self.panel.minimumSizeHint()

    def resizeEvent(self, event):
        # The right edge of the panel follows the edge of the bar
        self.panel.setGeometry(self.width() - self.GAP - self.WIDTH, 0, self.WIDTH, self.height())
