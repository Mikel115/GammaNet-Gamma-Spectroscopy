"""Spectrogram: the energy across, the time downwards and the counts in colour. Below, the spectrum of a section."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSplitter, QStackedWidget, QVBoxLayout, QWidget

from gammanet import theme
from gammanet.i18n import Texts, number, tr
from gammanet.plots import faded, paint_plot


def clock(seconds) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class TimeAxis(pg.AxisItem):
    STEPS = (10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 14400, 43200, 86400)

    def tickSpacing(self, low, high, size):
        step = next((s for s in self.STEPS if (high - low) / s <= max(size / 45, 2)), self.STEPS[-1])
        return [(step, 0)]

    def tickStrings(self, values, scale, spacing):
        return [clock(v) if v >= 0 else "" for v in values]


class SpectrogramPage(QWidget):
    analyse = Signal(object, float, float)  # Spectrogram, start and end in seconds
    MAX_KEV = 3000.0

    def __init__(self, calibrated):
        """`calibrated` gives the energies to show for a Spectrogram."""
        super().__init__()
        self.calibrated = calibrated
        self.spectrogram = None
        self.texts = Texts()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        card = QFrame()
        card.setObjectName("card")
        layout.addWidget(card)
        inner = QVBoxLayout(card)
        inner.setContentsMargins(12, 10, 12, 8)
        header = QHBoxLayout()
        title = self.texts.label(QLabel(), "Spectrogram")
        title.setObjectName("panelTitle")
        self.lbl_name = QLabel()
        self.lbl_name.setObjectName("dim")
        self.lbl_name.setTextFormat(Qt.TextFormat.PlainText)  # it shows names taken from files
        header.addWidget(title)
        header.addSpacing(8)
        header.addWidget(self.lbl_name)
        header.addStretch()
        inner.addLayout(header)

        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_title = self.texts.label(QLabel(), "No spectrogram yet")
        empty_title.setObjectName("emptyTitle")
        empty_text = self.texts.label(QLabel(), "It is recorded by itself while you measure, and appears after a few "
                                                "seconds. You can also open a .rcspg file.")
        empty_text.setObjectName("dim")
        empty_layout.addStretch()
        for lbl in (empty_title, empty_text):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setWordWrap(True)
            empty_layout.addWidget(lbl)
        empty_layout.addStretch()

        self.map = pg.PlotWidget(axisItems={"left": TimeAxis("left")})
        self.map.invertY(True)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.map.addItem(self.image)
        self.region = pg.LinearRegionItem(orientation="horizontal")
        self.region.setZValue(5)
        self.map.addItem(self.region, ignoreBounds=True)
        self.region.sigRegionChanged.connect(self._show_section)

        self.plot = pg.PlotWidget()
        self.curve = self.plot.plot(fillLevel=0)
        self.plot.setXLink(self.map)
        for widget in (self.map, self.plot):
            widget.setMouseEnabled(x=True, y=False)
            widget.setMenuEnabled(False)
            for name in ("bottom", "left"):
                widget.getAxis(name).enableAutoSIPrefix(False)
            widget.getAxis("left").setWidth(64)
            widget.setLimits(xMin=0, xMax=self.MAX_KEV)
        self.plot.enableAutoRange(axis="y")
        self.texts.paint(self._paint)
        self.texts.bind(lambda text: self.map.setLabel("left", text, color=theme.C_TEXT_DIM), "Time")
        self.texts.bind(lambda text: self.plot.setLabel("left", text, color=theme.C_TEXT_DIM), "Counts")
        self.texts.bind(lambda text: self.plot.setLabel("bottom", text, color=theme.C_TEXT_DIM), "Energy (keV)")

        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.lbl_section = QLabel()
        self.btn_all = self.texts.label(QPushButton(), "Select everything")
        self.btn_all.clicked.connect(self.select_all)
        self.btn_analyse = self.texts.label(QPushButton(), "Identify isotopes")
        self.btn_analyse.setObjectName("btnPrimary")
        self.texts.bind(self.btn_analyse.setToolTip, "Opens the spectrum of the section in Analysis")
        self.btn_analyse.clicked.connect(lambda: self.analyse.emit(self.spectrogram, *self._section()))
        row.addWidget(self.lbl_section)
        row.addStretch()
        for btn in (self.btn_all, self.btn_analyse):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(btn)
        bottom_layout.addLayout(row)
        bottom_layout.addWidget(self.plot, stretch=1)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.map)
        splitter.addWidget(bottom)
        splitter.setSizes([420, 260])
        self.stack = QStackedWidget()
        self.stack.addWidget(empty)
        self.stack.addWidget(splitter)
        inner.addWidget(self.stack, stretch=1)

    def show_spectrogram(self, spectrogram):
        """Another spectrogram, or None to leave the page empty."""
        self.spectrogram = spectrogram
        self._length = 0.0
        self.refresh()
        if spectrogram is not None:
            self.map.setXRange(0, min(self.MAX_KEV, float(self.calibrated(spectrogram)[-1])), padding=0)

    def refresh(self):
        """Draw it again, with the samples that have arrived; the section follows the end if it reached it."""
        s = self.spectrogram
        self.stack.setCurrentIndex(1 if s is not None and s.samples else 0)
        self.lbl_name.setText("" if s is None or s.live else s.name)
        if s is None or not s.samples:
            return
        length = s.seconds
        counts = s.image(self.calibrated(s), 600, 512, self.MAX_KEV)
        shown = np.log1p(counts)  # weak lines and strong ones at once
        self.image.setImage(shown, levels=(0.0, max(float(np.percentile(shown, 99.9)), 1.0)))
        self.image.setRect(QRectF(0.0, 0.0, self.MAX_KEV, length))
        self.map.setYRange(0.0, length, padding=0.015)
        start, end = self.region.getRegion()
        if self._length == 0.0:
            start, end = 0.0, length
        elif end >= self._length * 0.999:
            end = length
        self._length = length
        self.region.setBounds((0.0, length))
        self.region.setRegion((start, end))
        self._show_section()

    def select_all(self):
        self.region.setRegion((0.0, self._length))

    def _section(self):
        return tuple(float(v) for v in self.region.getRegion())

    def _show_section(self):
        start, end = self._section()
        found = self.spectrogram.section(start, end) if self.spectrogram is not None else None
        self.btn_analyse.setEnabled(found is not None)
        text = tr("<b>Section:</b> {start} to {end}", start=clock(start), end=clock(end))
        if found is None:
            self.curve.setData([], [])
        else:
            counts, _, _ = found
            self.curve.setData(self.calibrated(self.spectrogram)[:-4], counts[:-4])
            text += " · " + tr("{n} counts", n=number(int(counts.sum())))
        self.lbl_section.setText(text)

    def _paint(self):
        for plot in (self.map, self.plot):
            paint_plot(plot)
        self.image.setColorMap(pg.ColorMap([0.0, 0.25, 0.55, 0.8, 1.0], theme.C_MAP))
        brush = pg.mkBrush(faded(theme.C_TEXT, 14))
        self.region.setBrush(brush)
        self.region.setHoverBrush(brush)
        for line in self.region.lines:
            line.setPen(pg.mkPen(theme.C_TEXT, width=1.5))
            line.setHoverPen(pg.mkPen(theme.C_ACCENT, width=3))
        self.curve.setPen(pg.mkPen(color=theme.C_ACCENT, width=1.3))
        self.curve.setBrush(pg.mkBrush(faded(theme.C_ACCENT, 45)))

    def retranslate(self):
        self.texts.refresh()
        if self.spectrogram is not None:
            self._show_section()
