"""Refined peaks: the spectrum without the blur of the detector, and the lines that it hides, with their errors."""
import csv
import math
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from gammanet import resolution as res, theme
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.paths import TAILS_PATH
from gammanet.plots import faded, graph_plot, last_kev, residual_plot
from gammanet.sharpen import SIGMA_TO_FWHM, Tails, sharpen
from gammanet.widgets import EmptyPage, dim_label, make_table, set_row

LIVE_MS = 4000           # between two calculations of a measurement
NARROWER = 5.0           # how much, to draw the refined peaks: the text below the plot says it too
SOURCE_NAMES = {"Th-232": "Serie Th-232", "Ra-226": "Serie Ra-226"}   # those that are measured with their daughters


def source_name(source):
    return label_name(SOURCE_NAMES.get(source, source))


def describe(serial, measured):
    """Resolution in use, and where it comes from."""
    if measured is None:
        return tr("Usual resolution of the model: {percent}% at 662 keV. Measure yours to separate closer peaks.",
                  percent=number(res.usual(serial).percent, 1))
    return tr("Resolution of your detector: {percent}% at 662 keV, measured with {sources} on {date}.", percent=number(measured.percent, 1),
              sources=", ".join(source_name(s) for s in measured.sources), date=f"{datetime.fromtimestamp(measured.when):%d/%m/%Y}")


class RefinedPage(QWidget):
    """`line`: function that gives the name of the gamma line at an energy, or an empty text."""

    def __init__(self, line):
        super().__init__()
        self.texts = Texts()
        self.line = line
        self.sample = self.result = self.tails = None
        self.current = 0
        self._items = []
        self._timer = QTimer(self, singleShot=True, interval=LIVE_MS)
        self._timer.timeout.connect(self.refresh)

        self.empty = EmptyPage()
        content = QWidget()
        left = QVBoxLayout()
        header = QHBoxLayout()
        title = self.texts.label(QLabel(), "Refined peaks")
        title.setObjectName("regionsTitle")
        self.lbl_resolution = dim_label()
        self.chk_log = self.texts.label(QCheckBox(), "Log scale")
        self.chk_log.setChecked(True)
        self.chk_log.toggled.connect(self._draw)
        header.setSpacing(12)
        header.addWidget(title)
        header.addWidget(self.lbl_resolution, stretch=1)
        header.addWidget(self.chk_log)
        left.addLayout(header)
        self.plot = graph_plot(self.texts)
        self.plot.setLimits(xMin=0, xMax=3000, minXRange=50)
        self.refined = self.plot.plot()
        self.curve = self.plot.plot()
        self.curve.setZValue(3)
        self.residuals = residual_plot(self.plot, self.texts)
        self.points = pg.ScatterPlotItem(size=4, pen=None)
        self.residuals.addItem(self.points)
        self.texts.paint(self._paint)
        self.plot.getViewBox().sigRangeChanged.connect(lambda *_: self._place_text())
        self.texts.bind(lambda text: self.plot.setLabel("left", text, color=theme.C_TEXT_DIM), "Counts per keV")
        self.texts.bind(lambda text: self.residuals.setLabel("left", text, color=theme.C_TEXT_DIM), "Residuals (σ)")
        self.texts.bind(lambda text: self.residuals.setLabel("bottom", text, color=theme.C_TEXT_DIM), "Energy (keV)")
        left.addWidget(self.plot, stretch=1)
        left.addWidget(self.residuals)
        left.addWidget(self.texts.label(
            dim_label(), "The line is the measured spectrum. The shape under it is the same spectrum as a detector that separated "
                         "peaks 5 times better would see it."))

        right = QWidget()
        right.setFixedWidth(500)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(10)
        self.lbl_count = QLabel()
        self.lbl_count.setObjectName("panelTitle")
        side.addWidget(self.lbl_count)
        self.table = make_table((("Line", 0), ("Energy (keV)", 120), ("Net counts", 150), ("", 76)), self.texts)
        self.table.itemSelectionChanged.connect(self._on_row)
        side.addWidget(self.table, stretch=1)
        side.addWidget(self.texts.label(
            dim_label(), "The errors are one sigma, and include what is not known of the resolution, but not the calibration of the "
                         "energies. The peaks marked as overlapped share their counts with a neighbour."))
        side.addWidget(self.texts.label(
            dim_label(), "With many counts, a hump of scattered photons can still look like a weak peak: do not identify anything "
                         "by a single one that has no known line."))
        self.btn_measure = self.texts.label(QPushButton(), "Measure the resolution…")
        self.btn_measure.setCursor(Qt.CursorShape.PointingHandCursor)
        side.addWidget(self.btn_measure, alignment=Qt.AlignmentFlag.AlignLeft)
        row = QHBoxLayout(content)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(24)
        row.addLayout(left, stretch=1)
        row.addWidget(right)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)
        self._draw()

    def _paint(self):
        self.curve.setPen(pg.mkPen(theme.C_ACCENT, width=1.5))
        self.refined.setPen(pg.mkPen(theme.C_PEAK, width=1.4))
        self.refined.setBrush(pg.mkBrush(faded(theme.C_PEAK, 45)))
        self.points.setBrush(pg.mkBrush(theme.C_ACCENT))

    # --- Data ---
    def show_sample(self, sample):
        """New data of the same spectrum or another one. None leaves the page empty."""
        first = self.sample is None
        self.sample = sample
        if sample is not None and sample.live and self.result is not None:
            if not self._timer.isActive():
                self._timer.start()
            return
        self.refresh()
        if first and self.result is not None:
            self.plot.setXRange(0, min(3000.0, last_kev(sample.energies, sample.counts)), padding=0)

    def refresh(self):
        self._timer.stop()
        s, kept = self.sample, self._energy()
        self.result = None
        if s is not None:
            if self.tails is None:
                self.tails = Tails(TAILS_PATH)
            self.measured = res.load(s.serial)
            resolution = self.measured.resolution if self.measured else res.usual(s.serial)
            self.result = sharpen(self.tails, s.energies, s.counts, resolution, res.crystal_of(s.serial), s.background, s.bg_scale)
        lines = self.result.lines if self.result else []
        self.current = 0 if kept is None or not lines else min(range(len(lines)), key=lambda i: abs(lines[i].energy - kept))
        self._draw()

    def _energy(self):
        lines = self.result.lines if self.result else []
        return lines[self.current].energy if self.current < len(lines) else None

    # --- Drawing ---
    def _draw(self):
        if self.result is None:
            self.stack.setCurrentIndex(0)
            if self.sample is None:
                self.empty.show_text(tr("No spectrum yet"), tr("Connect the Radiacode over USB, open a saved spectrum or start a simulation."))
            else:
                self.empty.show_text(tr("Too few counts"), tr("The peaks are refined when the spectrum has more counts."))
            return
        self.stack.setCurrentIndex(1)
        self.lbl_resolution.setText(describe(self.sample.serial, self.measured))
        r = self.result
        self._fill_table()
        x, width = (r.edges[1:] + r.edges[:-1]) / 2, np.diff(r.edges)
        self.points.setData(x, np.clip(r.residuals, -3.9, 3.9))
        fine = np.linspace(r.edges[0], r.edges[-1], 4000)
        refined = np.interp(fine, x, np.maximum(r.continuum, 0.0) / width)
        for line in r.lines:
            sigma = line.fwhm / SIGMA_TO_FWHM / NARROWER
            refined += line.area / (sigma * math.sqrt(2 * math.pi)) * np.exp(-0.5 * ((fine - line.energy) / sigma) ** 2)
        seen = r.counts / width
        log = self.chk_log.isChecked()
        self.plot.setLogMode(x=False, y=log)
        top = max(float(refined.max()), float(seen.max()), 1e-3)
        floor = max(top * 1e-6, 0.3 / float(width.max())) if log else 0.0
        self.curve.setData(x, np.maximum(seen, floor))
        self.refined.setData(fine, np.maximum(refined, floor), fillLevel=math.log10(floor) if log else 0.0)
        self._range = (math.log10(floor), math.log10(top) + 0.35) if log else (0.0, 1.12 * top)
        self.plot.setYRange(*self._range, padding=0)
        self._draw_chosen()

    def _fill_table(self):
        lines = self.result.lines
        self.lbl_count.setText(tr("Peaks found: {n}", n=len(lines)))
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(lines))
            for row, line in enumerate(lines):
                set_row(self.table, row, (
                    self.line(line.energy) or tr("Unknown"), f"{number(line.energy, 1)} ± {number(line.energy_error, 1)}",
                    f"{number(line.area)} ± {number(line.area_error)}", tr("Overlapped") if line.overlapped else ""))
            if lines:
                self.table.selectRow(self.current)

    def _draw_chosen(self):
        """The energy of the line in use, as wide as its error."""
        for item in self._items:
            self.plot.removeItem(item)
        self._items = []
        if self._energy() is None:
            return
        line = self.result.lines[self.current]
        band = pg.LinearRegionItem((line.energy - line.energy_error, line.energy + line.energy_error), movable=False,
                                   brush=pg.mkBrush(faded(theme.C_MARK, 90)), pen=pg.mkPen(theme.C_MARK, width=1))
        text = pg.TextItem(f"{number(line.energy, 1)} ± {number(line.energy_error, 1)} keV", color=theme.C_MARK, anchor=(0.5, 0))
        text.setPos(line.energy, 0)
        for item in (band, text):
            item.setZValue(5)
            self.plot.addItem(item, ignoreBounds=True)
            self._items.append(item)
        self._place_text()

    def _place_text(self):
        """Keep the text of the line in use at the top of the plot, and whole when the line is close to a side."""
        if not self._items:
            return
        text = self._items[-1]
        energy = text.pos().x()
        (left, right), (_, top) = self.plot.getViewBox().viewRange()
        where = (energy - left) / (right - left)
        text.setAnchor((0 if where < 0.15 else 1 if where > 0.85 else 0.5, 0))
        text.setPos(energy, top)

    def _on_row(self):
        rows = self.table.selectionModel().selectedRows()
        if rows and rows[0].row() != self.current:
            self.current = rows[0].row()
            self._draw_chosen()

    # --- For the window ---
    def can_save(self):
        return bool(self.result and self.result.lines)

    def save_csv(self, path):
        seconds = self.sample.live_time_s
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Line", "Energy (keV)", "Energy error", "Net counts", "Counts error", "Net cps", "Significance (sigma)",
                             "Detector FWHM (keV)", "Overlapped"])
            for line in self.result.lines:
                writer.writerow([self.line(line.energy), f"{line.energy:.2f}", f"{line.energy_error:.2f}", f"{line.area:.1f}",
                                 f"{line.area_error:.1f}", f"{line.area / seconds:.5f}" if seconds else "", f"{line.sigma:.1f}",
                                 f"{line.fwhm:.2f}", "yes" if line.overlapped else "no"])

    def retranslate(self):
        self.texts.refresh()
        self._draw()
