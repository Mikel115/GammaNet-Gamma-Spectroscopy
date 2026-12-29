"""Composition: how much of the spectrum is background and how much each source, and what they do not explain."""
import csv
import time
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton, QSizePolicy,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gammanet.composition import Shapes
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.paths import SHAPES_PATH
from gammanet.plots import faded, graph_plot, residual_plot
from gammanet.summary import good_fit
from gammanet import theme

MAX_SOURCES = len(theme.C_SOURCES)     # each one has its colour
LIMIT_SIGMA = 1.645   # below this many times its error, only the most that there can be is shown
LIVE_S = 2.0          # at least, between two fits of a measurement
FAIR = 0.93           # with fewer counts explained than this, the fit is shown as bad


@dataclass
class Sample:
    """What the page needs from the main window."""
    energies: np.ndarray
    counts: np.ndarray               # raw, without the overflow channels
    background: np.ndarray | None    # scaled to the time of the sample
    bg_scale: float
    live_time_s: float | None
    serial: str                      # empty if unknown
    labels: list                     # sources of the result
    live: bool                       # it is still being measured
    measured_at: float | None = None
    overflow: float = 0.0            # counts of the overflow channels

    @property
    def total(self):
        """All the counts, as in the main page."""
        return float(self.counts.sum()) + self.overflow

    def spectrum(self):
        """Arguments of nuclides.evidence()."""
        return self.serial, self.energies, self.counts, self.background, self.bg_scale


class ShareBar(QWidget):
    """One bar divided like the spectrum."""

    def __init__(self):
        super().__init__()
        self.shares = []   # (colour, fraction)
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_shares(self, shares):
        self.shares = shares
        self.update()

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.C_RAISED))
        total = max(1.0, sum(share for _, share in self.shares))
        x = 0.0
        for color, share in self.shares:
            width = share / total * self.width()
            painter.fillRect(QRectF(x, 0, max(0.0, width - 1.5), self.height()), QColor(color))
            x += width


class CompositionPage(QWidget):
    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.shapes = None       # loaded the first time
        self.sample = None
        self.result = None       # Composition on screen
        self.labels = []         # sources of the fit
        self.automatic = True    # they are those of the result until the user changes one
        self._last, self._took = -1e9, 0.0
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self.refresh)
        self._curves = []

        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        self.lbl_empty_title, self.lbl_empty = QLabel(), QLabel()
        self.lbl_empty_title.setObjectName("emptyTitle")
        self.lbl_empty.setObjectName("dim")
        empty_layout.addStretch()
        for lbl in (self.lbl_empty_title, self.lbl_empty):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setWordWrap(True)
            empty_layout.addWidget(lbl)
        empty_layout.addStretch()

        # On the left: the spectrum with its parts, and the residuals under it
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        title = self.texts.label(QLabel(), "Composition")
        title.setObjectName("regionsTitle")
        self.lbl_fit = QLabel()
        self.lbl_fit.setObjectName("level")
        self.chk_log = self.texts.label(QCheckBox(), "Log scale")
        self.chk_log.setChecked(True)
        self.chk_log.toggled.connect(self._draw)
        header.setSpacing(12)
        header.addWidget(title)
        header.addWidget(self.lbl_fit)
        header.addStretch()
        header.addWidget(self.chk_log)
        left_layout.addLayout(header)
        self.plot = graph_plot(self.texts)
        self.plot.hideButtons()
        self.plot.getAxis("bottom").setStyle(showValues=False)
        self.plot.setLimits(xMin=0, xMax=3000, minXRange=50)
        self.bg_curve = self.plot.plot()
        self.model_curve = self.plot.plot()
        self.points = pg.ScatterPlotItem(size=5, pen=None)
        self.model_curve.setZValue(3)
        self.points.setZValue(4)
        self.plot.addItem(self.points)
        self.residuals = residual_plot(self.plot, self.texts)
        self.residuals.setMouseEnabled(x=False, y=False)
        self.residual_points = pg.ScatterPlotItem(size=5, pen=None)
        self.residuals.addItem(self.residual_points)
        self.texts.paint(self._paint)
        self.texts.bind(lambda text: self.plot.setLabel("left", text, color=theme.C_TEXT_DIM), "Counts per keV")
        self.texts.bind(lambda text: self.residuals.setLabel("left", text, color=theme.C_TEXT_DIM), "Residuals (σ)")
        self.texts.bind(lambda text: self.residuals.setLabel("bottom", text, color=theme.C_TEXT_DIM), "Energy (keV)")
        self.residuals.setFixedHeight(132)
        left_layout.addWidget(self.plot, stretch=1)
        left_layout.addWidget(self.residuals)
        legend = QLabel()
        self.texts.paint(lambda: legend.setText(
            tr("Dots: measured spectrum. White line: sum of the components.") if theme.is_dark
            else tr("Dots: measured spectrum. Black line: sum of the components.")))
        legend.setObjectName("dim")
        left_layout.addWidget(legend)

        # On the right: how much each part gives
        right = QWidget()
        right.setFixedWidth(400)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        panel = self.texts.label(QLabel(), "Contribution of each component")
        panel.setObjectName("panelTitle")
        right_layout.addWidget(panel)
        self.bar = ShareBar()
        right_layout.addWidget(self.bar)
        headers = ("Component", "Fraction", "cps")
        self.table = QTableWidget(0, len(headers))
        self.table.setObjectName("regionsTable")
        self.table.setHorizontalHeaderLabels(headers)
        head = self.table.horizontalHeader()
        head.setHighlightSections(False)
        for col, (text, width) in enumerate(zip(headers, (0, 100, 118))):
            item = self.table.horizontalHeaderItem(col)
            self.texts.bind(item.setText, text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            head.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed if width else QHeaderView.ResizeMode.Stretch)
            if width:
                self.table.setColumnWidth(col, width)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(31)
        self.table.setIconSize(QSize(12, 12))
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        right_layout.addWidget(self.table, stretch=1)
        buttons = QHBoxLayout()
        self.btn_add = self.texts.label(QPushButton(), "Add radionuclide")
        self.btn_add.setObjectName("btnPrimary")
        self.menu = QMenu(self.btn_add)
        self.menu.aboutToShow.connect(self._fill_menu)
        self.btn_add.setMenu(self.menu)
        self.btn_remove = self.texts.label(QPushButton(), "Remove")
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_auto = self.texts.label(QPushButton(), "Identified ones")
        self.texts.bind(self.btn_auto.setToolTip, "Only the sources that the neural network has identified")
        self.btn_auto.clicked.connect(self.use_result)
        for btn in (self.btn_add, self.btn_remove, self.btn_auto):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            buttons.addWidget(btn)
        buttons.addStretch()
        right_layout.addLayout(buttons)
        numbers = QGridLayout()
        numbers.setVerticalSpacing(0)
        self.values = {}
        for i, (key, name, tip) in enumerate((
            ("explained", "Counts explained", "Fraction of the counts that the model reproduces at their energy."),
            ("resolution", "Resolution at 662 keV (FWHM)", "Fitted to the whole spectrum."),
        )):
            name_lbl = self.texts.label(QLabel(), name)
            name_lbl.setObjectName("dim")
            value = QLabel()
            value.setObjectName("regionValue")
            for lbl in (name_lbl, value):
                self.texts.bind(lbl.setToolTip, tip)
            numbers.addWidget(name_lbl, 0, i)
            numbers.addWidget(value, 1, i)
            self.values[key] = value
        right_layout.addLayout(numbers)
        self.lbl_left = QLabel()
        self.lbl_left.setWordWrap(True)
        right_layout.addWidget(self.lbl_left)
        note = self.texts.label(QLabel(), "Fractions of the counts above 45 keV. They are not activities.")
        note.setObjectName("dim")
        note.setWordWrap(True)
        right_layout.addWidget(note)

        full = QWidget()
        full_layout = QHBoxLayout(full)
        full_layout.setContentsMargins(0, 0, 0, 0)
        full_layout.setSpacing(24)
        full_layout.addWidget(left, stretch=1)
        full_layout.addWidget(right)
        self.stack = QStackedWidget()
        self.stack.addWidget(empty)
        self.stack.addWidget(full)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)
        self._draw()

    def _paint(self):
        self.bg_curve.setPen(pg.mkPen(theme.C_BACKGROUND, width=1.2))
        self.bg_curve.setBrush(pg.mkBrush(faded(theme.C_BACKGROUND, 60)))
        self.model_curve.setPen(pg.mkPen(theme.C_TEXT, width=1.6))
        for points in (self.points, self.residual_points):
            points.setBrush(pg.mkBrush(theme.C_ACCENT))

    # --- Data ---
    def show_sample(self, sample):
        """New data of the same spectrum or another one. None leaves the page empty."""
        self.sample = sample
        wait = max(LIVE_S, 10 * self._took) - (time.monotonic() - self._last)
        if sample is not None and sample.live and self.result is not None and wait > 0:
            if not self._timer.isActive():
                self._timer.start(int(1000 * wait))
            return
        self.refresh()

    def refresh(self):
        """Fit again and draw everything."""
        self._timer.stop()
        s = self.sample
        self.result = None
        if s is not None and s.background is not None:
            if self.shapes is None:
                self.shapes = Shapes(SHAPES_PATH)
            if self.automatic:
                self.labels = [label for label in s.labels if label in self.shapes.labels]
            start = time.monotonic()
            self.result = self.shapes.fit(s.energies, s.counts, self.labels, s.background, s.bg_scale, s.serial)
            self._last = time.monotonic()
            self._took = self._last - start
        self._draw()

    def _color(self, label):
        return theme.C_SOURCES[self.labels.index(label) % MAX_SOURCES] if label else theme.C_BACKGROUND

    def _draw(self):
        c, s = self.result, self.sample
        self.stack.setCurrentIndex(0 if c is None else 1)
        if c is None:
            if s is None:
                title, text = tr("No spectrum yet"), tr("Connect the Radiacode over USB, open a saved spectrum or start a simulation.")
            elif s.background is None:
                title, text = tr("Background not available"), tr(
                    "To know what the sample adds, measure your background or load it from a file, in Analysis.")
            else:
                title, text = tr("Not enough counts yet"), tr("The composition appears when there are some more.")
            self.lbl_empty_title.setText(title)
            self.lbl_empty.setText(text)
            return
        left = c.unexplained()
        good = good_fit(c, left)
        state = "high" if good else "medium" if c.explained >= FAIR else "low"
        self.lbl_fit.setText(tr("Acceptable fit") if good else tr("Significant residuals"))
        if self.lbl_fit.property("state") != state:
            self.lbl_fit.setProperty("state", state)
            self.lbl_fit.style().unpolish(self.lbl_fit)
            self.lbl_fit.style().polish(self.lbl_fit)
        self._draw_plot()
        self._fill_table()
        self.values["explained"].setText(f"{number(100 * c.explained, 1)}%")
        self.values["resolution"].setText(f"{number(c.resolution, 1)}%" if c.parts else "–")
        if left:
            places = ", ".join(tr("{energy} keV ({percent}%)", energy=number(energy), percent=number(100 * counts / c.total, 1))
                               for energy, counts in left)
            self.lbl_left.setText(tr("Excess over the model near {places}: there may be another radionuclide, or a matrix or shield "
                                     "unlike the simulated ones.", places=places))
        else:
            self.lbl_left.setText(tr("No significant residuals."))

    def _draw_plot(self):
        c = self.result
        width = np.diff(c.edges)
        x = (c.edges[1:] + c.edges[:-1]) / 2
        log = self.chk_log.isChecked()
        measured = c.counts / width
        top = float(measured.max())
        floor = max(top * 1e-5, 0.3 / float(width.max())) if log else 0.0
        level = np.log10(floor) if log else 0.0
        self.plot.setLogMode(x=False, y=log)
        up = lambda counts: np.maximum(counts / width, floor)
        for curve in self._curves:
            self.plot.removeItem(curve)
        self._curves = []
        for part in c.parts:
            color = self._color(part.label)
            curve = self.plot.plot(x, up(part.curve), pen=pg.mkPen(color, width=1.8), brush=pg.mkBrush(faded(color, 26)), fillLevel=level)
            curve.setZValue(2)
            self._curves.append(curve)
        self.bg_curve.setData(x, up(c.background.curve), fillLevel=level)
        self.model_curve.setData(x, up(c.model))
        self.points.setData(x, np.log10(up(c.counts)) if log else measured)
        self.residual_points.setData(x, np.clip(c.residuals, -3.9, 3.9))
        if log:
            self.plot.setYRange(level, np.log10(top) + 0.2, padding=0)
        else:
            self.plot.setYRange(0, top * 1.1, padding=0)
        if self.plot.getViewBox().viewRange()[0][1] < 100:   # the first time
            self.plot.setXRange(0, float(c.edges[-1]), padding=0)

    def _fill_table(self):
        c, seconds = self.result, self.sample.live_time_s
        kept = self._selected()
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for row, part in enumerate(c.parts + [c.background]):
            self.table.insertRow(row)
            pixmap = QPixmap(12, 12)
            pixmap.fill(QColor(self._color(part.label)))
            name = QTableWidgetItem(QIcon(pixmap), label_name(part.label) if part.label else tr("Background"))
            name.setData(Qt.ItemDataRole.UserRole, part.label)
            name.setToolTip(name.text())
            if part.counts > LIMIT_SIGMA * part.error or not part.label:
                share = f"{number(100 * part.counts / c.total, 1)} ± {number(100 * part.error / c.total, 1)}%"
                rate = f"{number(part.counts / seconds, 2)} ± {number(part.error / seconds, 2)}" if seconds else "–"
            else:   # nothing that can be told from zero
                most = part.counts + LIMIT_SIGMA * part.error
                share = f"< {number(100 * most / c.total, 1)}%"
                rate = f"< {number(most / seconds, 2)}" if seconds else "–"
            self.table.setItem(row, 0, name)
            self.table.setItem(row, 1, QTableWidgetItem(share))
            self.table.setItem(row, 2, QTableWidgetItem(rate))
            if part.label and part.label == kept:
                self.table.selectRow(row)
        self.table.blockSignals(False)
        self.bar.set_shares([(self._color(part.label), part.counts / c.total) for part in c.parts + [c.background]])
        self._update_buttons()

    # --- What the user does ---
    def _selected(self):
        """Source of the row in use; empty if it is the background or there is none."""
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole) if rows else ""

    def _update_buttons(self):
        self.btn_remove.setEnabled(bool(self._selected()))
        self.btn_auto.setEnabled(not self.automatic)
        self.btn_add.setEnabled(len(self.labels) < MAX_SOURCES)

    def _fill_menu(self):
        self.menu.clear()
        for label in sorted(set(self.shapes.labels) - set(self.labels), key=label_name):
            self.menu.addAction(label_name(label), lambda label=label: self.add_source(label))

    def add_source(self, label):
        self.automatic = False
        self.labels = self.labels + [label]
        self.refresh()

    def remove_selected(self):
        label = self._selected()
        if label:
            self.automatic = False
            self.labels = [other for other in self.labels if other != label]
            self.refresh()

    def use_result(self):
        self.automatic = True
        self.refresh()

    def save_csv(self, path):
        c, seconds = self.result, self.sample.live_time_s
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Component", "Counts", "Counts error", "Share (%)", "Cps", "Detected"])
            for part in c.parts + [c.background]:
                writer.writerow([label_name(part.label) if part.label else tr("Background"), f"{part.counts:.1f}", f"{part.error:.1f}",
                                 f"{100 * part.counts / c.total:.2f}", f"{part.counts / seconds:.4f}" if seconds else "",
                                 "yes" if part.detected else "no"])

    def retranslate(self):
        self.texts.refresh()
        self._draw()
