"""Regions of interest: the spectrum with its regions, the fit of the one in use, and the table with all the peaks."""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSplitter,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gammanet.i18n import Texts, number, tr
from gammanet.regions import Region, around, find_regions, fit_regions, write_csv
from gammanet.theme import C_ACCENT, C_AXIS, C_BACKGROUND, C_PEAK, C_SURFACE, C_TEXT_DIM

POOR_CHI2 = 2.0  # from here, the shape of the fit does not match the data
GRID = 0.45


@dataclass
class Analysis:
    """What the page needs from the main window."""
    energies: np.ndarray
    counts: np.ndarray                 # raw, without the overflow channels
    background: np.ndarray | None      # scaled, only if it is being subtracted
    bg_scale: float
    live_time_s: float | None
    min_snr: float
    line: Callable[[float], str]       # name of the gamma line at an energy, or empty
    title: str                         # the verdict...
    level: str                         # ...and how sure it is, in words
    state: str                         # "high", "medium", "low", or empty


def _color(name, alpha):
    color = QColor(name)
    color.setAlpha(alpha)
    return color


class CountsAxis(pg.AxisItem):
    """On a logarithmic scale, only 1, 2 and 5 of each decade have a number, or only 1 if there are many decades."""

    def logTickStrings(self, values, scale, spacing):
        low, high = self.range
        shown = ("1", "2", "5") if high - low < 2.5 else ("1",)
        counts = [10 ** value for value in values]
        return [number(c, max(0, -math.floor(math.log10(c) + 1e-6))) if f"{c:.0e}"[0] in shown else "" for c in counts]


class RegionsPage(QWidget):
    MAX_KEV = 3000.0

    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.analysis = None
        self.regions = []       # Region, by energy
        self.automatic = True   # they follow the detected peaks until the user changes one
        self.fits = []          # RegionFit of each region
        self.rows = []          # (region index, peak index) of each row of the table; no peak is None
        self.current = 0        # row in use
        self.adding = False     # waiting for a click on the plot
        self._items = []
        self._movable = None    # LinearRegionItem of the region in use
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_title = self.texts.label(QLabel(), "No spectrum yet")
        empty_title.setObjectName("emptyTitle")
        empty_text = self.texts.label(QLabel(), "Connect the Radiacode over USB, open a saved spectrum or start a simulation.")
        empty_text.setObjectName("dim")
        empty_layout.addStretch()
        for lbl in (empty_title, empty_text):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_layout.addWidget(lbl)
        empty_layout.addStretch()

        # Above: the result, and the spectrum with its regions
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        header.setSpacing(12)
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("regionsTitle")
        self.lbl_level = QLabel()
        self.lbl_level.setObjectName("level")
        self.lbl_info = QLabel()
        self.lbl_info.setObjectName("dim")
        self.chk_log = self.texts.label(QCheckBox(), "Log scale")
        self.chk_log.setChecked(True)
        self.chk_log.toggled.connect(self._draw_spectrum)
        for widget in (self.lbl_title, self.lbl_level):
            header.addWidget(widget)
        header.addStretch()
        header.addWidget(self.lbl_info)
        header.addWidget(self.chk_log)
        top_layout.addLayout(header)
        self.plot = self._plot()
        self.plot.setLimits(xMin=0, xMax=self.MAX_KEV, minXRange=50)
        self.bg_curve = self.plot.plot(pen=None, brush=pg.mkBrush(_color(C_BACKGROUND, 60)))
        self.curve = self.plot.plot(pen=pg.mkPen(C_ACCENT, width=1.6))
        self.curve.setZValue(3)
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.getViewBox().sigRangeChanged.connect(lambda *_: self._place_numbers())
        top_layout.addWidget(self.plot, stretch=1)

        # Below, on the left: the fit and, under it, how far each channel is from it
        fit_box = QWidget()
        fit_layout = QVBoxLayout(fit_box)
        fit_layout.setContentsMargins(0, 0, 0, 0)
        self.lbl_fit = QLabel()
        self.lbl_fit.setObjectName("panelTitle")
        fit_layout.addWidget(self.lbl_fit)
        self.fit_plot = self._plot()
        self.residual_plot = self._plot()
        self.residual_plot.setFixedHeight(92)
        self.residual_plot.setXLink(self.fit_plot)
        self.residual_plot.setYRange(-4, 4, padding=0)
        self.residual_plot.getAxis("left").setTicks([[(v, str(v)) for v in (-3, 0, 3)]])
        self.fit_plot.getAxis("bottom").setStyle(showValues=False)
        for plot in (self.fit_plot, self.residual_plot):
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
        line = pg.mkPen(C_PEAK, width=2.2)
        self.continuum_curve = pg.PlotDataItem(pen=pg.mkPen(C_TEXT_DIM, width=1.2, style=Qt.PenStyle.DashLine))
        self.model_curve = pg.PlotDataItem(pen=line)
        self.fill = pg.FillBetweenItem(self.model_curve, self.continuum_curve, pg.mkBrush(_color(C_PEAK, 40)))
        self.fit_plot.addItem(self.fill)
        self.error_bars = pg.ErrorBarItem(x=np.zeros(1), y=np.zeros(1), height=np.zeros(1), pen=pg.mkPen(C_ACCENT, width=1))
        self.points = pg.ScatterPlotItem(size=5, pen=None, brush=pg.mkBrush(C_ACCENT))
        for item in (self.continuum_curve, self.model_curve, self.error_bars, self.points):
            self.fit_plot.addItem(item)
        self.residual_plot.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(C_AXIS, width=1)))
        self.residual_points = pg.ScatterPlotItem(size=5, pen=None, brush=pg.mkBrush(C_ACCENT))
        self.residual_plot.addItem(self.residual_points)
        self.texts.bind(lambda text: self.fit_plot.setLabel("left", text, color=C_TEXT_DIM), "Counts")
        self.texts.bind(lambda text: self.residual_plot.setLabel("left", text, color=C_TEXT_DIM), "Residuals (σ)")
        fit_layout.addWidget(self.fit_plot, stretch=1)
        fit_layout.addWidget(self.residual_plot)

        # In the middle: the numbers of the peak
        details = QWidget()
        details.setFixedWidth(206)
        details_layout = QGridLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setVerticalSpacing(0)
        self.lbl_line = QLabel()
        self.lbl_line.setObjectName("panelTitle")
        details_layout.addWidget(self.lbl_line, 0, 0)
        details_layout.setRowMinimumHeight(0, 30)
        self.values = {}
        for i, (key, name, tip) in enumerate((
            ("center", "Center", "Energy of the top of the peak, with the calibration in use."),
            ("fwhm", "Width (FWHM)", "Width of the peak at half its height."),
            ("resolution", "Resolution", "Width divided by the energy. The smaller, the better the detector separates peaks."),
            ("area", "Net area", "Counts of the peak above the continuum, which is the dashed line."),
            ("rate", "Net rate", "Net area divided by the measurement time."),
            ("limit", "Detection limit", "Smallest area that would be detected here 95% of the times (Currie)."),
            ("chi2", "Quality of the fit (χ²/ν)", "Around 1 in a good fit. Well above, the peak has another shape or there "
                                                "are more peaks, and the errors are larger than those shown."),
        )):
            name_lbl = self.texts.label(QLabel(), name)
            name_lbl.setObjectName("dim")
            value = QLabel()
            value.setObjectName("regionValue")
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            for lbl in (name_lbl, value):
                self.texts.bind(lbl.setToolTip, tip)
            details_layout.addWidget(name_lbl, 2 * i + 1, 0)
            details_layout.addWidget(value, 2 * i + 2, 0)
            self.values[key] = value
        details_layout.setRowStretch(15, 1)

        # On the right: every peak
        table_box = QWidget()
        table_layout = QVBoxLayout(table_box)
        table_layout.setContentsMargins(0, 0, 0, 0)
        title = self.texts.label(QLabel(), "Peaks of the regions")
        title.setObjectName("panelTitle")
        table_layout.addWidget(title)
        headers = ("", "Line", "Center (keV)", "FWHM", "Net area", "cps")
        self.table = QTableWidget(0, len(headers))
        self.table.setObjectName("regionsTable")
        self.table.setHorizontalHeaderLabels(headers)
        head = self.table.horizontalHeader()
        head.setHighlightSections(False)
        for col, (text, width) in enumerate(zip(headers, (34, 0, 88, 60, 108, 66))):
            item = self.table.horizontalHeaderItem(col)
            if text:
                self.texts.bind(item.setText, text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            head.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed if width else QHeaderView.ResizeMode.Stretch)
            if width:
                self.table.setColumnWidth(col, width)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(29)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_row)
        table_layout.addWidget(self.table, stretch=1)
        self.lbl_hint = QLabel()
        self.lbl_hint.setObjectName("dim")
        self.lbl_hint.setWordWrap(True)
        table_layout.addWidget(self.lbl_hint)
        buttons = QHBoxLayout()
        self.btn_add = QPushButton()
        self.btn_add.setObjectName("btnPrimary")
        self.btn_add.clicked.connect(lambda: self._set_adding(not self.adding))
        self.btn_remove = self.texts.label(QPushButton(), "Remove")
        self.btn_remove.clicked.connect(self.remove_current)
        self.btn_find = self.texts.label(QPushButton(), "Find automatically")
        self.texts.bind(self.btn_find.setToolTip, "One region for each detected peak, instead of yours")
        self.btn_find.clicked.connect(self.find_automatically)
        for btn in (self.btn_add, self.btn_remove, self.btn_find):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            buttons.addWidget(btn)
        buttons.addStretch()
        table_layout.addLayout(buttons)

        lower = QWidget()
        lower_layout = QHBoxLayout(lower)
        lower_layout.setContentsMargins(0, 8, 0, 0)
        lower_layout.setSpacing(24)
        lower_layout.addWidget(fit_box, stretch=5)
        lower_layout.addWidget(details)
        lower_layout.addWidget(table_box, stretch=7)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(top)
        splitter.addWidget(lower)
        splitter.setSizes([360, 420])
        self.stack = QStackedWidget()
        self.stack.addWidget(empty)
        self.stack.addWidget(splitter)
        layout.addWidget(self.stack)
        for key, action in ((Qt.Key.Key_Escape, lambda: self._set_adding(False)), (Qt.Key.Key_Delete, self.remove_current)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)
        self._set_adding(False)

    @staticmethod
    def _plot():
        plot = pg.PlotWidget(axisItems={"left": CountsAxis("left")})
        plot.setBackground(C_SURFACE)
        plot.setMouseEnabled(x=True, y=False)
        plot.setMenuEnabled(False)
        plot.setAcceptDrops(False)  # the window takes the files dropped on it
        plot.showGrid(x=True, y=True, alpha=GRID)
        plot.getPlotItem().getViewBox().setBorder(pg.mkPen(C_AXIS))
        for name in ("bottom", "left"):
            axis = plot.getAxis(name)
            axis.enableAutoSIPrefix(False)
            axis.setPen(pg.mkPen(color=C_AXIS))
            axis.setTextPen(pg.mkPen(color=C_TEXT_DIM))
        plot.getAxis("left").setWidth(58)
        return plot

    # --- Data ---
    def show_analysis(self, analysis):
        """New data of the same spectrum or another one. None leaves the page empty."""
        first = self.analysis is None
        self.analysis = analysis
        self.stack.setCurrentIndex(0 if analysis is None else 1)
        if analysis is None or self._dragging():
            return
        self.refresh()
        if first:
            self.plot.setXRange(0, min(2000.0, float(analysis.energies[-1])), padding=0)

    def _dragging(self):
        return self._movable is not None and (self._movable.moving or any(line.moving for line in self._movable.lines))

    def refresh(self):
        """Fit the regions again and draw everything."""
        a = self.analysis
        if a is None:
            return
        kept = self._current_energy()
        data = (a.energies, a.counts, a.min_snr, a.background, a.bg_scale)
        if self.automatic:
            self.regions = find_regions(*data)
        self.fits = fit_regions(self.regions, *data)
        self.rows = [(i, j) for i, fit in enumerate(self.fits) for j in (range(len(fit.peaks)) or [None])]
        if kept is not None:
            self._select_near(kept)
        self.current = max(0, min(self.current, len(self.rows) - 1))
        self._fill_table()
        self._draw_spectrum()
        self._draw_fit()

    def _energy(self, row):
        i, j = self.rows[row]
        region = self.regions[i]
        if j is not None:
            return self.fits[i].peaks[j].center
        return region.target or (region.low + region.high) / 2

    def _current_energy(self):
        return self._energy(self.current) if self.rows else None

    def _select_near(self, energy):
        if self.rows:
            self.current = min(range(len(self.rows)), key=lambda r: abs(self._energy(r) - energy))

    def _line(self, peak):
        return self.analysis.line(peak.center) if peak.detected else ""

    # --- Drawing ---
    def _fill_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        time = self.analysis.live_time_s
        for row, (i, j) in enumerate(self.rows):
            if j is None:
                region = self.regions[i]
                cells = [tr("It cannot be fitted"), f"{number(region.low)}–{number(region.high)}", "–", "–", "–"]
            else:
                p = self.fits[i].peaks[j]
                area = (f"{number(p.area)} ± {number(max(100 * p.area_error / p.area, 1))}%" if p.detected
                        else f"< {number(p.limit)}")
                cells = [self._line(p) or (tr("Unknown") if p.detected else tr("Not detected")), number(p.center, 1),
                         "–" if p.fixed else f"{number(p.resolution, 1)}%", area,
                         "–" if not time else number(p.area / time, 2) if p.detected else f"< {number(p.limit / time, 2)}"]
            for col, text in enumerate([str(row + 1)] + cells):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(row, col, item)
        if self.rows:
            self.table.selectRow(self.current)
        self.table.blockSignals(False)
        self.btn_remove.setEnabled(bool(self.rows))
        self.btn_find.setEnabled(not self.automatic)

    def _draw_spectrum(self):
        a = self.analysis
        if a is None:
            return
        self.lbl_title.setText(a.title)
        self.lbl_level.setText(a.level)
        self.lbl_level.setVisible(bool(a.level))
        if self.lbl_level.property("state") != a.state:
            self.lbl_level.setProperty("state", a.state)
            self.lbl_level.style().unpolish(self.lbl_level)
            self.lbl_level.style().polish(self.lbl_level)
        self.lbl_info.setText(tr("Background not subtracted") if a.background is None else tr("Background subtracted in the areas"))
        log = self.chk_log.isChecked()
        self.plot.setLogMode(x=False, y=log)
        floor = 0.5 if log else 0.0
        self.curve.setData(a.energies, np.maximum(a.counts, floor))
        if a.background is None:
            self.bg_curve.setData([], [])
        else:
            self.bg_curve.setData(a.energies, np.maximum(a.background, floor), fillLevel=np.log10(floor) if log else 0.0)
        top = max(float(np.max(a.counts)), 1.0)
        if log:
            self.plot.setYRange(np.log10(floor), np.log10(top) + 0.45, padding=0)
        else:
            self.plot.setYRange(0, top * 1.15, padding=0)
        self._draw_regions()

    def _draw_regions(self):
        for item in self._items:
            self.plot.removeItem(item)
        self._items, self._numbers, self._movable = [], [], None
        used = self.rows[self.current][0] if self.rows else None
        for i, region in enumerate(self.regions):
            selected = i == used
            color = C_PEAK if selected else C_ACCENT
            brush = pg.mkBrush(_color(color, 45 if selected else 24))
            item = pg.LinearRegionItem((region.low, region.high), movable=selected, brush=brush, hoverBrush=brush,
                                       pen=pg.mkPen(_color(color, 255 if selected else 90), width=2 if selected else 1),
                                       hoverPen=pg.mkPen(C_PEAK, width=4), swapMode="block")
            item.setZValue(1)
            self.plot.addItem(item, ignoreBounds=True)
            self._items.append(item)
            if selected:
                item.setBounds((0.0, float(self.analysis.energies[-1])))
                item.sigRegionChangeFinished.connect(self._on_dragged)
                self._movable = item
        for row, (i, _) in enumerate(self.rows):
            text = pg.TextItem(str(row + 1), color=C_PEAK if row == self.current else C_ACCENT, anchor=(0.5, 0))
            font = QFont("Segoe UI", 10)
            font.setBold(True)
            text.setFont(font)
            text.setZValue(4)
            self.plot.addItem(text, ignoreBounds=True)
            self._items.append(text)
            self._numbers.append((self._energy(row), text))
        self._place_numbers()

    def _place_numbers(self):
        top = self.plot.getViewBox().viewRange()[1][1]
        for energy, text in getattr(self, "_numbers", ()):
            text.setPos(energy, top)

    def _draw_fit(self):
        fit = peak = None
        if self.rows:
            i, j = self.rows[self.current]
            fit = self.fits[i]
            peak = fit.peaks[j] if j is not None else None
        n = str(self.current + 1)
        self.lbl_fit.setText(tr("Fit of peak {n}", n=n) if self.rows else tr("Fit of the peak"))
        nothing = np.zeros(0)
        if fit is None or fit.net is None:
            self.points.setData([], [])
            self.error_bars.setData(x=nothing, y=nothing, height=nothing)
        else:
            self.points.setData(fit.energies, fit.net)
            self.error_bars.setData(x=fit.energies, y=fit.net, height=2 * fit.error)
            self.fit_plot.setXRange(fit.region.low, fit.region.high, padding=0)
            shown = fit.net if fit.model is None else np.concatenate([fit.net, fit.model])
            low, high = min(float(np.min(shown)), 0.0), float(np.max(shown))
            margin = 0.08 * max(high - low, 1.0)
            self.fit_plot.setYRange(low - (margin if low < 0 else 0), high + margin, padding=0)
        if peak is None:
            for curve in (self.model_curve, self.continuum_curve):
                curve.setData([], [])
            self.residual_points.setData([], [])
        else:
            self.model_curve.setData(fit.energies, fit.model)
            self.continuum_curve.setData(fit.energies, fit.continuum)
            self.residual_points.setData(fit.energies, np.clip(fit.residuals, -3.9, 3.9))
        self.fill.setVisible(peak is not None)  # without data it keeps the last shape
        self._show_values(fit, peak)

    def _show_values(self, fit, peak):
        time = self.analysis.live_time_s
        if peak is None:
            self.lbl_line.setText(tr("It cannot be fitted") if self.rows else "")
            for value in self.values.values():
                value.setText("–")
            return
        self.lbl_line.setText(self._line(peak) or (tr("Unknown line") if peak.detected else tr("Not detected")))
        error = lambda value, sigma, decimals=0: f"{number(value, decimals)} ± {number(sigma, decimals)}"
        chosen = " " + tr("(set)")
        self.values["center"].setText(f"{number(peak.center, 1)} keV{chosen}" if peak.fixed
                                      else f"{error(peak.center, peak.center_error, 1)} keV")
        self.values["fwhm"].setText(f"{number(peak.fwhm, 1)} keV{chosen}" if peak.fixed
                                    else f"{error(peak.fwhm, peak.fwhm_error, 1)} keV")
        self.values["resolution"].setText("–" if peak.fixed else f"{number(peak.resolution, 1)}%")
        self.values["area"].setText(error(peak.area, peak.area_error))
        self.values["rate"].setText("–" if not time else f"{error(peak.area / time, peak.area_error / time, 3)} cps")
        limit = tr("{n} counts", n=number(peak.limit))
        self.values["limit"].setText(f"{limit} · {number(peak.limit / time, 3)} cps" if time else limit)
        poor = fit.chi2 > POOR_CHI2
        self.values["chi2"].setText(number(fit.chi2, 2) + (f' <span style="color:{C_PEAK}">{tr("poor")}</span>' if poor else ""))

    # --- What the user does ---
    def _on_row(self):
        rows = self.table.selectionModel().selectedRows()
        if rows and rows[0].row() != self.current:
            self.current = rows[0].row()
            self._draw_regions()
            self._draw_fit()

    def _on_dragged(self):
        low, high = self._movable.getRegion()
        i = self.rows[self.current][0]
        region = Region(float(low), float(high), self.regions[i].target)
        if (region.low, region.high) == (self.regions[i].low, self.regions[i].high):
            return
        self.automatic = False
        self.regions[i] = region
        self._sort(region)
        self.refresh()

    def _on_click(self, event):
        if self.analysis is None or event.button() != Qt.MouseButton.LeftButton:
            return
        box = self.plot.getViewBox()
        if not box.sceneBoundingRect().contains(event.scenePos()):
            return
        energy = float(box.mapSceneToView(event.scenePos()).x())
        if self.adding:
            self.add_region(energy)
            return
        inside = [r for r, (i, _) in enumerate(self.rows) if self.regions[i].low <= energy <= self.regions[i].high]
        if inside:
            self.table.selectRow(min(inside, key=lambda r: abs(self._energy(r) - energy)))

    def add_region(self, energy):
        """Measure at `energy`. If it overlaps another region, they become one: close peaks have to be fitted together."""
        self._set_adding(False)
        region = around(max(energy, 0.0))
        region.high = min(region.high, float(self.analysis.energies[-1]))
        if region.high <= region.low:
            return
        for other in [r for r in self.regions if r.target is None and r.low < region.high and region.low < r.high]:
            region.low, region.high = min(region.low, other.low), max(region.high, other.high)
            self.regions.remove(other)
        region.target = energy
        self.automatic = False
        self.regions.append(region)
        self._sort(region)
        self.refresh()

    def _sort(self, chosen):
        """Order the regions by energy and use `chosen`."""
        self.regions.sort(key=lambda r: r.low + r.high)
        index = next(i for i, r in enumerate(self.regions) if r is chosen)
        # `refresh` keeps the peak nearest to the one in use, so this has to be it
        self.fits = []
        self.rows = [(index, None)]
        self.current = 0

    def remove_current(self):
        if not self.rows:
            return
        self.automatic = False
        i, j = self.rows[self.current]
        if j is not None and self.fits[i].peaks[j].fixed and len(self.fits[i].peaks) > 1:
            self.regions[i].target = None  # added to the region of other peaks, which stay
        else:
            del self.regions[i]
        self.rows, row = [], self.current
        self.current = row
        self.refresh()

    def find_automatically(self):
        self.automatic = True
        self.refresh()

    def _set_adding(self, on):
        self.adding = on and self.analysis is not None
        self.btn_add.setText(tr("Cancel") if self.adding else tr("Add region"))
        self.lbl_hint.setText(tr("Click on the spectrum, at the energy that you want to measure.") if self.adding else
                              tr("Drag the edges of the orange region to change it."))
        self.plot.setCursor(Qt.CursorShape.CrossCursor if self.adding else Qt.CursorShape.ArrowCursor)

    def save_csv(self, path):
        rows = [(self.fits[i], self.fits[i].peaks[j], self._line(self.fits[i].peaks[j]))
                for i, j in self.rows if j is not None]
        write_csv(path, rows, self.analysis.live_time_s)

    def retranslate(self):
        self.texts.refresh()
        self._set_adding(self.adding)
        self.refresh()
