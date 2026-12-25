"""Quality control: control charts of the energy, the resolution and the counts of a check source."""
import time
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from gammanet import quality as qc, theme
from gammanet.activity import SOURCES
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.plots import faded, graph_plot
from gammanet.widgets import EmptyPage, dim_label, make_table, set_row



def state_color(state):
    return {qc.WARN: theme.S_WARN[2], qc.DRIFTING: theme.S_WARN[2], qc.BAD: theme.C_ALARM}.get(state, theme.C_ACCENT)
ORDER = (qc.OK, qc.FEW, qc.WARN, qc.DRIFTING, qc.BAD)   # the worst at the end


def date_text(when):
    return f"{datetime.fromtimestamp(when):%Y-%m-%d %H:%M}"


class QualityPage(QWidget):
    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.sample = None
        self.checks = None      # loaded the first time
        self.shown = []         # those of the source and detector in use, by date

        self.btn_first = self.texts.label(QPushButton(), "Add the spectrum on screen")
        self.btn_first.setObjectName("btnPrimary")
        self.empty = EmptyPage(self.btn_first)

        # On the left: one chart for each quantity
        left = QWidget()
        charts = QVBoxLayout(left)
        charts.setContentsMargins(0, 0, 0, 0)
        charts.setSpacing(4)
        title = self.texts.label(QLabel(), "Quality control")
        title.setObjectName("regionsTitle")
        charts.addWidget(title)
        self.charts = {}
        for quantity, name in zip(qc.QUANTITIES, ("Energy (keV)", "Resolution (%)", "Net cps")):
            plot = graph_plot(self.texts)
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            bands = [pg.LinearRegionItem(orientation="horizontal", movable=False, pen=pg.mkPen(None)) for _ in range(2)]
            for band in bands:
                band.setZValue(-5)
                plot.addItem(band, ignoreBounds=True)
            mean = pg.InfiniteLine(angle=0)
            line = plot.plot()
            bars = pg.ErrorBarItem(x=np.zeros(1), y=np.zeros(1), height=np.zeros(1), beam=0.12)
            points = pg.ScatterPlotItem(size=9, pen=None)
            for item in (mean, bars, points):
                plot.addItem(item)
            self.texts.bind(lambda text, plot=plot: plot.setLabel("left", text, color=theme.C_TEXT_DIM), name)
            charts.addWidget(plot, stretch=1)
            self.charts[quantity] = (plot, bands, mean, line, bars, points)
        self.texts.paint(self._paint)
        self.texts.bind(lambda text: self.charts["rate"][0].setLabel("bottom", text, color=theme.C_TEXT_DIM), "Measurement number")
        charts.addWidget(self.texts.label(
            dim_label(), "Line: mean of the measurements. Green up to 2 sigmas, yellow up to 3. The counts are corrected for the decay of the source."))

        # On the right: the source and its measurements
        right = QWidget()
        right.setFixedWidth(430)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(10)
        panel = self.texts.label(QLabel(), "Check source")
        panel.setObjectName("panelTitle")
        side.addWidget(panel)
        self.cmb_series = QComboBox()
        self.cmb_series.currentIndexChanged.connect(self._show)
        side.addWidget(self.cmb_series)
        self.lbl_state = QLabel(wordWrap=True)
        side.addWidget(self.lbl_state)
        self.table = make_table((("No.", 44), ("Date", 0), ("Energy", 70), ("Resol.", 70), ("Cps", 74)), self.texts)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        side.addWidget(self.table, stretch=1)
        buttons = QHBoxLayout()
        self.btn_add = self.texts.label(QPushButton(), "Add the spectrum on screen")
        self.btn_add.setObjectName("btnPrimary")
        self.btn_remove = self.texts.label(QPushButton(), "Remove")
        self.btn_remove.clicked.connect(self.remove_selected)
        for btn in (self.btn_first, self.btn_add):
            btn.clicked.connect(self.add)
        for btn in (self.btn_first, self.btn_add, self.btn_remove):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        buttons.addWidget(self.btn_add)
        buttons.addWidget(self.btn_remove)
        buttons.addStretch()
        side.addLayout(buttons)
        side.addWidget(self.texts.label(
            dim_label(), "Always measure the same source, in the same place and for about the same time. The energy also changes with the "
                         "temperature: let the detector settle first."))

        full = QWidget()
        layout = QHBoxLayout(full)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)
        layout.addWidget(left, stretch=1)
        layout.addWidget(right)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(full)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)

    def _paint(self):
        for _, bands, mean, line, bars, _ in self.charts.values():
            for band, color, alpha in zip(bands, (theme.S_WARN[1], theme.S_OK[1]), (55, 85)):
                band.setBrush(pg.mkBrush(faded(color, alpha)))
            mean.setPen(pg.mkPen(theme.S_OK[2], width=1.4))
            line.setPen(pg.mkPen(faded(theme.C_ACCENT, 120), width=1.2))
            bars.setOpts(pen=pg.mkPen(theme.C_TEXT_DIM))

    # --- Data ---
    def show_sample(self, sample):
        """The spectrum on screen, or None. It is only used when the user adds it."""
        self.sample = sample
        if self.checks is None:
            self.checks = qc.load_checks()
            self._list(self.checks[-1] if self.checks else None)
        else:
            self._show()

    def _list(self, current):
        """Fill the list of series, and use that of the check `current`."""
        self.series = list(dict.fromkeys((c.serial, c.source) for c in self.checks))
        with QSignalBlocker(self.cmb_series):
            self.cmb_series.clear()
            for serial, source in self.series:
                self.cmb_series.addItem(f"{label_name(source)} · {serial or tr('Unknown detector')}")
            if current is not None:
                self.cmb_series.setCurrentIndex(self.series.index((current.serial, current.source)))
        self._show()

    def _show(self):
        index = self.cmb_series.currentIndex()
        self.stack.setCurrentIndex(1 if self.checks else 0)
        can_add = self.sample is not None and bool(self.sample.live_time_s)
        self.btn_add.setEnabled(can_add)
        self.btn_first.setVisible(can_add)
        if not self.checks:
            self.empty.show_text(tr("Stability of the detector"), tr(
                "Measure the same source now and then, in the same place, and add each spectrum here. GammaNet follows its energy, its "
                "resolution and its counts, and tells you when something changes. Cs-137 is the usual one, but any with a clear peak will do."))
            return
        self.shown = [c for c in self.checks if (c.serial, c.source) == self.series[index]]
        states = {}
        for quantity in qc.QUANTITIES:
            y, e = qc.values(self.shown, quantity)
            states[quantity] = qc.judge(y, e)
            self._draw(quantity, y, e, states[quantity])
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(self.shown))
            for row, i in enumerate(reversed(range(len(self.shown)))):
                c = self.shown[i]
                set_row(self.table, row, (str(i + 1), date_text(c.when), number(c.energy, 1), f"{number(c.resolution, 2)}%", number(c.rate, 2)), i)
                for col, quantity in enumerate(qc.QUANTITIES, 2):
                    state = states[quantity][i]
                    if state not in (qc.OK, qc.FEW):
                        self.table.item(row, col).setForeground(QColor(state_color(state)))
        self._tell({q: s[-1] for q, s in states.items()})
        self._update_buttons()

    def _draw(self, quantity, y, e, states):
        plot, bands, mean, line, bars, points = self.charts[quantity]
        x = np.arange(1, len(y) + 1)
        good = np.array([s != qc.BAD for s in states])
        known = good.sum() >= qc.MIN_BEFORE
        low, high = float((y - e).min()), float((y + e).max())
        for item in (*bands, mean):
            item.setVisible(bool(known))
        if known:
            middle, sigma = qc.limits(y[good], e[good])
            bands[0].setRegion((middle - qc.ACTION * sigma, middle + qc.ACTION * sigma))
            bands[1].setRegion((middle - qc.WARNING * sigma, middle + qc.WARNING * sigma))
            mean.setValue(middle)
            low, high = min(low, middle - 3.4 * sigma), max(high, middle + 3.4 * sigma)
        line.setData(x, y)
        bars.setData(x=x, y=y, height=2 * e)
        points.setData(x, y, brush=[pg.mkBrush(state_color(s)) for s in states])
        margin = 0.06 * max(high - low, 1e-6)
        plot.setYRange(low - margin, high + margin, padding=0)
        plot.setXRange(0.5, max(len(y), 10) + 0.5, padding=0)

    def _tell(self, last):
        names = {"energy": tr("energy"), "resolution": tr("resolution"), "rate": tr("counts")}
        worst = max(last.values(), key=ORDER.index)
        which = ", ".join(names[q] for q, state in last.items() if state == worst)
        self.lbl_state.setText({
            qc.OK: tr("In control: the last measurement is within 2σ of the mean."),
            qc.FEW: tr("{n} more measurements are needed to know what is normal.", n=max(1, qc.MIN_BEFORE + 1 - len(self.shown))),
            qc.WARN: tr("A bit far from the usual: {which}. One in 20 is, by chance. Repeat it.", which=which),
            qc.DRIFTING: tr("Slow drift: {which}. The last {n} are on the same side of the mean.", which=which, n=qc.DRIFT),
            qc.BAD: tr("Something has changed: {which}. Check the place of the source, the temperature and the calibration.", which=which),
        }[worst])
        self.lbl_state.setStyleSheet(f"color: {theme.S_OK[2] if worst == qc.OK else state_color(worst) if worst != qc.FEW else theme.C_TEXT_DIM}; font-weight: 600;")

    # --- What the user does ---
    def _source(self):
        """Known source of the spectrum on screen: that of the list, if it was identified or nothing was; or None."""
        known = [label for label in self.sample.labels if label in SOURCES]
        index = self.cmb_series.currentIndex()
        current = self.series[index][1] if self.checks and index >= 0 else None
        if current and (current in known or not known):
            return current
        return known[0] if known else None

    def add(self):
        s, title = self.sample, tr("Quality control")
        source = self._source()
        if source is None:
            QMessageBox.information(self, title, tr("GammaNet has not identified a source with a line to follow in this spectrum."))
            return
        when = time.time() if s.live or s.measured_at is None else s.measured_at
        if any(c.serial == s.serial and c.source == source and abs(c.when - when) < 1 for c in self.checks):
            QMessageBox.information(self, title, tr("This spectrum was already added."))
            return
        check = qc.measure(source, s.serial, when, s.energies, s.counts, s.live_time_s, s.background, s.bg_scale)
        if check is None:
            QMessageBox.information(self, title, tr("The line of {source} at {energy} keV is not clear enough. Measure for longer or nearer.",
                                                    source=label_name(source), energy=number(qc.line_of(source))))
            return
        self._store(sorted(self.checks + [check], key=lambda c: c.when), check)

    def _selected(self):
        rows = self.table.selectionModel().selectedRows()
        return self.shown[self.table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole)] if rows else None

    def remove_selected(self):
        chosen = self._selected()
        if chosen is None:
            return
        question = tr("Remove the measurement of {date} from the quality control?", date=date_text(chosen.when))
        if QMessageBox.question(self, tr("Quality control"), question) == QMessageBox.StandardButton.Yes:
            rest = [c for c in self.checks if c is not chosen]
            same = [c for c in rest if (c.serial, c.source) == (chosen.serial, chosen.source)]
            self._store(rest, (same or rest or [None])[-1])

    def _store(self, checks, current):
        """Write them first: if it fails, nothing changes."""
        try:
            qc.save_checks(checks)
        except OSError as e:
            QMessageBox.critical(self, tr("Quality control"), str(e))
            return
        self.checks = checks
        self._list(current)

    def _update_buttons(self):
        self.btn_remove.setEnabled(self._selected() is not None)

    def can_save(self):
        return bool(self.checks)

    def save_csv(self, path):
        qc.write_csv(path, self.shown, date_text)

    def retranslate(self):
        self.texts.refresh()
        if self.checks is not None:
            self._list(self.shown[-1] if self.shown and self.checks else None)
