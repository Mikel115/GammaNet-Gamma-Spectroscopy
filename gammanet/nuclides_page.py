"""Nuclides: the library, by name or by energy, and what the spectrum on screen says of each line of an isotope."""
import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from gammanet import nuclides as nuc, theme
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.isotopes import DECAY_CHAINS
from gammanet.plots import faded, graph_plot
from gammanet.widgets import dim_label, make_table, set_row

LIVE_MS = 2000           # between two calculations of a measurement


def half_life(seconds):
    for unit, size in (("min", nuc.MINUTE), ("h", nuc.HOUR), ("days", nuc.DAY), ("years", nuc.YEAR)):
        if seconds / size < 100 or unit == "years":
            value = seconds / size
            break
    if value >= 1e6:
        return tr("{n} million years", n=number(value / 1e6))
    return f"{number(value, 0 if value >= 1000 else 1 if value >= 10 else 2)} {tr(unit)}"


def state_names():
    return {nuc.SEEN: tr("Detected"), nuc.MISSING: tr("Absent"), nuc.WEAK: tr("Below the detection limit"),
            nuc.SHARED: tr("Excess: another radionuclide"), nuc.UNCLEAR: tr("Interference")}


class NuclidesPage(QWidget):
    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.sample = None
        self.isotope = "Cs-137"
        self.lines = []          # Evidence of the isotope in the spectrum
        self._found = []
        self._items = []
        self._timer = QTimer(self, singleShot=True, interval=LIVE_MS)
        self._timer.timeout.connect(self.refresh)

        # On the left: the spectrum with the lines, and what it says of each one
        left = QVBoxLayout()
        header = QHBoxLayout()
        self.lbl_title, self.lbl_state = QLabel(), QLabel()
        self.lbl_title.setObjectName("regionsTitle")
        self.lbl_state.setObjectName("level")
        self.chk_log = self.texts.label(QCheckBox(), "Log scale")
        self.chk_log.setChecked(True)
        self.chk_log.toggled.connect(self._draw)
        header.setSpacing(12)
        header.addWidget(self.lbl_title)
        header.addWidget(self.lbl_state)
        header.addStretch()
        header.addWidget(self.chk_log)
        left.addLayout(header)
        self.plot = graph_plot(self.texts)
        self.plot.hideButtons()
        self.plot.setLimits(xMin=0, xMax=3000, minXRange=50)
        self.plot.setXRange(0, 1500, padding=0)
        self.bg_curve = self.plot.plot()
        self.curve = self.plot.plot()
        self.texts.paint(self._paint)
        self.texts.bind(lambda text: self.plot.setLabel("left", text, color=theme.C_TEXT_DIM), "Counts")
        self.texts.bind(lambda text: self.plot.setLabel("bottom", text, color=theme.C_TEXT_DIM), "Energy (keV)")
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.getViewBox().sigRangeChanged.connect(self._place_labels)
        left.addWidget(self.plot, stretch=1)
        left.addWidget(self.texts.label(dim_label(), "Click on a peak to find what it can be. The height of each line is its intensity."))
        panel = self.texts.label(QLabel(), "Gamma lines in the spectrum")
        panel.setObjectName("panelTitle")
        left.addWidget(panel)
        self.lines_table = make_table(
            (("Line (keV)", 100), ("Intensity", 100), ("Net counts", 180), ("Expected", 110), ("Result", 0)), self.texts)
        self.lines_table.setSelectionMode(self.lines_table.SelectionMode.NoSelection)
        self.lines_table.setFixedHeight(222)
        left.addWidget(self.lines_table)

        # On the right: the library
        right = QWidget()
        right.setFixedWidth(400)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(10)
        panel = self.texts.label(QLabel(), "Library")
        panel.setObjectName("panelTitle")
        side.addWidget(panel)
        self.search = QLineEdit(clearButtonEnabled=True)
        self.texts.bind(self.search.setPlaceholderText, "Energy (keV) or radionuclide")
        self.search.textChanged.connect(self._search)
        side.addWidget(self.search)
        self.table = make_table((("Isotope", 0), ("Line (keV)", 100), ("Intensity", 100)), self.texts)
        self.table.itemSelectionChanged.connect(self._on_row)
        side.addWidget(self.table, stretch=1)
        self.lbl_name = QLabel()
        self.lbl_name.setObjectName("regionValue")
        side.addWidget(self.lbl_name)
        self.lbl_facts = QLabel(wordWrap=True)
        side.addWidget(self.lbl_facts)
        self.decay_row = QWidget()
        row = QHBoxLayout(self.decay_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.texts.label(QLabel(), "Decay after"))
        self.spin_time = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=1e6, value=1.0)
        self.cmb_unit = QComboBox()
        for unit, size in (("hours", nuc.HOUR), ("days", nuc.DAY), ("years", nuc.YEAR)):
            self.cmb_unit.addItem("", size)
            self.texts.bind(lambda text, i=self.cmb_unit.count() - 1: self.cmb_unit.setItemText(i, text), unit)
        self.cmb_unit.setCurrentIndex(2)
        self.lbl_left = QLabel()
        for widget in (self.spin_time, self.cmb_unit, self.lbl_left):
            row.addWidget(widget)
        row.addStretch()
        self.spin_time.valueChanged.connect(self._show_decay)
        self.cmb_unit.currentIndexChanged.connect(self._show_decay)
        side.addWidget(self.decay_row)
        side.addWidget(self.texts.label(
            dim_label(), "The intensities are relative to the main line of each isotope. The expected counts come from the "
                         "simulation of your detector, without a shield."))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)
        layout.addLayout(left, stretch=1)
        layout.addWidget(right)
        self._search()

    def _paint(self):
        self.bg_curve.setPen(pg.mkPen(theme.C_BACKGROUND, width=1.2))
        self.bg_curve.setBrush(pg.mkBrush(faded(theme.C_BACKGROUND, 50)))
        self.curve.setPen(pg.mkPen(theme.C_ACCENT, width=1.5))

    # --- Data ---
    def show_sample(self, sample):
        """New data of the same spectrum or another one, or None. The library can be used without any."""
        self.sample = sample
        if sample is not None and sample.live and self.lines:
            if not self._timer.isActive():
                self._timer.start()
            return
        self.refresh()

    def refresh(self):
        self._timer.stop()
        s = self.sample
        self.lines = [] if s is None else nuc.evidence(self.isotope, s.serial, s.energies, s.counts, s.background, s.bg_scale)
        self._draw()

    # --- Library ---
    def _search(self):
        self._found = nuc.search(self.search.text())
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(self._found))
            for row, (isotope, energy, intensity) in enumerate(self._found):
                set_row(self.table, row, (label_name(isotope), number(energy, 1), f"{number(100 * intensity)}%"), isotope)
        names = [isotope for isotope, _, _ in self._found]
        if self.search.text().strip() and names and self.isotope not in names[:1]:
            with QSignalBlocker(self.table):
                self.table.selectRow(0)
            self.show_isotope(names[0])
        elif self.isotope in names:
            with QSignalBlocker(self.table):
                self.table.selectRow(names.index(self.isotope))

    def _on_row(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.show_isotope(self._found[rows[0].row()][0])

    def show_isotope(self, isotope):
        self.isotope = isotope
        self.refresh()

    def _on_click(self, event):
        box = self.plot.getViewBox()
        if event.button() == Qt.MouseButton.LeftButton and box.sceneBoundingRect().contains(event.scenePos()):
            self.search.setText(f"{box.mapSceneToView(event.scenePos()).x():.0f}")

    # --- Drawing ---
    def _draw(self):
        self._draw_plot()
        seen, wanted = nuc.summary(self.lines)
        state = "" if not wanted else "high" if seen == wanted and seen > 1 else "low" if seen <= wanted / 2 else "medium"
        self.lbl_title.setText(label_name(self.isotope))
        self.lbl_state.setVisible(bool(state))
        self.lbl_state.setText(tr("{n} of the {total} detectable lines", n=seen, total=wanted))
        if self.lbl_state.property("state") != state:
            self.lbl_state.setProperty("state", state)
            self.lbl_state.style().unpolish(self.lbl_state)
            self.lbl_state.style().polish(self.lbl_state)
        names = state_names()
        lines = self.lines or [nuc.Evidence(e, i, 0, 0, 0, 0, "") for e, i in sorted(nuc.LINES[self.isotope]) if i >= nuc.MIN_INTENSITY]
        self.lines_table.setRowCount(len(lines))
        for row, line in enumerate(lines):
            measured = "–" if not line.state else (f"{number(line.area)} ± {number(line.error)}" if line.area > 3 * line.error
                                                   else f"< {number(max(line.limit, line.area + 2 * line.error))}")
            set_row(self.lines_table, row, (
                number(line.energy, 1), f"{number(100 * line.intensity)}%", measured,
                number(line.expected) if line.expected > 0 else "–", names.get(line.state, "–")))
            color = {nuc.SEEN: theme.S_OK[2], nuc.MISSING: theme.C_PEAK}.get(line.state)
            if color:
                self.lines_table.item(row, 4).setForeground(QColor(color))
        self._show_facts()

    def _draw_plot(self):
        s, log = self.sample, self.chk_log.isChecked()
        self.plot.setLogMode(x=False, y=log)
        top, floor = 100.0, 0.5 if log else 0.0
        for curve, y in ((self.curve, None if s is None else s.counts), (self.bg_curve, None if s is None else s.background)):
            if y is None:
                curve.setData([], [])
            else:
                extra = {"fillLevel": math.log10(floor) if log else 0.0} if curve is self.bg_curve else {}
                curve.setData(s.energies, np.maximum(y, floor), **extra)
        if s is not None:
            top = max(float(np.max(s.counts)), 1.0)
        low, high = (math.log10(floor), math.log10(top) + 0.5) if log else (0.0, 1.2 * top)
        self.plot.setYRange(low, high, padding=0)
        for _, *items in self._items:
            for item in items:
                self.plot.removeItem(item)
        self._items = []
        for energy, intensity in nuc.LINES[self.isotope]:
            if intensity < nuc.MIN_INTENSITY:
                continue
            height = low + (high - low) * (0.12 + 0.78 * min(intensity, 1.0))
            bar = pg.PlotCurveItem([energy, energy], [low, height], pen=pg.mkPen(theme.C_PEAK, width=2))
            text = pg.TextItem(number(energy), color=theme.C_TEXT, anchor=(0.5, 1))
            text.setPos(energy, height)
            for item in (bar, text):
                self.plot.addItem(item, ignoreBounds=True)
            self._items.append(((energy, intensity), bar, text))
        self._place_labels()

    def _place_labels(self):
        """Only the strongest line has its number where several are too close."""
        box = self.plot.getViewBox()
        width = 38 * box.viewPixelSize()[0]
        shown = []
        for (energy, _), _, text in sorted(self._items, key=lambda item: -item[0][1]):
            text.setVisible(all(abs(energy - other) > width for other in shown))
            if text.isVisible():
                shown.append(energy)

    def _show_facts(self):
        life, origin = nuc.NUCLIDES[self.isotope]
        self.lbl_name.setText(label_name(self.isotope))
        facts = [{
            nuc.NATURAL: tr("Natural."), nuc.FISSION: tr("From nuclear fission: accidents, tests and reactors."),
            nuc.ACTIVATION: tr("Made by neutrons, and used in industry and in calibration sources."),
            nuc.MEDICAL: tr("Used in medicine."), nuc.INDUSTRIAL: tr("Made for industry, detectors and calibration."),
            nuc.ARTEFACT: tr("It is not an isotope: many sources and shields give it."),
        }[origin]]
        chain = next((chain for chain, members in DECAY_CHAINS.items() if self.isotope in members), None)
        if life:
            facts.insert(0, tr("Half-life: {time}.", time=half_life(life)))
        if chain:
            facts.append(tr("Of the series of {isotope}: with its parents, it lasts as long as they do.", isotope=chain))
        if len([1 for _, i in nuc.LINES[self.isotope] if i >= nuc.MIN_INTENSITY]) == 1 and origin != nuc.ARTEFACT:
            facts.append(tr("It only has one line: another isotope with one nearby can be mistaken for it."))
        self.lbl_facts.setText(" ".join(facts))
        self.decay_row.setVisible(bool(life))
        self._show_decay()

    def _show_decay(self):
        if nuc.NUCLIDES[self.isotope][0]:
            percent = 100 * nuc.left(self.isotope, self.spin_time.value() * self.cmb_unit.currentData())
            text = f"< {number(0.01, 2)}" if 0 <= percent < 0.01 else number(percent, 0 if percent >= 99.95 else 1 if percent >= 1 else 2)
            self.lbl_left.setText(tr("{percent}% is left", percent=text))

    def retranslate(self):
        self.texts.refresh()
        self._search()
        self._draw()
