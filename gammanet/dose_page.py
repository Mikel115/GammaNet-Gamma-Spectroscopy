"""Shielding and dose: dose rate at a distance from a source, and what each material takes off."""
import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from gammanet.activity_page import duration
from gammanet.dose import BACKGROUND, LEAST, PUBLIC_LIMIT, Shields
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.paths import SHIELDS_PATH
from gammanet.plots import graph_plot
from gammanet import theme
from gammanet.widgets import dim_label, make_table, set_row

UNITS = (("Bq", 1.0), ("kBq", 1e3), ("MBq", 1e6), ("nCi", 37.0), ("µCi", 3.7e4), ("mCi", 3.7e7))
YEAR_S = 365.2422 * 86400
POINTS = 160      # of the curve


def dose_text(rate):
    """A dose rate with three significant digits and its unit."""
    factor, unit = next(((f, u) for f, u in ((1e-3, "mSv/h"), (1.0, "µSv/h")) if rate * f >= 1), (1e3, "nSv/h"))
    value = rate * factor
    if 0 < value < 0.01:
        return f"< {number(0.01, 2)} nSv/h"
    return f"{number(value, max(0, 2 - math.floor(math.log10(value))) if value > 0 else 0)} {unit}"


def thickness_text(cm):
    if cm is None:
        return "–"
    if cm <= 0:
        return tr("none")
    value, unit = (cm * 10, "mm") if cm < 1 else (cm, "cm") if cm < 100 else (cm / 100, "m")
    if value < 0.01:
        return f"< {number(0.01, 2)} mm"
    return f"{number(value, max(0, 1 - math.floor(math.log10(value))))} {unit}"


def percent_text(share):
    if share < LEAST:
        return f"< {number(100 * LEAST, 2)}%"
    return f"{number(100 * share, 1 if share > 0.1 else 2)}%"


class DosePage(QWidget):
    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.shields = None        # read the first time that the page is shown
        self.materials = []
        self.measured = {}         # source -> Bq, of the spectrum on screen
        self.rates = None          # µSv/h without and with the shield

        # On the left: the dose for each thickness, and all the materials
        left = QVBoxLayout()
        self.lbl_title = QLabel(objectName="regionsTitle")
        left.addWidget(self.lbl_title)
        self.plot = graph_plot(self.texts)
        self.plot.hideButtons()
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setLogMode(x=False, y=True)
        self.curve = self.plot.plot()
        self.target_line = pg.InfiniteLine(angle=0)
        self.natural_line = pg.InfiniteLine(angle=0)
        self.marker = pg.ScatterPlotItem(size=11)
        self.lbl_target, self.lbl_natural = pg.TextItem(anchor=(1, 1)), pg.TextItem(anchor=(1, 0))
        for item in (self.target_line, self.natural_line, self.marker, self.lbl_target, self.lbl_natural):
            self.plot.addItem(item, ignoreBounds=True)
            item.setZValue(5)
        self.texts.paint(self._paint)
        self.texts.bind(lambda text: self.plot.setLabel("left", text, color=theme.C_TEXT_DIM), "Dose rate (µSv/h)")
        left.addWidget(self.plot, stretch=1)
        left.addWidget(self._title("Attenuation by material"))
        self.table = make_table((("Material", 0), ("Half-value layer", 130), ("Tenth-value layer", 130), ("For the target", 130), ("Areal density", 150)), self.texts)
        self.table.setFixedHeight(345)
        self.table.itemSelectionChanged.connect(self._on_row)
        left.addWidget(self.table)

        # On the right: the source, the shield and the result
        right = QWidget()
        right.setFixedWidth(400)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(9)
        side.addWidget(self._title("Source and shield"))
        form = QGridLayout()
        form.setColumnStretch(1, 1)
        form.setVerticalSpacing(8)
        self.cmb_source, self.cmb_unit, self.cmb_material = QComboBox(), QComboBox(), QComboBox()
        self.cmb_source.setMaxVisibleItems(20)
        for unit, size in UNITS:
            self.cmb_unit.addItem(unit, size)
        self.cmb_unit.setCurrentIndex(1)
        self.spin_activity = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=1e6, value=100.0)
        self.spin_distance = QDoubleSpinBox(decimals=1, minimum=1.0, maximum=10000.0, value=30.0, suffix=" cm")
        self.spin_thickness = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=10000.0, value=10.0, suffix=" mm")
        self.spin_target = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=1e5, value=BACKGROUND, suffix=" µSv/h")
        activity = QHBoxLayout()
        activity.addWidget(self.spin_activity, stretch=1)
        activity.addWidget(self.cmb_unit)
        for row, (name, field) in enumerate((("Source", self.cmb_source), ("Activity", activity), ("Distance", self.spin_distance),
                                             ("Material", self.cmb_material), ("Thickness", self.spin_thickness),
                                             ("Target", self.spin_target))):
            form.addWidget(self.texts.label(QLabel(), name), row, 0)
            (form.addLayout if isinstance(field, QHBoxLayout) else form.addWidget)(field, row, 1)
        side.addLayout(form)
        self.btn_measured = self.texts.label(QPushButton(), "Use the measured activity")
        self.btn_measured.clicked.connect(self._use_measured)
        side.addWidget(self.btn_measured)
        side.addSpacing(6)
        side.addWidget(self._title("Ambient dose equivalent rate, H*(10)"))
        self.lbl_rate = QLabel(objectName="regionsTitle")
        side.addWidget(self.lbl_rate)
        self.lbl_thick = self.texts.label(QLabel(wordWrap=True), "The shield does not fit: it is thicker than the distance.")
        self.texts.paint(lambda: self.lbl_thick.setStyleSheet(f"color: {theme.C_PEAK};"))
        side.addWidget(self.lbl_thick)
        facts, self.values = QGridLayout(), {}
        facts.setColumnStretch(1, 1)
        facts.setVerticalSpacing(7)
        for row, (key, name) in enumerate((("without", "Unshielded"), ("through", "Transmission"),
                                           ("natural", "Relative to the natural background"), ("limit", "Time to reach 1 mSv"))):
            label = self.texts.label(QLabel(), name)
            label.setObjectName("dim")
            self.values[key] = QLabel()
            facts.addWidget(label, row, 0)
            facts.addWidget(self.values[key], row, 1)
        side.addLayout(facts)
        side.addStretch()
        side.addWidget(self.texts.label(
            dim_label(), "It is the dose of the gamma and X-rays of a small source, H*(10), without the natural one. The shield is around the "
                         "source. Betas are not counted: next to the skin, a bare source can give much more. 1 mSv is the yearly limit "
                         "for the public. It is an estimate to learn and to compare, not to decide how to protect somebody."))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)
        layout.addLayout(left, stretch=1)
        layout.addWidget(right)
        for combo in (self.cmb_source, self.cmb_unit, self.cmb_material):
            combo.currentIndexChanged.connect(self.refresh)
        for spin in (self.spin_activity, self.spin_distance, self.spin_thickness, self.spin_target):
            spin.valueChanged.connect(self.refresh)

    def _title(self, text):
        label = self.texts.label(QLabel(), text)
        label.setObjectName("panelTitle")
        return label

    def _paint(self):
        self.curve.setPen(pg.mkPen(theme.C_ACCENT, width=2))
        self.target_line.setPen(pg.mkPen(theme.C_PEAK, width=2, style=Qt.PenStyle.DashLine))
        self.natural_line.setPen(pg.mkPen(theme.C_BACKGROUND, width=2, style=Qt.PenStyle.DotLine))
        self.marker.setBrush(pg.mkBrush(theme.C_PEAK))
        self.marker.setPen(pg.mkPen(theme.C_SURFACE, width=1.5))
        self.lbl_target.setColor(theme.C_PEAK)
        self.lbl_natural.setColor(theme.C_TEXT_DIM)

    # --- Data ---
    def show_activities(self, activities):
        """Becquerels of the sources of the spectrum on screen: {source: Bq}."""
        new = self.shields is None
        if new:
            self.shields = Shields(SHIELDS_PATH)
            self.materials = [name for name in self.shields.materials if name != "Air"]
            for combo, names, first in ((self.cmb_source, self.shields.sources, "Cs-137"), (self.cmb_material, self.materials, "Lead")):
                combo.blockSignals(True)
                for name in names:
                    combo.addItem(label_name(name) if combo is self.cmb_source else tr(name), name)
                combo.setCurrentIndex(names.index(first))
                combo.blockSignals(False)
        measured = {source: value for source, value in activities.items() if source in self.shields.sources and value > 0}
        if new or measured != self.measured:   # a live measurement calls this several times a second
            self.measured = measured
            self.refresh()

    def _use_measured(self):
        source = self.cmb_source.currentData()
        if source not in self.measured:   # the one that gives most dose
            source = max(self.measured, key=lambda name: self.shields.rate(name, self.measured[name], 100.0))
        value = self.measured[source]
        size = next(size for _, size in reversed(UNITS[:3]) if value >= size or size == 1.0)
        self.cmb_source.setCurrentIndex(self.cmb_source.findData(source))
        self.cmb_unit.setCurrentIndex(self.cmb_unit.findData(size))
        self.spin_activity.setValue(value / size)

    def _on_row(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.cmb_material.setCurrentIndex(rows[0].row())

    def refresh(self):
        if self.shields is None:
            return
        s, source, material = self.shields, self.cmb_source.currentData(), self.cmb_material.currentData()
        activity, distance = self.spin_activity.value() * self.cmb_unit.currentData(), self.spin_distance.value()
        cm, target = self.spin_thickness.value() / 10, self.spin_target.value()
        bare = s.rate(source, activity, distance)
        share = s.transmission(source, material, cm, distance)
        rate = bare * share
        self.rates = bare, rate
        self.lbl_thick.setVisible(cm > distance)
        self.btn_measured.setVisible(bool(self.measured))
        self.lbl_title.setText(tr("{source} behind {material}", source=label_name(source), material=tr(material).lower()))
        below = share < LEAST
        self.lbl_rate.setText("–" if not activity else f"< {dose_text(bare * LEAST)}" if below else dose_text(rate))
        self.values["without"].setText(dose_text(bare) if activity else "–")
        self.values["through"].setText(percent_text(share))
        times = rate / BACKGROUND
        self.values["natural"].setText("–" if not activity else tr("{n} times", n=number(times, 0 if times >= 10 else 1)) if times >= 0.05
                                       else tr("less than a twentieth"))
        seconds = PUBLIC_LIMIT / rate * 3600 if rate > 0 else math.inf
        self.values["limit"].setText("–" if not activity else tr("more than a year") if seconds > YEAR_S else duration(seconds))
        self._draw_curve(bare, cm, target, distance)
        self._fill_table(bare, target, distance)

    def _draw_curve(self, bare, cm, target, distance):
        s, source, material = self.shields, self.cmb_source.currentData(), self.cmb_material.currentData()
        ends = [s.thickness(source, material, share, distance) for share in (0.01, target / bare if bare > target else 1.0)]
        longest = max([1.15 * cm, 1.0 * (ends[0] or 0)] + [1.15 * end for end in ends[1:] if end])
        unit, name = (0.1, "mm") if longest < 3 else (1.0, "cm") if longest < 300 else (100.0, "m")
        x = np.linspace(0, longest, POINTS)
        shares = np.array([s.transmission(source, material, v, distance) for v in x])
        seen = shares >= LEAST
        bare = max(bare, 1e-12)
        self.curve.setData(x[seen] / unit, bare * shares[seen])
        share = s.transmission(source, material, cm, distance)
        self.marker.setData([cm / unit] if share >= LEAST else [], [math.log10(bare * share)] if share >= LEAST else [])
        low, high = math.log10(bare * shares[seen].min()), math.log10(bare)
        margin = 0.06 * (high - low) + 0.05
        self.plot.setXRange(0, longest / unit, padding=0.01)
        self.plot.setYRange(low - margin, high + margin, padding=0)
        self.plot.setLabel("bottom", f"{tr('Thickness')} ({name})", color=theme.C_TEXT_DIM)
        apart = abs(target - BACKGROUND) > 1e-9
        for line, label, value, text, shown in (
                (self.target_line, self.lbl_target, target, tr("Target"), True),
                (self.natural_line, self.lbl_natural, BACKGROUND, tr("Typical natural background"), apart)):
            y = math.log10(value)
            shown = shown and low - margin < y < high + margin
            line.setVisible(shown)
            label.setVisible(shown)
            line.setValue(y)
            label.setText(text)
            label.setPos(longest / unit, y)

    def _fill_table(self, bare, target, distance):
        s, source = self.shields, self.cmb_source.currentData()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.materials))
        for row, material in enumerate(self.materials):
            half, tenth = (s.thickness(source, material, share, distance) for share in (0.5, 0.1))
            needed = s.thickness(source, material, target / bare, distance) if bare > 0 else 0.0
            weight = "–" if not needed else f"{number(needed * s.density[material] * 10, 0 if needed * s.density[material] >= 1 else 1)} kg/m²"
            set_row(self.table, row, (tr(material), thickness_text(half), thickness_text(tenth), thickness_text(needed), weight))
        self.table.selectRow(self.cmb_material.currentIndex())
        self.table.blockSignals(False)

    def retranslate(self):
        self.texts.refresh()
        for i in range(self.cmb_source.count()):
            self.cmb_source.setItemText(i, label_name(self.cmb_source.itemData(i)))
        for i in range(self.cmb_material.count()):
            self.cmb_material.setItemText(i, tr(self.cmb_material.itemData(i)))
        self.refresh()
