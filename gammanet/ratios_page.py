"""Isotope ratios: time since thorium was purified and enrichment of uranium, from the spectrum on screen."""
import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QStackedWidget, QVBoxLayout, QWidget

from gammanet import ratios as rat, theme
from gammanet.composition import Shapes
from gammanet.i18n import Texts, number, tr
from gammanet.paths import RATIOS_PATH, SHAPES_PATH
from gammanet.plots import StackPlot, faded, graph_plot, last_kev, legend, lighter
from gammanet.summary_page import Facts, restyle
from gammanet.widgets import EmptyPage, dim_label

LIVE_S = 15.0           # between two fits of a live measurement, at least
NAMES = {rat.THORIUM: ("Ra-228", "Th-228"), rat.URANIUM: ("U-238", "U-235")}
CURVE_YEARS = 40.0


def years_text(ages):
    """The ranges of thorium_ages() in words."""
    out = []
    for first, last in ages:
        first_text = number(first, 1 if first < 10 else 0)
        if last is None:
            out.append(tr("more than {years} years", years=first_text) if first else tr("any"))
        elif first == 0:
            out.append(tr("less than {years} years", years=number(last, 1 if last < 10 else 0)))
        else:
            out.append(tr("{first}–{last} years", first=first_text, last=number(last, 1 if last < 10 else 0)))
    return f" {tr('or')} ".join(out)


class RatiosPage(QWidget):
    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.pairs = None        # read the first time that they are needed
        self.sample = self.result = None
        self._labels, self._last = None, 0.0
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self.refresh)
        self.empty = EmptyPage()

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        header = QHBoxLayout()
        title, self.lbl_fit, self.legend = self.texts.label(QLabel(objectName="regionsTitle"), "Isotope ratios"), QLabel(objectName="level"), QLabel(objectName="dim")
        header.setSpacing(12)
        for widget in (title, self.lbl_fit):
            header.addWidget(widget)
        header.addStretch()
        header.addWidget(self.legend)
        left_layout.addLayout(header)
        self.graph = StackPlot(self.texts)
        left_layout.addWidget(self.graph, stretch=1)

        right = QWidget()
        right.setFixedWidth(400)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(9)
        self.cmb_kind = QComboBox()
        for kind, text in ((rat.THORIUM, "Thorium: Th-228 / Ra-228"), (rat.URANIUM, "Purified uranium: U-235 / U-238")):
            self.cmb_kind.addItem("", kind)
            self.texts.bind(lambda text, row=self.cmb_kind.count() - 1: self.cmb_kind.setItemText(row, text), text)
        self.cmb_kind.currentIndexChanged.connect(self.refresh)
        side.addWidget(self.cmb_kind)
        self.lbl_name, self.lbl_value = QLabel(objectName="metricTitle"), QLabel(objectName="resultTitle", wordWrap=True)
        side.addWidget(self.lbl_name)
        side.addWidget(self.lbl_value)
        self.facts = Facts()
        side.addWidget(self.facts)
        self.box = QFrame(objectName="conclusion")
        inside = QVBoxLayout(self.box)
        inside.setContentsMargins(14, 11, 14, 12)
        self.lbl_state, self.lbl_text = QLabel(objectName="conclusionTitle"), QLabel(wordWrap=True)
        inside.addWidget(self.lbl_state)
        inside.addWidget(self.lbl_text)
        side.addWidget(self.box)
        self.curve = graph_plot(self.texts)
        self.curve.hideButtons()
        self.curve.setMouseEnabled(x=False, y=False)
        self.curve.setFixedHeight(210)
        years = np.arange(0.4, CURVE_YEARS, 0.1)
        self.band = pg.LinearRegionItem(orientation="horizontal", movable=False, pen=pg.mkPen(None))
        self.curve.addItem(self.band)
        self.model = self.curve.plot(years, rat.thorium_ratio(years))
        self.level = pg.InfiniteLine(angle=0)
        self.curve.addItem(self.level)
        self.texts.paint(self._paint)
        self.curve.setXRange(0, CURVE_YEARS, padding=0)
        self.curve.setYRange(0, 2.2, padding=0)
        self.texts.bind(lambda text: self.curve.setLabel("bottom", text, color=theme.C_TEXT_DIM), "Years since the purification")
        self.texts.bind(lambda text: self.curve.setLabel("left", text, color=theme.C_TEXT_DIM), "Th-228 / Ra-228")
        side.addWidget(self.curve)
        side.addStretch()
        self.lbl_note = dim_label()
        side.addWidget(self.lbl_note)

        full = QWidget()
        layout = QHBoxLayout(full)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(24)
        layout.addWidget(left, stretch=1)
        layout.addWidget(right)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(full)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.stack)
        self._draw()

    def _paint(self):
        self.band.setBrush(pg.mkBrush(faded(theme.C_ACCENT, 45)))
        self.model.setPen(pg.mkPen(theme.C_SOURCES[1], width=2))
        self.level.setPen(pg.mkPen(theme.C_ACCENT, width=1.6))

    # --- Data ---
    @property
    def kind(self):
        return self.cmb_kind.currentData()

    def show_sample(self, sample):
        """New data of the same spectrum or another one. None leaves the page empty."""
        self.sample = sample
        labels = None if sample is None else sample.labels
        same, self._labels = labels == self._labels, labels
        if sample is not None and not same:    # that of the result, until the user chooses another
            kind = next((rat.KIND_OF[label] for label in labels if label in rat.KIND_OF), None)
            if kind:
                self.cmb_kind.blockSignals(True)
                self.cmb_kind.setCurrentIndex(self.cmb_kind.findData(kind))
                self.cmb_kind.blockSignals(False)
        wait = LIVE_S - (time.monotonic() - self._last)
        if sample is not None and sample.live and same and self.result is not None and wait > 0:
            if not self._timer.isActive():
                self._timer.start(int(1000 * wait))
            return
        self.refresh()

    def _ready(self):
        s = self.sample
        return s is not None and s.background is not None and any(label in rat.KIND_OF for label in s.labels)

    def refresh(self):
        """Fit again and draw everything."""
        self._timer.stop()
        self.result = None
        if self._ready():
            if self.pairs is None:
                self.pairs = rat.Pairs(RATIOS_PATH, Shapes(SHAPES_PATH))
            s = self.sample
            others = [label for label in s.labels if rat.KIND_OF.get(label) != self.kind]
            self.result = self.pairs.fit(self.kind, s.energies, s.counts, s.background, s.bg_scale, s.serial, others)
            self._last = time.monotonic()
        self._draw()

    # --- Drawing ---
    def _draw(self):
        s, r = self.sample, self.result
        self.stack.setCurrentIndex(0 if r is None else 1)
        if r is None:
            self.empty.show_text(*self._what_it_needs())
            return
        colors = [lighter(theme.C_BACKGROUND, 0.6), lighter(theme.C_BACKGROUND, 0.2), lighter(theme.C_SOURCES[0]), lighter(theme.C_SOURCES[1])]
        names = [tr("Background"), tr("Other radionuclides"), *NAMES[r.kind]]
        parts = [part for part in zip((r.background, r.others, r.first, r.second), colors, names) if part[0].any()]
        self.graph.show_parts(r.edges, r.counts, [part[:2] for part in parts], last_kev(s.energies, s.counts), r.residuals)
        self.legend.setText(legend([(name, color) for _, color, name in parts][::-1]))
        self.lbl_fit.setText(tr("Poor fit") if r.poor else tr("Acceptable fit"))
        restyle(self.lbl_fit, "medium" if r.poor else "high")
        thorium = r.kind == rat.THORIUM
        self.curve.setVisible(thorium)
        ratio = f"{number(r.value, 3 if r.value < 0.1 else 2)} ± {number(r.error, 3 if r.value < 0.1 else 2)}"
        rows = [(tr("Activity ratio {pair}", pair="Th-228 / Ra-228" if thorium else "U-235 / U-238"), ratio, ""),
                ("χ²/ν", number(r.chi2, 2), "warn" if r.poor else "ok")]
        state, title = "ok", ""
        if thorium:
            self.level.setValue(r.value)
            self.band.setRegion((r.value - 2 * r.error, r.value + 2 * r.error))
            ages = rat.thorium_ages(r.value, r.error)
            self.lbl_name.setText(tr("Time since the last chemical purification (2σ)"))
            self.lbl_value.setText(years_text(ages) if ages else tr("Not consistent"))
            title = tr("Model age") if ages else tr("Not consistent with purified thorium")
            text = (tr("After the purification, Ra-228 grows back with its half-life of 5.75 years, while Th-228 first decays and then follows it. "
                       "Two ages can give the same ratio.") if ages else
                    tr("No age gives this ratio: the thorium may come from a mineral, or have lost or gained radium."))
            state = "ok" if ages else "warn"
            self.lbl_note.setText(tr("It is assumed that the thorium was in equilibrium when it was purified, and that nothing has been added or taken away since."))
        else:
            percent, error = float(rat.uranium_percent(r.value)), float(rat.uranium_percent(r.error))
            self.lbl_name.setText(tr("U-235 abundance (by mass)"))
            self.lbl_value.setText(f"{number(percent, 2)} ± {number(error, 2)}%" if r.seen else f"< {number(percent + 2 * error, 2)}%")
            rows.append((tr("Natural uranium"), f"{number(rat.NATURAL_PERCENT, 3)}%", ""))
            title = (tr("Compatible with natural uranium") if abs(percent - rat.NATURAL_PERCENT) <= 2 * error else
                     tr("Compatible with depleted uranium") if percent < rat.NATURAL_PERCENT else tr("Compatible with enriched uranium"))
            text = tr("At two standard deviations. It is not a certified assay: the self-absorption of the sample changes the result.")
            self.lbl_note.setText(tr("It is only valid for uranium without radium, whose 186 keV line overlaps the one of U-235."))
        if r.poor:
            state = "warn"
            text = tr("The model does not reproduce the spectrum well, so the real error is larger than the one shown.") + " " + text
        self.lbl_state.setText(title)
        self.lbl_text.setText(text)
        for widget in (self.box, self.lbl_state):
            restyle(widget, state)
        self.facts.show_rows(rows)

    def _what_it_needs(self):
        s = self.sample
        if s is None:
            return tr("No spectrum yet"), tr("Connect the Radiacode over USB, open a saved spectrum or start a simulation.")
        if not any(label in rat.KIND_OF for label in s.labels):
            return (tr("No thorium or purified uranium identified"),
                    tr("This page dates thorium from Th-228 / Ra-228 and estimates the enrichment of uranium without radium from U-235 / U-238."))
        if s.background is None:
            return (tr("Background not available"),
                    tr("To know what the sample adds, measure your background or load it from a file, in Analysis."))
        return tr("Insufficient statistics"), tr("The ratio is calculated when there are more counts above the background.")

    def retranslate(self):
        self.texts.refresh()
        self._draw()
