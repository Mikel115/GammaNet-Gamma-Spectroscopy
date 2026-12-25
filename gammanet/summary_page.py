"""Analysis: the result of the spectrum on screen in one page, with its evidence and its quality."""
import time
from dataclasses import dataclass, field

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from gammanet import activity as act, nuclides as nuc, summary, theme
from gammanet.activity_page import amount
from gammanet.composition import LAST_KEV, Shapes, bin_edges, rebin
from gammanet.composition_page import LIMIT_SIGMA, MAX_SOURCES
from gammanet.dose import BACKGROUND, Shields
from gammanet.dose_page import dose_text
from gammanet.i18n import Texts, label_name, number, tr
from gammanet.nuclides_page import half_life
from gammanet.paths import SHAPES_PATH, SHIELDS_PATH
from gammanet.plots import StackPlot, last_kev, legend, lighter
from gammanet.spectrogram_page import clock
from gammanet.verdict import Verdict
from gammanet.widgets import EmptyPage, dim_label, make_table, set_row

LIVE_S = 1.0            # between two analyses of a live measurement, at least. The spectrum and its time follow every reading
LABELS = 7              # peaks with a name in the plot
APART = 0.12            # between two names, of the width of the plot
DOSE_CM = 10.0


@dataclass
class Result:
    """What the main window has already worked out about the spectrum."""
    verdict: Verdict
    title: str
    level: str                      # in words, and "high", "medium", "low" or "beta"
    state: str
    reasons: str
    peaks: list = field(default_factory=list)   # (keV, net height, isotope or empty)
    geometry: object = None         # of the page of the activity


class Facts(QWidget):
    """Rows with a name and a value."""

    def __init__(self):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setVerticalSpacing(7)
        self.grid.setColumnStretch(0, 1)
        self.rows = []

    def show_rows(self, rows):
        """`rows`: (name, value, "" or the state that colours it)."""
        while len(self.rows) < len(rows):
            name, value, line = QLabel(), QLabel(objectName="factValue"), QFrame(objectName="separator")
            line.setFixedHeight(1)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            k = len(self.rows)
            self.grid.addWidget(name, 2 * k, 0)
            self.grid.addWidget(value, 2 * k, 1)
            self.grid.addWidget(line, 2 * k + 1, 0, 1, 2)
            self.rows.append((name, value, line))
        for i, widgets in enumerate(self.rows):
            for widget in widgets:
                widget.setVisible(i < len(rows))
            if i < len(rows):
                widgets[0].setText(rows[i][0])
                widgets[1].setText(rows[i][1])
                restyle(widgets[1], rows[i][2])

    def texts(self):
        return [(name.text(), value.text()) for name, value, _ in self.rows if not name.isHidden()]


def restyle(widget, state):
    if widget.property("state") != state:
        widget.setProperty("state", state)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class SummaryPage(QWidget):
    asked = Signal(str)      # the user wants a function: see Conclusion.action, or "report"

    def __init__(self):
        super().__init__()
        self.texts = Texts()
        self.shapes = self.shields = None      # read the first time that they are needed
        self.sample = self.result = None
        self.measuring_background = False
        self.composition, self.activities, self.evidence = None, {}, []
        self.conclusion = None
        self._last, self._took, self._shown = 0.0, 0.0, None
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self.refresh)

        self.empty = EmptyPage()
        full = QWidget()
        layout = QVBoxLayout(full)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Above: the result and the data of the measurement
        header = QHBoxLayout()
        header.setSpacing(24)
        titles, row = QVBoxLayout(), QHBoxLayout()
        self.lbl_title, self.lbl_level, self.lbl_facts = QLabel(objectName="resultTitle"), QLabel(objectName="level"), dim_label()
        row.setSpacing(12)
        row.addWidget(self.lbl_title)
        row.addWidget(self.lbl_level)
        row.addStretch()
        titles.setSpacing(3)
        titles.addLayout(row)
        titles.addWidget(self.lbl_facts)
        header.addLayout(titles, stretch=1)
        self.values = {}
        for key, name, tip in (("time", "Measurement time", ""), ("rate", "Count rate", ""),
                               ("ratio", "Sample / background", "Count rate of the spectrum over that of your background."),
                               ("chi2", "χ²/ν", "Of the decomposition, by bin. Around 1 or less in a good fit: it includes the error of the simulated shapes.")):
            box = QVBoxLayout()
            box.setSpacing(0)
            title, value = self.texts.label(QLabel(objectName="metricTitle"), name), QLabel(objectName="headerValue")
            for label in (title, value):
                if tip:
                    self.texts.bind(label.setToolTip, tip)
                box.addWidget(label)
            header.addLayout(box)
            self.values[key] = value
        layout.addLayout(header)
        line = QFrame(objectName="separator")
        line.setFixedHeight(1)
        layout.addWidget(line)

        # On the left: the spectrum split into its parts, the residuals and the evidence
        columns = QHBoxLayout()
        columns.setSpacing(24)
        left = QVBoxLayout()
        left.setSpacing(6)
        top = QHBoxLayout()
        self.lbl_plot = self._title("Spectral decomposition")
        self.legend = QLabel(objectName="dim")
        top.addWidget(self.lbl_plot)
        top.addStretch()
        top.addWidget(self.legend)
        left.addLayout(top)
        self.graph = StackPlot(self.texts)
        left.addWidget(self.graph, stretch=1)
        below = QHBoxLayout()
        below.setSpacing(24)
        self.proof, self.quality = Facts(), Facts()
        for title, facts in (("Evidence", self.proof), ("Quality of the acquisition", self.quality)):
            box = QVBoxLayout()
            box.setSpacing(6)
            box.addWidget(self._title(title))
            box.addWidget(facts)
            box.addStretch()
            below.addLayout(box, stretch=1)
        left.addLayout(below)
        columns.addLayout(left, stretch=1)

        # On the right: how much there is, and what it is worth
        right = QWidget()
        right.setFixedWidth(400)
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        side.addWidget(self._title("Quantification"))
        self.table = make_table((("Radionuclide", 0), ("Prob.", 62), ("Fraction", 96), ("Activity", 118)), self.texts)
        self.table.setSelectionMode(self.table.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.addWidget(self.table)
        self.box = QFrame(objectName="conclusion")
        inside = QVBoxLayout(self.box)
        inside.setContentsMargins(14, 11, 14, 12)
        inside.setSpacing(5)
        self.lbl_state, self.lbl_text = QLabel(objectName="conclusionTitle"), QLabel(wordWrap=True)
        inside.addWidget(self.lbl_state)
        inside.addWidget(self.lbl_text)
        buttons = QHBoxLayout()
        self.btn_action, self.btn_report = QPushButton(), self.texts.label(QPushButton(), "PDF report…")
        self.btn_action.clicked.connect(lambda: self.asked.emit(self.conclusion.action))
        self.btn_report.clicked.connect(lambda: self.asked.emit("report"))
        for button in (self.btn_action, self.btn_report):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            buttons.addWidget(button)
        buttons.addStretch()
        inside.addSpacing(4)
        inside.addLayout(buttons)
        side.addWidget(self.box)
        side.addSpacing(6)
        side.addWidget(self._title("Ambient dose equivalent rate, H*(10)"))
        self.dose = Facts()
        side.addWidget(self.dose)
        side.addSpacing(6)
        side.addWidget(self._title("Detailed analysis"))
        links = QGridLayout()
        for i, (name, text) in enumerate((("regions", "Regions"), ("composition", "Composition"), ("activity", "Activity"),
                                          ("nuclides", "Nuclides"))):
            button = self.texts.label(QPushButton(), text)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _=False, name=name: self.asked.emit(name))
            links.addWidget(button, i // 2, i % 2)
        side.addLayout(links)
        side.addStretch()
        columns.addWidget(right)
        layout.addLayout(columns, stretch=1)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(full)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.stack)
        self._draw()

    def _title(self, text):
        label = self.texts.label(QLabel(), text)
        label.setObjectName("panelTitle")
        label.setIndent(0)
        return label

    # --- Data ---
    def show_result(self, sample, result, measuring_background=False):
        """The spectrum on screen and its Result; None leaves the page empty."""
        self.measuring_background = measuring_background
        self.sample, self.result = sample, result
        wait = max(LIVE_S, 10 * self._took) - (time.monotonic() - self._last)
        same = self._shown == (sample is not None and sample.labels)   # another source has to be seen at once
        if sample is not None and sample.live and same and wait > 0:
            if not self._timer.isActive():
                self._timer.start(int(1000 * wait))
            if self.conclusion is not None:
                self._draw_values()
                self._draw_plot()
            return
        self.refresh()

    def refresh(self):
        """Work everything out again and draw it."""
        self._timer.stop()
        s, r = self.sample, self.result
        self.composition, self.activities, self.evidence, self.conclusion = None, {}, [], None
        self._shown = s is not None and s.labels
        if s is not None and r is not None:
            start = time.monotonic()
            if self.shapes is None:
                self.shapes = Shapes(SHAPES_PATH)
            if s.background is not None:
                labels = [label for label in s.labels if label in self.shapes.labels]
                self.composition = self.shapes.fit(s.energies, s.counts, labels, s.background, s.bg_scale, s.serial)
                if r.geometry is not None and s.live_time_s:
                    self.activities = act.activities(
                        [label for label in s.labels if label in act.SOURCES], s.labels, r.geometry,
                        s.energies, s.counts, s.live_time_s, s.background, s.bg_scale)
            if r.verdict.state != "few":
                for label in s.labels:
                    for isotope in nuc.OF_CLASS.get(label, (label,)):
                        lines = nuc.evidence(isotope, *s.spectrum()) if isotope in nuc.LINES else []
                        self.evidence += [(label, line) for line in lines]
            self.conclusion = summary.conclude(r.verdict, self.composition)
            self._last = time.monotonic()
            self._took = self._last - start
        self._draw()

    # --- Drawing ---
    def _draw(self):
        s, r = self.sample, self.result
        self.stack.setCurrentIndex(0 if self.conclusion is None else 1)
        if self.conclusion is None:
            if self.measuring_background:
                self.empty.show_text(tr("Measuring the background"), tr("The analysis starts when the background has been measured."))
                return
            self.empty.show_text(tr("No spectrum yet"), tr("Connect the Radiacode over USB, open a saved spectrum or start a simulation."))
            return
        self.lbl_title.setText(r.title)
        self.lbl_level.setText(r.level)
        self.lbl_level.setVisible(bool(r.level))
        restyle(self.lbl_level, r.state)
        self.lbl_facts.setText(self._data_of_the_isotope() or r.reasons)
        self.values["chi2"].setText(number(self.composition.chi2, 2) if self.composition else "–")
        self._draw_values()
        self._draw_plot()
        self._fill_table()
        self._draw_conclusion()
        self._draw_facts()

    def _draw_values(self):
        s = self.sample
        total, seconds = float(s.counts.sum()), s.live_time_s
        self.values["time"].setText(clock(seconds) if seconds else "–")
        self.values["rate"].setText(f"{number(total / seconds * 60)} cpm" if seconds else "–")
        self.values["ratio"].setText(number(total / s.background.sum(), 2) if s.background is not None and s.background.sum() > 0 else "–")

    def _data_of_the_isotope(self):
        """Origin, half-life and main line, if the result is a single isotope."""
        labels = self.sample.labels
        if len(labels) != 1 or labels[0] not in nuc.NUCLIDES:
            return ""
        seconds, origin = nuc.NUCLIDES[labels[0]]
        words = {nuc.NATURAL: tr("Natural"), nuc.FISSION: tr("Fission product"), nuc.ACTIVATION: tr("Activation product"),
                 nuc.MEDICAL: tr("Medical use"), nuc.INDUSTRIAL: tr("Industrial or calibration source")}
        source = act.SOURCES.get(labels[0])
        line = f"{number(source.lines[0][0], 1)} keV ({number(100 * source.lines[0][1], 1)}%)" if source else f"{number(nuc.LINES[labels[0]][0][0], 1)} keV"
        parts = [words.get(origin, ""), f"T½ = {half_life(seconds)}" if seconds else "", f"Eγ = {line}"]
        return " · ".join(part for part in parts if part)

    def _draw_plot(self):
        s, c = self.sample, self.composition
        if c is not None:
            edges, names = c.edges, [tr("Background")] + [label_name(part.label) for part in c.parts]
            measured = rebin(s.energies, s.counts, edges)
            grown = measured.sum() / c.counts.sum()      # since the last fit, in a live measurement
            parts = [(grown * c.background.curve, lighter(theme.C_BACKGROUND, 0.6))]
            parts += [(grown * part.curve, lighter(theme.C_SOURCES[self._order(part.label)])) for part in c.parts]
        else:   # without a background, just the spectrum
            edges = bin_edges(min(LAST_KEV, float(s.energies[-1])))
            measured, names = rebin(s.energies, s.counts, edges), []
            parts = [(measured, lighter(theme.C_ACCENT, 0.8))]
        self.graph.show_parts(edges, measured, parts, last_kev(s.energies, s.counts), c.residuals if c else None)
        self.legend.setText(legend([(name, color) for name, (_, color) in zip(names, parts)][::-1]))
        placed, (first, last) = [], self.graph.plot.getViewBox().viewRange()[0]
        for energy, _, name in sorted(self.result.peaks, key=lambda peak: -peak[1]):
            if name and len(placed) < LABELS and all(abs(energy - other) > APART * (last - first) for other in placed) and first < energy < last:
                placed.append(energy)
                self.graph.add_label(energy, f'<div style="text-align:center"><b style="color:{theme.C_TEXT}">{name}</b><br>'
                                             f'<span style="color:{theme.C_TEXT_DIM}">{number(energy)} keV</span></div>')

    def _order(self, label):
        return self.sample.labels.index(label) % MAX_SOURCES

    def _fill_table(self):
        c, r = self.composition, self.result
        chances = {f.label: f.probability for f in r.verdict.findings}
        rows = []
        for label in self.sample.labels:
            part = next((p for p in c.parts if p.label == label), None) if c else None
            share = "–"
            if part:
                share = (f"{number(100 * part.counts / c.total)} ± {number(max(1, 100 * part.error / c.total))}%" if part.counts > LIMIT_SIGMA * part.error
                         else f"< {number(100 * (part.counts + LIMIT_SIGMA * part.error) / c.total, 1)}%")
            a = self.activities.get(label)
            activity = (tr("interference") if self.activities and len(self.sample.labels) > 1 else "–") if a is None else amount(a.value, a.error) if a.value is not None else f"< {amount(a.limit)}"
            rows.append((label_name(label), f"{number(chances.get(label, 0))}%", share, activity, lighter(theme.C_SOURCES[self._order(label)])))
        if c is not None:
            rows.append((tr("Background"), "–", f"{number(100 * c.background.counts / c.total)} ± {number(max(1, 100 * c.background.error / c.total))}%",
                         "–", lighter(theme.C_BACKGROUND, 0.6)))
        self.table.setRowCount(len(rows))
        for i, (*texts, color) in enumerate(rows):
            set_row(self.table, i, texts)
            pixmap = QPixmap(12, 12)
            pixmap.fill(QColor(color))
            self.table.item(i, 0).setIcon(QIcon(pixmap))
        self.table.setFixedHeight(36 + 31 * max(1, len(rows)))

    def _draw_conclusion(self):
        c, v = self.conclusion, self.result.verdict
        names = ", ".join(label_name(label) for label in c.names)
        last = min(LAST_KEV, float(self.sample.energies[-1]))
        title, text = {
            "background": (tr("Background not available"), tr("Without a background spectrum the natural contribution cannot be subtracted, and neither "
                                                              "the decomposition nor the activity can be calculated.")),
            "counts": (tr("Insufficient statistics"), tr("{n} more counts are needed for a reliable identification.", n=number(v.missing_counts))),
            "unidentified": (tr("Emitter not identified"), self.result.reasons),
            "residuals": (tr("Significant residuals"), tr("Excess over the model near {places}: there may be another radionuclide, or a matrix or shield "
                                                          "unlike the simulated ones.", places=", ".join(f"{number(e)} keV" for e in c.places))
                          if c.places else tr("The model does not reproduce the shape of the spectrum: the matrix or the shield may be unlike the simulated ones.")),
            "doubt": (tr("Identification not conclusive"), tr("Without enough confirmation: {names}. Check its photopeaks or increase the live time.", names=names)),
            "only background": (tr("Compatible with the background"), tr("No significant excess over the background spectrum.")),
            "none": (tr("No radionuclide identified"), self.result.reasons),
            "fit": (tr("Acceptable fit"), tr("No significant residuals (> 4σ) between 45 and {last} keV. The statistics are enough for the identification.",
                                             last=number(last))),
        }[c.reason]
        self.lbl_state.setText(title)
        self.lbl_text.setText(text)
        self.btn_action.setText({"measure": tr("Measure background…"), "timed": tr("Scheduled measurement…"), "composition": tr("Composition"),
                                 "nuclides": tr("Nuclides"), "regions": tr("Photopeak fits")}[c.action])
        for widget in (self.box, self.lbl_state):
            restyle(widget, c.state)

    def _draw_facts(self):
        s, r = self.sample, self.result
        rows = []
        for label in s.labels[:2]:
            lines = [line for other, line in self.evidence if other == label]
            if not lines:
                continue
            seen = [line for line in lines if line.state == nuc.SEEN]
            found, visible = nuc.summary(lines)
            if visible > 1:
                rows.append((tr("{name}: photopeaks observed", name=label_name(label)), tr("{n} of {total}", n=found, total=visible),
                             "warn" if found < visible else "ok"))
            main = max(seen, key=lambda line: line.area / max(line.error, 1e-9), default=None)
            if main is not None:
                rows.append((tr("Net area at {energy} keV", energy=number(main.energy, 1)), f"{number(main.area)} ± {number(main.error)}", ""))
        rows.append((tr("Unassigned peaks"), number(sum(1 for *_, name in r.peaks if not name)), ""))
        self.proof.show_rows(rows[:4])
        rows = [(tr("Total counts"), number(s.counts.sum()), "warn" if r.verdict.missing_counts else "ok")]
        if s.background is None:
            rows.append((tr("Background"), tr("not available"), "warn"))
        else:
            rows.append((tr("Background"), tr("scale factor {factor}", factor=number(s.bg_scale, 3)), "ok"))
        if self.composition is not None and self.composition.parts:
            rows.append((tr("Resolution at 662 keV (FWHM)"), f"{number(self.composition.resolution, 1)}%", ""))
        self.quality.show_rows(rows)
        known = {label: a.value for label, a in self.activities.items() if a and a.value}
        if known:
            if self.shields is None:
                self.shields = Shields(SHIELDS_PATH)
            rate = sum(self.shields.rate(label, value, DOSE_CM) for label, value in known.items() if label in self.shields.sources)
            least = "" if all(label in known for label in s.labels) else "> "     # some activity is not known
            self.dose.show_rows([(tr("At {cm} cm, unshielded", cm=number(DOSE_CM)), least + dose_text(rate), ""),
                                 (tr("Relative to the natural background (0.1 µSv/h)"), least + number(rate / BACKGROUND, 2), "")])
        else:
            self.dose.show_rows([(tr("At {cm} cm, unshielded", cm=number(DOSE_CM)), tr("requires the activity"), "")])

    def retranslate(self):
        self.texts.refresh()
        self._draw()
