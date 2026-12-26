"""
PDF report of a measurement: the result, its data, the activity, the spectrum with the regions, the composition, the
lines of each isotope, the table of peaks and their fits. What has not been measured is left out.

Everything is drawn with QPainter, so the plots are vectors and nothing else has to be installed. The unit is a tenth
of a point: the resolution of the page is 720 dpi.
"""
import math
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QMarginsF, QPointF, QRectF, QSaveFile, Qt
from PySide6.QtGui import QColor, QFont, QPageSize, QPainter, QPdfWriter, QPen, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QLabel, QLineEdit, QPlainTextEdit, QVBoxLayout,
)

from gammanet.about import APP_VERSION
from gammanet.activity_page import amount
from gammanet.composition_page import LIMIT_SIGMA
from gammanet.i18n import label_name, number, tr
from gammanet.nuclides import MISSING, SEEN
from gammanet.nuclides_page import state_names
from gammanet.paths import LOGO_PATH
from gammanet.regions_page import POOR_CHI2, Analysis
from gammanet.theme import LIGHT

DPI = 720
MARGIN = 430
FOOTER = 260
PAPER = SimpleNamespace(**LIGHT)     # it is printed: the same colours in the dark mode
LEVEL_COLORS = {"high": PAPER.S_OK, "medium": PAPER.S_WARN, "low": PAPER.S_WARN, "beta": PAPER.S_BETA}
STATE_COLORS = {SEEN: PAPER.S_OK[2], MISSING: PAPER.C_PEAK}
LEFT, RIGHT, CENTER = (flag | Qt.AlignmentFlag.AlignVCenter for flag in (
    Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight, Qt.AlignmentFlag.AlignHCenter))


@dataclass
class Report:
    analysis: Analysis                 # of the spectrum on screen
    fits: list                         # RegionFit of each region, by energy
    reasons: str                       # why the result is the one of the analysis
    facts: list                        # (name, value) of the measurement
    serial: str = ""                   # of the Radiacode; only written if the user wants
    title: str = ""
    notes: str = ""
    include_fits: bool = True
    composition: object = None         # Composition, or None if there is no background
    activities: dict = field(default_factory=dict)   # source -> Activity or None
    geometry: str = ""                 # of the activities
    grams: float = 0.0                 # of the sample; 0 if it was not weighed
    evidence: list = field(default_factory=list)     # (isotope, its lines) of the sources of the result
    created: datetime = field(default_factory=datetime.now)


def write_report(path, report: Report):
    """Raises OSError if the file cannot be written. If it fails, the previous file stays as it was."""
    pages = _draw(QBuffer(), report, 0)  # to know how many pages there are
    file = QSaveFile(path)
    _draw(file, report, pages)
    if not file.commit():
        raise OSError(file.errorString())


def _draw(device, report, pages):
    if not device.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(device.errorString())
    writer = QPdfWriter(device)
    writer.setResolution(DPI)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(0, 0, 0, 0))
    writer.setTitle(report.title)
    writer.setCreator(f"GammaNet {APP_VERSION}")
    painter = QPainter(writer)
    try:
        return _Drawing(writer, painter, report, pages).draw()
    finally:
        painter.end()


def ticks(low, high, count=6):
    """Round values between `low` and `high`, about `count` of them."""
    step = 10.0 ** math.floor(math.log10((high - low) / count))
    step *= next(f for f in (1, 2, 5, 10) if (high - low) / (step * f) <= count)
    return [i * step for i in range(math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9) + 1)]


class _Drawing:
    def __init__(self, writer, painter, report, pages):
        self.writer, self.p, self.r, self.pages = writer, painter, report, pages
        self.page = 1
        self.left, self.width = MARGIN, writer.width() - 2 * MARGIN
        self.bottom = writer.height() - MARGIN - FOOTER
        self.y = MARGIN
        # Same numbers as in the table of the app, also for the regions without a fit
        self.numbered, n = [], 0
        for fit in report.fits:
            first, n = n + 1, n + max(1, len(fit.peaks))
            self.numbered.append((first, fit))

    # --- Basic pieces ---
    def font(self, size, bold=False):
        font = QFont("Segoe UI")
        font.setPixelSize(size)
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        self.p.setFont(font)

    def text(self, rect, text, size=85, color=PAPER.C_TEXT, bold=False, align=LEFT):
        """In one line, cut if it does not fit."""
        self.font(size, bold)
        self.p.setPen(QColor(color))
        text = self.p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(rect.width()) + 2)
        self.p.drawText(rect, align | Qt.TextFlag.TextSingleLine, text)

    def paragraph(self, text, x, width, size=85, color=PAPER.C_TEXT, bold=False):
        """At the current height, in as many lines and pages as it needs."""
        self.font(size, bold)
        flags = Qt.TextFlag.TextWordWrap
        if any(self.p.fontMetrics().horizontalAdvance(word) > width for word in text.split()):
            flags |= Qt.TextFlag.TextWrapAnywhere
        for line in text.splitlines() or [""]:
            while True:
                self.font(size, bold)
                box = self.p.fontMetrics().boundingRect(QRectF(x, 0, width, 1e6).toRect(), flags, line or " ")
                room = self.bottom - self.y
                if box.height() <= room:
                    break
                words = line.split(" ")
                fits, too_many = 0, len(words) + 1   # words that fit in this page
                while too_many - fits > 1:
                    middle = (fits + too_many) // 2
                    if self.p.fontMetrics().boundingRect(
                            QRectF(x, 0, width, 1e6).toRect(), flags, " ".join(words[:middle])).height() <= room:
                        fits = middle
                    else:
                        too_many = middle
                if fits:
                    self.p.setPen(QColor(color))
                    self.p.drawText(QRectF(x, self.y, width, room), flags, " ".join(words[:fits]))
                    line = " ".join(words[fits:])
                elif self.y <= MARGIN + 1:  # a single word longer than a page
                    break
                self.new_page()
            self.p.setPen(QColor(color))
            self.p.drawText(QRectF(x, self.y, width, max(box.height(), 1)), flags, line)
            self.y += box.height()

    def fill(self, rect, color, border=None, radius=0):
        self.p.setPen(QPen(QColor(border), 6) if border else Qt.PenStyle.NoPen)
        self.p.setBrush(QColor(color))
        self.p.drawRoundedRect(rect, radius, radius)
        self.p.setBrush(Qt.BrushStyle.NoBrush)

    def line(self, x1, y1, x2, y2, color=PAPER.C_BORDER, width=6, style=Qt.PenStyle.SolidLine):
        self.p.setPen(QPen(QColor(color), width, style))
        self.p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    def new_page(self):
        self.footer()
        self.writer.newPage()
        self.page += 1
        self.y = MARGIN

    def room(self, height):
        """Go to the next page if `height` does not fit in this one."""
        if self.y + height > self.bottom:
            self.new_page()

    def heading(self, text, needed=0):
        self.y += 150
        self.room(200 + needed)
        self.text(QRectF(self.left, self.y, self.width, 150), text, 105, PAPER.C_ACCENT, True)
        self.y += 200

    def footer(self):
        y = self.writer.height() - MARGIN - 110
        self.line(self.left, y, self.left + self.width, y)
        rect = QRectF(self.left, y + 30, self.width, 110)
        self.text(rect, f"GammaNet {APP_VERSION} · {self.r.title}", 70, PAPER.C_TEXT_DIM)
        self.text(rect, tr("Page {n} of {total}", n=self.page, total=self.pages), 70, PAPER.C_TEXT_DIM, align=RIGHT)

    # --- The report ---
    def draw(self):
        self.header()
        self.result()
        self.measurement()
        if self.r.activities:
            self.activity()
        self.spectrum()
        if self.r.composition is not None:
            self.composition()
        if self.r.evidence:
            self.lines()
        self.peaks()
        if self.r.include_fits:
            self.fits()
        self.method()
        self.footer()
        return self.page

    def header(self):
        renderer = QSvgRenderer(LOGO_PATH)
        width = 0.0
        if renderer.isValid():
            box = renderer.viewBoxF()
            width = 230 * box.width() / box.height()
            renderer.render(self.p, QRectF(self.left, self.y, width, 230))
        row = QRectF(self.left, self.y, self.width, 230)
        self.text(row.adjusted(width + 80, 0, 0, 0), "GammaNet", 150, bold=True)
        self.text(row.adjusted(0, 0, 0, -110), tr("Gamma spectrometry report"), 90, PAPER.C_TEXT_DIM, align=RIGHT)
        self.text(row.adjusted(0, 110, 0, 0), f"{self.r.created:%Y-%m-%d %H:%M}", 90, PAPER.C_TEXT_DIM, align=RIGHT)
        self.y += 290
        self.line(self.left, self.y, self.left + self.width, self.y, PAPER.C_ACCENT, 14)
        self.y += 130
        self.paragraph(self.r.title, self.left, self.width, 180, bold=True)
        if self.r.notes:
            self.y += 40
            self.paragraph(self.r.notes, self.left, self.width, 90, PAPER.C_TEXT_DIM)

    def result(self):
        a, inside = self.r.analysis, self.width - 280
        self.y += 120
        self.font(88)
        flags = Qt.TextFlag.TextWordWrap
        reasons = self.p.fontMetrics().boundingRect(QRectF(0, 0, inside, 1e6).toRect(), flags, self.r.reasons).height() if self.r.reasons else 0
        height = 480 + (reasons + 30 if reasons else 0)
        self.room(height)
        box = QRectF(self.left, self.y, self.width, height)
        self.fill(box, PAPER.C_RAISED, PAPER.C_BORDER, 40)
        self.fill(QRectF(box.left(), box.top(), 40, height), PAPER.C_ACCENT)
        badge = 0
        if a.level:
            background, border, color = LEVEL_COLORS.get(a.state, PAPER.S_BUSY)
            self.font(85, True)
            badge = self.p.fontMetrics().horizontalAdvance(a.level) + 160
            rect = QRectF(box.right() - 140 - badge, self.y + 160, badge, 190)
            self.fill(rect, background, border, 95)
            self.text(rect, a.level, 85, color, True, CENTER)
        x = self.left + 140
        self.text(QRectF(x, self.y + 80, inside, 110), tr("Result"), 80, PAPER.C_TEXT_DIM)
        self.text(QRectF(x, self.y + 200, inside - badge - 80, 210), a.title, 165, bold=True)
        if reasons:
            self.y += 440
            self.paragraph(self.r.reasons, x, inside, 88)
        self.y = box.bottom()

    def measurement(self):
        facts = list(self.r.facts) + ([(tr("Serial number"), self.r.serial)] if self.r.serial else [])
        self.heading(tr("Measurement"), 300)
        column = self.width / 2
        for i, (name, value) in enumerate(facts):
            if i % 2 == 0:
                self.room(150)
            x = self.left + column * (i % 2)
            self.text(QRectF(x, self.y, 780, 140), name, 85, PAPER.C_TEXT_DIM)
            self.text(QRectF(x + 800, self.y, column - 880, 140), value, 85, bold=True)
            if i % 2 or i == len(facts) - 1:
                self.y += 150

    def axes(self, rect, x_range, y_range, log=False, x_labels=True, y_ticks=None):
        """Frame, grid and numbers of a plot. Returns the functions that place an energy and a value on the page."""
        low, high = (math.log10(v) for v in y_range) if log else y_range
        px = lambda e: rect.left() + (np.asarray(e, float) - x_range[0]) / (x_range[1] - x_range[0]) * rect.width()
        py = lambda v: rect.bottom() - ((np.log10(np.maximum(v, y_range[0])) if log else np.asarray(v, float)) - low) / (high - low) * rect.height()
        if y_ticks is None:
            y_ticks = [10.0 ** n for n in range(math.ceil(low), math.floor(high) + 1)] if log else ticks(low, high, 5)
        self.fill(rect, "#ffffff")
        for e in ticks(*x_range):
            x = float(px(e))
            self.line(x, rect.top(), x, rect.bottom(), PAPER.C_BORDER, 3)
            if x_labels:
                self.text(QRectF(x - 200, rect.bottom() + 20, 400, 100), number(e), 72, PAPER.C_TEXT_DIM, align=CENTER)
        for value in y_ticks:
            y = float(py(value))
            self.line(rect.left(), y, rect.right(), y, PAPER.C_BORDER, 3)
            self.text(QRectF(rect.left() - 440, y - 60, 400, 120), number(value), 72, PAPER.C_TEXT_DIM, align=RIGHT)
        return px, py

    def frame(self, rect):
        self.p.setPen(QPen(QColor(PAPER.C_AXIS), 8))
        self.p.drawRect(rect)

    def curve(self, rect, xs, ys, color, width=8, base=None, alpha=40, style=Qt.PenStyle.SolidLine):
        """Points already on the page. With `base`, the space down to it is filled instead of drawing the line."""
        points = [QPointF(float(x), float(y)) for x, y in zip(xs, ys)]
        self.p.save()
        self.p.setClipRect(rect)
        if base is not None:
            c = QColor(color)
            c.setAlpha(alpha)
            self.p.setPen(Qt.PenStyle.NoPen)
            self.p.setBrush(c)
            bottom = [QPointF(float(x), float(y)) for x, y in zip(xs, base)]
            self.p.drawPolygon(QPolygonF(points + bottom[::-1]))
        else:
            self.p.setPen(QPen(QColor(color), width, style, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            self.p.drawPolyline(QPolygonF(points))
        self.p.restore()

    def spectrum(self):
        a = self.r.analysis
        height = 2150
        self.heading(tr("Spectrum"), height + 280)
        rect = QRectF(self.left + 460, self.y, self.width - 460, height)
        # Up to where there are counts: the last channels are often empty
        seen = np.flatnonzero(a.counts > max(1.0, float(np.max(a.counts)) * 1e-4))
        end = float(a.energies[min(len(a.energies) - 1, (seen[-1] if len(seen) else len(a.energies)) + 20)])
        end = min(float(a.energies[-1]), max([end] + [fit.region.high for fit in self.r.fits]))
        top = max(float(np.max(a.counts)), 1.0) * 3.0
        px, py = self.axes(rect, (0.0, end), (0.5, top), log=True)
        for first, fit in self.numbered:
            left, right = float(px(fit.region.low)), float(px(fit.region.high))
            shade = QColor(PAPER.C_ACCENT)
            shade.setAlpha(22)
            self.p.fillRect(QRectF(left, rect.top(), right - left, rect.height()), shade)
            centers = [peak.center for peak in fit.peaks] or [(fit.region.low + fit.region.high) / 2]
            for n, center in enumerate(centers, first):
                self.text(QRectF(float(px(center)) - 100, rect.top() + 30, 200, 120), str(n), 85, PAPER.C_ACCENT, True, CENTER)
        xs = px(a.energies)
        if a.background is not None:
            self.curve(rect, xs, py(a.background), PAPER.C_BACKGROUND, base=np.full(len(xs), rect.bottom()), alpha=70)
        self.curve(rect, xs, py(a.counts), PAPER.C_ACCENT, 9)
        self.frame(rect)
        self.y = rect.bottom() + 130
        note = tr("Counts per channel, logarithmic scale. Energy in keV.")
        if a.background is not None:
            note += " " + tr("Grey: background, scaled to the same time.")
        self.text(QRectF(rect.left(), self.y, rect.width(), 110), note, 75, PAPER.C_TEXT_DIM)
        self.y += 110

    def table(self, columns, rows):
        """`columns`: (title, share of the width, alignment). `rows`: (texts, {column: colour})."""
        def row(cells, colors, bold=False):
            x = self.left
            for i, (cell, (_, width, align)) in enumerate(zip(cells, columns)):
                self.text(QRectF(x + 20, self.y, width * self.width - 40, 150), cell, 80,
                          colors.get(i, PAPER.C_TEXT_DIM if bold else PAPER.C_TEXT), bold, align)
                x += width * self.width

        def titles():
            row([name for name, _, _ in columns], {}, True)
            self.y += 155
            self.line(self.left, self.y, self.left + self.width, self.y, PAPER.C_AXIS)

        titles()
        for i, (cells, colors) in enumerate(rows):
            if self.y + 150 > self.bottom:
                self.new_page()
                titles()
            if i % 2:
                self.fill(QRectF(self.left, self.y, self.width, 150), PAPER.C_STRIPE)
            row(cells, colors)
            self.y += 150
        self.line(self.left, self.y, self.left + self.width, self.y, PAPER.C_AXIS)

    def note(self, text):
        self.y += 60
        self.paragraph(text, self.left, self.width, 75, PAPER.C_TEXT_DIM)

    def activity(self):
        """Becquerels of each source."""
        rows, kilos = [], self.r.grams / 1000
        for source, a in self.r.activities.items():
            if a is None:
                shown = [tr("interference"), "–", "–"]
            elif a.value is None:
                shown = [f"< {amount(a.limit)}", f"< {amount(a.limit / kilos)}" if kilos else "–", "–"]
            else:
                shown = [amount(a.value, a.error), amount(a.value / kilos, a.error / kilos) if kilos else "–",
                         ", ".join(number(line.energy) for line, _, _ in a.lines)]
            rows.append(([label_name(source)] + shown, {}))
        self.heading(tr("Activity"), 155 + 150 * min(len(rows), 4))
        self.table([(tr("Source"), 0.28, LEFT), (tr("Activity"), 0.24, LEFT), (tr("Per kg"), 0.24, LEFT), (tr("Lines (keV)"), 0.24, LEFT)], rows)
        text = tr("Geometry: {name}.", name=self.r.geometry)
        if kilos:
            text += " " + tr("Mass of the sample: {grams} g.", grams=number(self.r.grams, 1))
        self.note(text + " " + tr("The error is one standard deviation. It is an estimate, not the result of a certified laboratory."))

    def composition(self):
        """Share of the counts of each part."""
        c, seconds = self.r.composition, self.r.analysis.live_time_s
        parts = c.parts + [c.background]
        self.heading(tr("Composition"), 420 + 150 * min(len(parts), 5))
        x, whole = self.left, max(1.0, sum(part.counts for part in parts) / c.total)
        colors = [PAPER.C_SOURCES[i % len(PAPER.C_SOURCES)] for i in range(len(c.parts))] + [PAPER.C_BACKGROUND]
        for part, color in zip(parts, colors):
            width = max(0.0, part.counts / c.total / whole * self.width)
            self.fill(QRectF(x, self.y, max(0.0, width - 12), 170), color)
            x += width
        self.y += 230
        rows = []
        for part in parts:
            known = part.counts > LIMIT_SIGMA * part.error or not part.label
            text = lambda scale, decimals: (f"{number(part.counts * scale, decimals)} ± {number(part.error * scale, decimals)}" if known
                                            else f"< {number((part.counts + LIMIT_SIGMA * part.error) * scale, decimals)}")
            rows.append((["■", label_name(part.label) if part.label else tr("Background"), text(100 / c.total, 1) + "%",
                          text(1 / seconds, 2) if seconds else "–"], {0: colors[len(rows)]}))
        self.table([("", 0.05, LEFT), (tr("Component"), 0.45, LEFT), (tr("Fraction"), 0.25, LEFT), ("cps", 0.25, LEFT)], rows)
        text = tr("The model explains {percent}% of the counts.", percent=number(100 * c.explained, 1))
        left = c.unexplained()
        if left:
            text += " " + tr("Excess over the model near {places}.", places=", ".join(f"{number(energy)} keV" for energy, _ in left))
        self.note(text + " " + tr("Fractions of the counts above 45 keV. They are not activities."))

    def lines(self):
        """Whether the lines of each isotope are in the spectrum."""
        rows, names = [], state_names()
        for isotope, lines in self.r.evidence:
            for i, line in enumerate(lines):
                measured = (f"{number(line.area)} ± {number(line.error)}" if line.area > 3 * line.error
                            else f"< {number(max(line.limit, line.area + 2 * line.error))}")
                rows.append(([label_name(isotope) if i == 0 else "", number(line.energy, 1), f"{number(100 * line.intensity)}%", measured,
                              number(line.expected) if line.expected > 0 else "–", names[line.state]], {5: STATE_COLORS.get(line.state, PAPER.C_TEXT)}))
        self.heading(tr("Gamma lines of the identified radionuclides"), 155 + 150 * min(len(rows), 4))
        self.table([(tr("Isotope"), 0.16, LEFT), (tr("Line (keV)"), 0.14, RIGHT), (tr("Intensity"), 0.13, RIGHT), (tr("Net counts"), 0.21, RIGHT),
                    (tr("Expected"), 0.14, RIGHT), ("  " + tr("Result"), 0.22, LEFT)], rows)
        self.note(tr("Expected counts: from the simulated efficiency of the unshielded detector, normalised to the main line of each radionuclide."))

    def peaks(self):
        a, time = self.r.analysis, self.r.analysis.live_time_s
        columns = [("", 0.05, LEFT), (tr("Line"), 0.19, LEFT), (tr("Centroid (keV)"), 0.14, RIGHT), ("FWHM (keV)", 0.13, RIGHT),
                   (tr("Resolution"), 0.10, RIGHT), (tr("Net area"), 0.15, RIGHT), (tr("Net rate (cps)"), 0.17, RIGHT),
                   ("χ²/ν", 0.07, RIGHT)]

        def row(cells, colors=None, bold=False):
            x = self.left
            for i, (cell, (_, width, align)) in enumerate(zip(cells, columns)):
                rect = QRectF(x + 20, self.y, width * self.width - 40, 150)
                self.text(rect, cell, 80, (colors or {}).get(i, PAPER.C_TEXT_DIM if bold else PAPER.C_TEXT), bold, align)
                x += width * self.width

        def titles():
            row([name for name, _, _ in columns], bold=True)
            self.y += 155
            self.line(self.left, self.y, self.left + self.width, self.y, PAPER.C_AXIS)

        self.heading(tr("Peaks"), 600)
        if not self.numbered:
            self.paragraph(tr("No peaks were detected."), self.left, self.width)
            return
        titles()
        pm = lambda value, error, decimals: f"{number(value, decimals)} ± {number(error, decimals)}"
        count = 0
        for first, fit in self.numbered:
            for n, peak in enumerate(fit.peaks or [None], first):
                if self.y + 150 > self.bottom:
                    self.new_page()
                    titles()
                if count % 2:
                    self.fill(QRectF(self.left, self.y, self.width, 150), PAPER.C_STRIPE)
                count += 1
                if peak is None:
                    row([str(n), tr("It cannot be fitted"), number((fit.region.low + fit.region.high) / 2, 1)] + ["–"] * 5)
                else:
                    if peak.detected:
                        name = a.line(peak.center) or tr("Unknown line")
                        area = pm(peak.area, peak.area_error, 0)
                        rate = pm(peak.area / time, peak.area_error / time, 3) if time else "–"
                    else:
                        name = tr("Not detected") if peak.reliable else tr("Unreliable fit")
                        area = f"< {number(peak.limit)}" if peak.reliable else "–"
                        rate = f"< {number(peak.limit / time, 3)}" if time and peak.reliable else "–"
                    row([str(n), name,
                         number(peak.center, 1) if peak.fixed else pm(peak.center, peak.center_error, 1),
                         "–" if peak.fixed else pm(peak.fwhm, peak.fwhm_error, 1),
                         "–" if peak.fixed else f"{number(peak.resolution, 1)}%", area, rate, number(fit.chi2, 2)],
                        {7: PAPER.C_PEAK} if fit.chi2 > POOR_CHI2 else None)
                self.y += 150
        self.line(self.left, self.y, self.left + self.width, self.y, PAPER.C_AXIS)

    def fits(self):
        shown = [(first, fit) for first, fit in self.numbered if fit.peaks]
        if not shown:
            return
        gap, height = 260, 1660
        width = (self.width - gap) / 2
        self.heading(tr("Fits"), height)
        for i, (first, fit) in enumerate(shown):
            if i % 2 == 0:
                self.room(height)
            self.fit(QRectF(self.left + (width + gap) * (i % 2), self.y, width, height - 150), first, fit)
            if i % 2 or i == len(shown) - 1:
                self.y += height

    def fit(self, box, first, fit):
        a = self.r.analysis
        names = [a.line(p.center) or tr("Unknown line") if p.detected else tr("Not detected") if p.reliable
                 else tr("Unreliable fit") for p in fit.peaks]
        self.text(QRectF(box.left(), box.top(), box.width(), 130),
                  " · ".join(f"{n}  {name}" for n, name in enumerate(names, first)), 80, bold=True)
        plot = QRectF(box.left() + 400, box.top() + 150, box.width() - 400, box.height() - 730)
        x_range = (fit.region.low, fit.region.high)
        top = float(np.max(np.concatenate([fit.net + fit.error, fit.model])))
        low = min(0.0, float(np.min(fit.net - fit.error)))
        px, py = self.axes(plot, x_range, (low, low + 1.06 * max(top - low, 1.0)), x_labels=False)
        xs = px(fit.energies)
        self.curve(plot, xs, py(fit.model), PAPER.C_PEAK, base=py(fit.continuum), alpha=45)
        self.points(plot, xs, py(fit.net), py(fit.net + fit.error), py(fit.net - fit.error))
        self.curve(plot, xs, py(fit.continuum), PAPER.C_TEXT_DIM, 7, style=Qt.PenStyle.DashLine)
        self.curve(plot, xs, py(fit.model), PAPER.C_PEAK, 11)
        self.frame(plot)
        below = QRectF(plot.left(), plot.bottom() + 70, plot.width(), 380)
        px, py = self.axes(below, x_range, (-4.0, 4.0), y_ticks=(-3, 0, 3))
        self.points(below, xs, py(np.clip(fit.residuals, -3.9, 3.9)))
        self.frame(below)
        self.text(QRectF(box.left(), below.top(), 200, below.height()), "σ", 80, PAPER.C_TEXT_DIM)

    def points(self, rect, xs, ys, highs=None, lows=None):
        self.p.save()
        self.p.setClipRect(rect)
        if highs is not None:
            self.p.setPen(QPen(QColor(PAPER.C_ACCENT), 4))
            for x, high, low in zip(xs, highs, lows):
                self.p.drawLine(QPointF(float(x), float(high)), QPointF(float(x), float(low)))
        self.p.setPen(Qt.PenStyle.NoPen)
        self.p.setBrush(QColor(PAPER.C_ACCENT))
        for x, y in zip(xs, ys):
            self.p.drawEllipse(QPointF(float(x), float(y)), 13, 13)
        self.p.restore()

    def method(self):
        self.heading(tr("How to read it"), 500)
        texts = [tr("The result comes from a neural network that receives the whole spectrum. The peaks confirm it or lower its confidence. "
                    "It can be wrong, and it does not replace the analysis of a laboratory.")]
        if self.numbered:
            texts += [
                tr("Each peak is a Gaussian over a smooth continuum. The errors are statistical, one sigma. A peak is detected if its net "
                   "area is at least 3 times its error; otherwise the table gives the detection limit with \"<\" (Currie, 95%)."),
                tr("χ²/ν is around 1 in a good fit. Above {limit}, the peak has another shape or hides more peaks, and its real errors "
                   "are larger.", limit=number(POOR_CHI2)),
                tr("The background is subtracted from the areas, with its error.") if self.r.analysis.background is not None else
                tr("The background is not subtracted: part of the areas may come from it."),
                tr("The net rate is not an activity: it depends on the detector, the distance and the geometry."),
            ]
        for text in texts:
            self.paragraph(text, self.left, self.width, 80, PAPER.C_TEXT_DIM)
            self.y += 30


class ReportDialog(QDialog):
    """What the user can write in the report."""

    def __init__(self, title, serial, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("PDF report"))
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        self.title = QLineEdit(title)
        self.title.setMaxLength(120)
        self.notes = QPlainTextEdit()
        self.notes.setTabChangesFocus(True)
        self.notes.setPlaceholderText(tr("For example: where it comes from, distance to the detector, shielding…"))
        self.notes.setFixedHeight(110)
        for name, widget in ((tr("Title"), self.title), (tr("Notes (optional)"), self.notes)):
            label = QLabel(name)
            label.setBuddy(widget)
            layout.addWidget(label)
            layout.addWidget(widget)
        self.chk_fits = QCheckBox(tr("Include the fit of each region"))
        self.chk_fits.setChecked(True)
        self.chk_analysis = QCheckBox(tr("Include the composition, the activity and the lines of each isotope"))
        self.chk_analysis.setChecked(True)
        self.chk_serial = QCheckBox(tr("Include the serial number of the Radiacode"))
        self.chk_serial.setVisible(bool(serial))
        layout.addWidget(self.chk_fits)
        layout.addWidget(self.chk_analysis)
        layout.addWidget(self.chk_serial)
        buttons = QDialogButtonBox()
        save = buttons.addButton(tr("Save…"), QDialogButtonBox.ButtonRole.AcceptRole)
        save.setObjectName("btnPrimary")
        buttons.addButton(tr("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addSpacing(6)
        layout.addWidget(buttons)
        self.title.selectAll()
