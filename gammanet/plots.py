"""Plots that look like graph paper, for the pages of analysis."""
import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QVBoxLayout, QWidget

from gammanet.i18n import number
from gammanet import theme

GRID = 0.45


def faded(name, alpha):
    c = QColor(name)
    c.setAlpha(alpha)
    return c


class CountsAxis(pg.AxisItem):
    """On a logarithmic scale, only 1, 2 and 5 of each decade have a number, or only 1 if there are many decades."""

    def logTickStrings(self, values, scale, spacing):
        low, high = self.range
        shown = ("1", "2", "5") if high - low < 2.5 else ("1",)
        counts = [10 ** value for value in values]
        return [number(c, max(0, -math.floor(math.log10(c) + 1e-6))) if f"{c:.0e}"[0] in shown else "" for c in counts]


def paint_plot(plot):
    """Background and axes in the colours of the theme."""
    plot.setBackground(theme.C_SURFACE)
    for name in ("bottom", "left"):
        axis = plot.getAxis(name)
        axis.setPen(pg.mkPen(color=theme.C_AXIS))
        axis.setTextPen(pg.mkPen(color=theme.C_TEXT_DIM))


def graph_plot(texts):
    plot = pg.PlotWidget(axisItems={"left": CountsAxis("left")})
    plot.setMouseEnabled(x=True, y=False)
    plot.setMenuEnabled(False)
    plot.setAcceptDrops(False)  # the window takes the files dropped on it
    plot.showGrid(x=True, y=True, alpha=GRID)
    for name in ("bottom", "left"):
        plot.getAxis(name).enableAutoSIPrefix(False)
    plot.getAxis("left").setWidth(58)
    texts.paint(lambda: (paint_plot(plot), plot.getViewBox().setBorder(pg.mkPen(theme.C_AXIS))))
    return plot


def residual_plot(above, texts):
    """Low plot for the residuals, in sigmas, that follows the energies of `above`."""
    plot = graph_plot(texts)
    plot.setFixedHeight(92)
    plot.setXLink(above)
    plot.setYRange(-4, 4, padding=0)
    plot.getAxis("left").setTicks([[(v, str(v)) for v in (-3, 0, 3)]])
    zero = pg.InfiniteLine(0, angle=0)
    texts.paint(lambda: zero.setPen(pg.mkPen(theme.C_AXIS, width=1)))
    plot.addItem(zero)
    plot.hideButtons()
    return plot


def lighter(color, share=0.45):
    """`color` mixed with that `share` of the background of the page."""
    c, w = QColor(color), QColor(theme.C_SURFACE)
    return QColor(*(round(a + (b - a) * share) for a, b in ((c.red(), w.red()), (c.green(), w.green()), (c.blue(), w.blue()))))


class StackPlot(QWidget):
    """The measured spectrum over the sum of its parts, one on top of another, and the residuals below."""

    def __init__(self, texts):
        super().__init__()
        self._items = []
        self.plot = graph_plot(texts)
        self.plot.hideButtons()
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setLogMode(x=False, y=True)
        self.line = self.plot.plot()
        self.line.setZValue(4)
        self.residuals = residual_plot(self.plot, texts)
        self.residuals.setMouseEnabled(x=False, y=False)
        self.residuals.setFixedHeight(120)
        self.points = pg.ScatterPlotItem(size=4, pen=None)
        self.residuals.addItem(self.points)
        texts.paint(lambda: (self.line.setPen(pg.mkPen(theme.C_ACCENT, width=1.6)), self.points.setBrush(pg.mkBrush(theme.C_ACCENT))))
        texts.bind(lambda text: self.plot.setLabel("left", text, color=theme.C_TEXT_DIM), "Counts per keV")
        texts.bind(lambda text: self.residuals.setLabel("left", text, color=theme.C_TEXT_DIM), "Residuals (σ)")
        for plot in (self.plot, self.residuals):
            texts.bind(lambda text, plot=plot: plot.setLabel("bottom", text, color=theme.C_TEXT_DIM), "Energy (keV)")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.plot, stretch=1)
        layout.addWidget(self.residuals)

    def show_parts(self, edges, measured, parts, last_kev, residuals=None):
        """`parts`: (counts in each bin, colour), from the bottom up. Without `residuals` their plot is hidden."""
        for item in self._items:
            self.plot.removeItem(item)
        self._items = []
        width, x = np.diff(edges), (edges[1:] + edges[:-1]) / 2
        top = max(float((measured / width).max()), 1e-3)
        floor = max(top * 1e-5, 0.3 / float(width.max()))
        up = lambda values: np.maximum(values / width, floor)
        level, high = np.log10(floor), np.log10(top)
        for i, (curve, (_, color)) in enumerate(zip(np.cumsum([counts for counts, _ in parts], axis=0), parts)):
            item = self.plot.plot(x, up(curve), pen=None, brush=pg.mkBrush(color), fillLevel=level)
            item.setZValue(3 - i)    # each one covers those above it
            self._items.append(item)
        self.line.setData(x, up(measured))
        self.x, self.heights = x, np.log10(up(measured))
        self.plot.setYRange(level, high + 0.13 * (high - level), padding=0)
        self.plot.setXRange(float(edges[0]), min(float(edges[-1]), last_kev), padding=0)
        self.residuals.setVisible(residuals is not None)
        self.plot.getAxis("bottom").setStyle(showValues=residuals is None)
        self.plot.getAxis("bottom").showLabel(residuals is None)
        if residuals is not None:
            self.points.setData(x, np.clip(residuals, -3.9, 3.9))

    def add_label(self, energy, html):
        """Text over the spectrum at `energy`, until the next show_parts()."""
        first, last = self.plot.getViewBox().viewRange()[0]
        label = pg.TextItem(html=html, anchor=(0.0 if energy < first + 0.05 * (last - first) else 0.5, 1.08))
        label.setPos(energy, float(self.heights[np.abs(self.x - energy) < 0.05 * energy + 15].max()))
        label.setZValue(5)
        self.plot.addItem(label, ignoreBounds=True)
        self._items.append(label)


def last_kev(energies, counts):
    """Until where there is something to see: the last 40 counts are left out."""
    rest = np.cumsum(counts[::-1])[::-1]
    i = int(np.searchsorted(-rest, -40.0))
    return max(1000.0, float(energies[min(i, len(energies) - 1)]))


def legend(parts):
    """Rich text with the colour of each (name, colour)."""
    return " &nbsp; ".join(f'<span style="color:{QColor(color).name()}">■</span> {name}' for name, color in parts)
