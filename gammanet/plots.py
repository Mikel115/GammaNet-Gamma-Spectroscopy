"""Plots that look like graph paper, for the pages of analysis."""
import math

import pyqtgraph as pg
from PySide6.QtGui import QColor

from gammanet.i18n import number
from gammanet.theme import C_AXIS, C_SURFACE, C_TEXT_DIM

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


def graph_plot():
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


def residual_plot(above):
    """Low plot for the residuals, in sigmas, that follows the energies of `above`."""
    plot = graph_plot()
    plot.setFixedHeight(92)
    plot.setXLink(above)
    plot.setYRange(-4, 4, padding=0)
    plot.getAxis("left").setTicks([[(v, str(v)) for v in (-3, 0, 3)]])
    plot.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(C_AXIS, width=1)))
    plot.hideButtons()
    return plot
