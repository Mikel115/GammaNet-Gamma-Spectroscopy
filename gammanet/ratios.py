"""
Ratio of two isotopes of the same sample, and what it says of it. No Qt here.

- Thorium: chemistry separates thorium from everything else, but it does not tell Th-228 from Th-232. After that, Ra-228
  (seen by its daughter Ac-228) grows again, while Th-228 decays first and grows later. Their ratio gives the time
  since the thorium was purified.
- Uranium: the ratio of U-235 to U-238 (seen by its daughters Th-234 and Pa-234m) tells natural uranium from depleted
  and enriched one. It needs uranium without radium, whose line is in the same place as that of U-235.

The whole spectrum is fitted with simulated samples (training/ratio_shapes.py) in which both isotopes are together, so
the absorption and the shape of the sample are the same for both. No calibration of the efficiency is needed.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, nnls

from gammanet.composition import BG_ERROR, CALIBRATION, CRYSTALS, LAST_KEV, MIN_COUNTS, RESOLUTION, SHAPE_ERROR, Shapes, bin_edges, rebin

THORIUM, URANIUM = "thorium", "uranium"
KIND_OF = {"Serie Th-232": THORIUM, "Uranio purificado (sin Ra)": URANIUM}   # class of the network -> what can be measured
RANGE = {THORIUM: (0.15, 30.0), URANIUM: (0.001, 30.0)}
START = {THORIUM: 1.0, URANIUM: 0.046}
MODEL_ERROR = {THORIUM: 0.08, URANIUM: 0.20}   # relative, of the simulated samples: from tests with others
POOR_FIT = 3.0         # chi2 by bin above which the sample is not like the simulated ones
YEAR_RA228, YEAR_TH228 = 5.75, 1.9125          # half-lives, years
OLDEST = 60.0          # years: later the ratio is the one of equilibrium
NATURAL_PERCENT = 0.711                        # weight of U-235 in natural uranium, %
ATOMS = 7.04e8 / 4.468e9                       # half-lives of U-235 and U-238: from activities to atoms


@dataclass
class Ratio:
    kind: str
    value: float           # activity of the second isotope over that of the first one
    error: float           # one sigma
    chi2: float            # by bin
    edges: np.ndarray      # of the bins, keV
    counts: np.ndarray
    background: np.ndarray
    first: np.ndarray      # counts of each part in each bin
    second: np.ndarray
    others: np.ndarray
    residuals: np.ndarray  # in sigmas

    @property
    def seen(self):
        """Whether both isotopes are clearly there, so that the ratio is not just a limit."""
        return self.value > 2.5 * self.error

    @property
    def poor(self):
        return self.chi2 > POOR_FIT


class Pairs:
    def __init__(self, path: str, shapes: Shapes):
        self.shapes = shapes
        with np.load(path) as data:
            self.pairs = {name: data[name].astype(float) for name in data.files if name != "edges"}

    def fit(self, kind, energies, counts, background, bg_scale=1.0, serial="", others=()) -> Ratio | None:
        """`background`: already multiplied by `bg_scale`. `others`: the rest of the sources of the result."""
        edges = bin_edges(min(LAST_KEV, float(energies[-1])))
        y, b = rebin(energies, counts, edges), rebin(energies, background, edges)
        if y.sum() < MIN_COUNTS or y.sum() <= b.sum():
            return None
        crystal = CRYSTALS.get(serial.rsplit("-", 1)[0], 1) if serial else 0
        pairs = self.pairs[f"{kind}_{crystal}"]
        extra = self.shapes.shapes[np.isin(self.shapes.names, list(others)) & (self.shapes.crystals == crystal)]
        smooth = np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        weight = 1.0 / np.sqrt(np.maximum(smooth, 1.0) + (SHAPE_ERROR * smooth) ** 2 + b * bg_scale)
        priors = np.array([RESOLUTION[crystal], *CALIBRATION])

        def through(z):
            """What the device sees of the shapes with this resolution and calibration."""
            setting = priors[:, 0] + z * priors[:, 1]
            return [self.shapes.seen(part, edges, setting) for part in (pairs[:, 0], pairs[:, 1], extra)]

        def solve(seen, ratio):
            first, second, rest = seen
            columns = np.vstack([first + ratio * second, rest, b])
            size = np.append(np.maximum(columns[:-1].sum(1), 1e-12) / y.sum(), 1.0)
            known = np.zeros(len(columns))
            known[-1] = 1 / BG_ERROR
            matrix, target = np.vstack([(columns / size[:, None] * weight).T, known]), np.append(y * weight, known[-1])
            amounts, _ = nnls(matrix, target, maxiter=5000)
            return matrix @ amounts - target, amounts / size

        low, high = (math.log(v) for v in RANGE[kind])
        ratio = START[kind]
        for _ in range(2):   # the calibration and the ratio, by turns
            z = least_squares(lambda z: np.append(solve(through(z), ratio)[0], z), np.zeros(4), bounds=(-3, 3), diff_step=0.05, max_nfev=5).x
            seen = through(z)
            chi2 = lambda x: float((solve(seen, math.exp(x))[0] ** 2).sum())
            grid = np.linspace(low, high, 25)
            values = [chi2(x) for x in grid]
            for _ in range(2):   # closer and closer to the minimum
                k = int(np.argmin(values))
                grid = np.linspace(grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)], 11)
                values = [chi2(x) for x in grid]
            best = float(grid[int(np.argmin(values))])
            ratio = math.exp(best)
        least = min(values)
        # One sigma: where chi2 is worse by one, or by more if the fit is not good
        worse, ends = least + max(1.0, least / (len(y) - 5)), []
        for step in (-0.02, 0.02):
            x = best
            while low < x < high and chi2(x) < worse:
                x += step
                step *= 1.5
            ends.append(math.exp(min(max(x, low), high)))
        error = math.hypot((ends[1] - ends[0]) / 2, MODEL_ERROR[kind] * ratio)
        amounts = solve(seen, ratio)[1]
        n = len(pairs)
        columns = np.vstack([seen[0] + ratio * seen[1], seen[2], b])
        residuals = (y - amounts @ columns) * weight
        return Ratio(kind, ratio, error, least / len(y), edges, y, amounts[-1] * b, amounts[:n] @ seen[0], ratio * (amounts[:n] @ seen[1]),
                     amounts[n:-1] @ seen[2] if len(extra) else np.zeros(len(y)),
                     residuals)


def thorium_ratio(years):
    """Th-228 over Ra-228 in thorium that was in equilibrium when it was purified, `years` ago."""
    t, a, b = np.asarray(years, float), math.log(2) / YEAR_RA228, math.log(2) / YEAR_TH228
    radium = -np.expm1(-a * t)
    thorium = np.exp(-b * t) + -np.expm1(-b * t) - b / (b - a) * (np.exp(-a * t) - np.exp(-b * t))
    return thorium / np.maximum(radium, 1e-9)


def thorium_ages(value, error, sigmas=2.0):
    """[(from, to)] years that agree with the ratio; `to` is None if there is no upper limit. Empty if none does."""
    years = np.arange(0.05, OLDEST, 0.05)
    fits = np.abs(thorium_ratio(years) - value) <= sigmas * error
    edges = np.flatnonzero(np.diff(np.concatenate([[0], fits.astype(int), [0]])))
    return [(0.0 if start == 0 else float(years[start]), None if end == len(years) else float(years[end - 1]))
            for start, end in zip(edges[::2], edges[1::2])]


def uranium_percent(ratio):
    """U-235 by weight, %, from its activity over that of U-238."""
    atoms = np.asarray(ratio, float) * ATOMS
    return 100 * atoms * 235 / (atoms * 235 + 238)
