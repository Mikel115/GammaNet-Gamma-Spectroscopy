"""
Composition of a spectrum: how much of it is the user's background, how much each source, and what is left. No Qt here.

The spectrum is fitted as a whole, from 45 keV up. Each source is a sum of several simulated shapes (see
training/composition_shapes.py), because a rock and a thin layer of the same nuclide do not look the same. The
resolution and small errors of the calibration are fitted too. The fit does not decide which sources there are: that is
up to the network or the user. With the wrong ones, or if one is missing, the residuals show it.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import ndtr

from gammanet.background import fwhm_kev
from gammanet.network import edges_of

FIRST_KEV, LAST_KEV = 45.0, 2800.0
BIN_WIDTH = 0.3            # of the width of a peak at that energy
SHAPE_ERROR = 0.02         # relative error of the simulated shapes, added to the statistical one
BG_ERROR = 0.05            # the background is not exactly the same in two measurements
LEAST_EXCESS = 0.003       # of the counts: below, an excess is not worth a mention
MIN_COUNTS = 1000          # in the range of the fit
REPEATS = 24               # fits with other noise and other shapes, for the errors
SIGMA_TO_FWHM = 2.354820045
FAR_SIGMAS = 8.5           # beyond, nothing is left of a Gaussian in double precision
# Resolution at 662 keV in %, shift in keV, gain, and bend in keV between the ends: usual value and how far it goes
RESOLUTION = ((8.4, 0.6), (9.0, 1.2), (7.4, 0.6))    # of each crystal: CsI(Tl) of 14 and 10 mm, and GAGG
CALIBRATION = ((0.0, 4.0), (0.0, 0.015), (0.0, 8.0))
CRYSTALS = {"RC-110": 0, "RC-103G": 2}               # the rest have the second one


@dataclass
class Part:
    label: str              # class of the network
    counts: float
    error: float            # one sigma: the noise and the choice of shapes
    curve: np.ndarray       # counts in each bin

    @property
    def detected(self):
        return self.counts >= 3.0 * self.error


@dataclass
class Composition:
    edges: np.ndarray       # of the bins, keV
    counts: np.ndarray      # measured, in each bin
    error: np.ndarray       # of the difference with the fit, one sigma
    background: Part | None
    parts: list = field(default_factory=list)   # sources, the largest first
    resolution: float = 0.0  # at 662 keV, in %

    @property
    def total(self):
        return float(self.counts.sum())

    @property
    def model(self):
        curves = [part.curve for part in self.parts] + ([self.background.curve] if self.background else [])
        return np.sum(curves, axis=0) if curves else np.zeros(len(self.counts))

    @property
    def residuals(self):
        """In sigmas."""
        return (self.counts - self.model) / self.error

    @property
    def chi2(self):
        """Per bin: around 1 if the parts explain the spectrum."""
        return float(np.mean(self.residuals ** 2))

    @property
    def explained(self):
        """Share of the counts that the parts give at the right energy, without what noise alone would take off."""
        three = np.ones(3) / 3
        wrong = np.abs(np.convolve(self.counts - self.model, three, mode="same"))
        noise = np.sqrt(np.convolve(self.counts, three ** 2, mode="same")) * np.sqrt(2 / np.pi)
        return 1.0 - max(0.0, float((wrong - noise).sum())) / self.total

    def unexplained(self, sigmas=4.0):
        """(energy, counts) of the places where there is clearly more than the parts explain, the largest first."""
        out, found = self.residuals.copy(), []
        centres = (self.edges[1:] + self.edges[:-1]) / 2
        smooth = np.convolve(out, np.ones(3), mode="same") / np.sqrt(3.0)
        while smooth.max() > sigmas:
            i = int(smooth.argmax())
            near = np.abs(centres - centres[i]) < 0.8 * fwhm_kev(centres[i])
            more = float((self.counts - self.model)[near].sum())
            if more > LEAST_EXCESS * self.total:
                found.append((float(centres[i]), more))
            smooth[np.abs(centres - centres[i]) < 1.5 * fwhm_kev(centres[i])] = 0.0
        return sorted(found, key=lambda item: -item[1])[:3]


def bin_edges(last):
    edges = [FIRST_KEV]
    while edges[-1] < last:
        edges.append(edges[-1] + max(5.0, BIN_WIDTH * float(fwhm_kev(edges[-1]))))
    return np.array(edges[:-1])


def rebin(energies, counts, edges):
    return np.diff(np.interp(edges, edges_of(energies), np.concatenate([[0.0], np.cumsum(counts)])))


class Shapes:
    """`path`: the file written by training/composition_shapes.py."""

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as data:
            edges = data["edges"].astype(float)
            self.centres = (edges[1:] + edges[:-1]) / 2
            self.names, self.crystals, self.shapes = data["label"], data["crystal"], data["shapes"].astype(float)
        self.labels = sorted(set(self.names.tolist()))

    def seen(self, shapes, edges, setting):
        """Counts of `shapes` in the bins of the device: `setting` is (resolution, shift, gain, bend)."""
        resolution, shift, gain, bend = setting
        x = edges / 3000.0
        true = edges * (1 + gain) + shift + bend * 4 * x * (1 - x)
        sigma = resolution / 100.0 * np.sqrt(661.7 * self.centres) / SIGMA_TO_FWHM
        z = (true[None] - self.centres[:, None]) / sigma[:, None]
        below = (z > 0).astype(float)
        near = np.abs(z) < FAR_SIGMAS   # few of them, and ndtr is slow
        below[near] = ndtr(z[near])
        return shapes @ np.diff(below, axis=1)

    def fit(self, energies, counts, labels, background=None, bg_scale=1.0, serial="", seed=0) -> Composition | None:
        """
        `counts` is the raw spectrum and `background` the one of the user, already multiplied by `bg_scale`. `labels`:
        the sources. None if there is too little to fit.
        """
        energies = np.asarray(energies, float)
        edges = bin_edges(min(LAST_KEV, float(energies[-1])))
        y = rebin(energies, counts, edges)
        if y.sum() < MIN_COUNTS:
            return None
        b = rebin(energies, background, edges) if background is not None else None
        if not serial and labels:   # any crystal: the one that explains it best
            tries = [self._fit(edges, y, b, labels, bg_scale, crystal) for crystal in range(len(RESOLUTION))]
            fitted, add_errors = min(tries, key=lambda found: found[0].chi2)
        else:
            fitted, add_errors = self._fit(edges, y, b, labels, bg_scale, CRYSTALS.get(serial.rsplit("-", 1)[0], 1))
        add_errors(seed)
        return fitted

    def _fit(self, edges, y, b, labels, bg_scale, crystal):
        """(Composition without the errors of its parts, function that adds them): they take longer than the fit."""
        rows = [np.flatnonzero((self.names == label) & (self.crystals == crystal)) for label in labels]
        owner = np.repeat(np.arange(len(labels)), [len(r) for r in rows])
        shapes = self.shapes[np.concatenate(rows)] if len(rows) else np.zeros((0, len(self.centres)))
        smooth = np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        variance = np.maximum(smooth, 1.0) + (SHAPE_ERROR * smooth) ** 2
        if b is not None:
            variance += b * bg_scale
        weight = 1.0 / np.sqrt(variance)
        priors = np.array([RESOLUTION[crystal], *CALIBRATION])

        def solve(seen, y):
            """(amount of each shape and of the background, weighted residuals, shapes). `seen`: the shapes in the device."""
            columns = seen
            size = np.maximum(columns.sum(1), 1e-12) / y.sum()
            columns = columns / size[:, None]
            if b is not None:   # its amount is known: 1, with some error
                columns = np.vstack([columns, b])
            if not len(columns):
                return np.zeros(0), y * weight, columns
            known = np.zeros(len(columns))
            known[-1] = b is not None
            trust = 1.0
            for _ in range(2):
                matrix = np.vstack([(columns * weight).T, known * trust / BG_ERROR])
                target = np.append(y * weight, known[-1] * trust / BG_ERROR)
                amounts, _ = nnls(matrix, target, maxiter=2000)
                left = target - matrix @ amounts
                # If the shapes do not match, the spectrum says less about the background than its counts suggest
                if trust > 1.0 or (trust := np.sqrt(np.mean(left[:-1] ** 2))) <= 1.0:
                    break
            return amounts, left, columns

        setting = priors[:, 0].copy()
        if len(shapes):
            found = least_squares(
                lambda z: np.append(solve(self.seen(shapes, edges, priors[:, 0] + z * priors[:, 1]), y)[1], z), np.zeros(4),
                bounds=(-3, 3), diff_step=0.05, max_nfev=12)
            setting = priors[:, 0] + found.x * priors[:, 1]
        seen = self.seen(shapes, edges, setting)
        amounts, _, columns = solve(seen, y)
        curves = amounts[:, None] * columns
        parts = []
        for i, label in enumerate(labels):
            curve = curves[:len(shapes)][owner == i].sum(0)
            parts.append(Part(label, float(curve.sum()), 0.0, curve))
        ground = Part("", float(curves[-1].sum()), 0.0, curves[-1]) if b is not None else None

        def add_errors(seed):
            rng, totals = np.random.default_rng(seed), []
            for _ in range(REPEATS):
                # Other shapes of each source: half of them. And other noise, around the fit
                use = np.flatnonzero(rng.random(len(shapes)) < 0.5)
                again, _, c = solve(seen[use], curves.sum(0) + rng.standard_normal(len(y)) / weight)
                sums = again * c.sum(1)
                own = np.bincount(owner[use], sums[:len(use)], len(labels)) if len(use) else np.zeros(len(labels))
                totals.append(np.append(own, sums[-1] if b is not None else 0.0))
            errors = np.sqrt(np.mean((np.array(totals) - np.append(
                np.bincount(owner, curves[:len(shapes)].sum(1), len(labels)) if len(shapes) else np.zeros(len(labels)),
                curves[-1].sum() if b is not None else 0.0)) ** 2, axis=0))
            for part, error in zip(parts + ([ground] if ground else []), [*errors[:len(parts)], errors[-1]]):
                part.error = float(error)

        largest_first = sorted(parts, key=lambda part: -part.counts)
        return Composition(edges, y, 1.0 / weight, ground, largest_first, float(setting[0])), add_errors
