"""
Refined peaks: the lines that explain a spectrum, with the blur of the detector taken off. No Qt here.

The whole spectrum is fitted as a few narrow lines plus a smooth continuum. Each line gives a Gaussian with the width of
the detector at its energy, and also what Geant4 says that such photons leave out of the peak: without it, the Compton
edges look like peaks. Lines are added one at a time while they improve the fit clearly, so two that overlap come out
as two only if the counts are enough to tell. How narrow a peak can be depends on the resolution of the detector: see
gammanet/resolution.py. If it is not well known, a peak has to be wider than all that it could be to be taken as two.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from scipy.special import ndtr

from gammanet.background import fwhm_kev
from gammanet.network import edges_of

SIGMA_TO_FWHM = 2.354820045
FIRST_KEV, LAST_KEV = 50.0, 2850.0
BIN_WIDTH = 0.125          # of the width of a peak, but at least one channel
KNOTS = 2.5                # distance between those of the continuum, in widths of a peak
MODEL_ERROR = 0.02         # of the model in each bin: neither the simulation nor the calibration are perfect
MIN_COUNTS = 300
MIN_SIGMA = 4.5            # a line has to improve the fit at least this much
CLOSEST = 0.45             # lines nearer than this, in widths, are one
MAX_LINES = 40
# What comes with each line besides its peak: usual amount and its error. The rest of what it leaves in the crystal,
# relative to the simulation, and photons that arrive after losing energy in the sample or in what is around, for each
# one that arrives straight: a little, going forwards, or almost all that they can, coming back
WITH_IT = ((1.0, 0.25), (0.1, 0.3), (0.1, 0.3))
USUAL_TAIL, TAIL_ERROR = np.array(WITH_IT).T
LEAST, MOST = np.array((0.2, 0.0, 0.0)), 3.0
FORWARDS, BACKWARDS = (0.0, 1.0), (1.5, 2.0)   # 1 - cos of the angle
WIDER = 1.5                # how much wider than expected the peaks are taken to look for lines, in errors of the width
MARGIN = 1.3               # the errors of the fit are too small, because its model is not perfect: see bench/refined_peaks.py
OVERLAP = 1.2              # lines nearer than this, in widths, are marked as overlapped


@dataclass(frozen=True)
class Resolution:
    """Width of the peaks: FWHM = percent / 100 * sqrt(661.7 E) * (E / 661.7) ** slope."""
    percent: float = 8.5      # at 662 keV
    slope: float = 0.0
    error: float = 0.06       # relative, one sigma, where it was measured
    slope_error: float = 0.05

    def fwhm(self, energy):
        energy = np.maximum(energy, 10.0)
        return self.percent / 100.0 * np.sqrt(661.7 * energy) * (energy / 661.7) ** self.slope

    def error_at(self, energy):
        """Relative error of the width, larger far from the usual sources."""
        return np.hypot(self.error, self.slope_error * np.log(np.maximum(energy, 10.0) / 661.7))


@dataclass
class Line:
    energy: float          # keV, with the calibration in use
    energy_error: float    # one sigma: the counts and the width of the detector
    area: float            # counts of the peak
    area_error: float
    sigma: float           # how much the fit needs it, in sigmas
    fwhm: float            # of the detector at that energy
    overlapped: bool = False


@dataclass
class Sharpened:
    edges: np.ndarray      # of the bins, keV
    counts: np.ndarray     # in each bin, without the background if there is one
    error: np.ndarray      # of the difference with the model
    model: np.ndarray
    continuum: np.ndarray  # what is not in the peaks
    lines: list = field(default_factory=list)

    @property
    def residuals(self):
        return (self.counts - self.model) / self.error

    @property
    def chi2(self):
        return float(np.mean(self.residuals ** 2))


class Tails:
    """`path`: the file written by training/peak_tails.py."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.edges = data["edges"].astype(float)
            self.tails, self.efficiency = data["tails"].astype(float), data["efficiency"].astype(float)
        self.centres = (self.edges[1:] + self.edges[:-1]) / 2
        self.scattered = [self._scatter(limits) for limits in (FORWARDS, BACKWARDS)]

    def _scatter(self, limits):
        """Photons of each energy after one Compton scattering, for each one of the first energy: Klein-Nishina."""
        turn = np.linspace(*limits, 201)
        turn = (turn[1:] + turn[:-1]) / 2
        out = np.zeros((len(self.centres),) * 2)
        for i, energy in enumerate(self.centres):
            left = 1.0 / (1.0 + energy / 511.0 * turn)
            weight = left ** 2 * (left + 1 / left - 1 + (1 - turn) ** 2)
            out[i] = np.histogram(energy * left, self.edges, weights=weight / weight.sum())[0]
        return out


class _Fitter:
    """The spectrum in bins, and what a line of any energy gives in them, for one resolution or `wider` times its error more."""

    def __init__(self, tails, crystal, edges, y, extra, resolution, wider=0.0):
        self.edges, self.y, self.extra, self.resolution, self.wider = edges, y, extra, resolution, wider
        self.centres, self.width = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
        self.inputs = tails.centres
        sigma = self.fwhm(tails.centres) / SIGMA_TO_FWHM
        blur = np.diff(ndtr(np.clip((edges[None] - tails.centres[:, None]) / sigma[:, None], -9, 9)), axis=1)
        whole = blur + tails.tails[crystal] @ blur
        efficiency = np.maximum(tails.efficiency[crystal], 1e-9)
        # A matrix for each thing of WITH_IT: a row for each energy of the line
        self.along = np.stack([tails.tails[crystal] @ blur] + [(s * efficiency / efficiency[:, None]) @ whole for s in tails.scattered])
        self.splines = self._splines()

    def fwhm(self, energy):
        return self.resolution.fwhm(energy) * (1.0 + self.wider * self.resolution.error_at(energy))

    def _splines(self):
        """Smooth curves for what does not come from the lines, or comes from photons that have lost energy before."""
        first, last = self.edges[0], self.edges[-1]
        knots = [first]
        while knots[-1] < last:
            knots.append(knots[-1] + KNOTS * float(self.fwhm(knots[-1])))
        knots = np.array(knots)
        knots = np.r_[first + (knots[:-1] - first) * (last - first) / (knots[-1] - first), last]
        t = np.r_[[first] * 3, knots, [last] * 3]
        return BSpline.design_matrix(np.clip(self.centres, first, last), t, 3).toarray() * self.width[:, None]

    def peaks(self, energies):
        """(peaks, their derivatives with the energy, what comes with them), a column for each energy, per count of the peak."""
        energies = np.atleast_1d(np.asarray(energies, float))
        sigma = self.fwhm(energies) / SIGMA_TO_FWHM
        z = np.clip((self.edges[:, None] - energies) / sigma, -9, 9)
        bell = np.exp(-0.5 * z ** 2) / (sigma * np.sqrt(2 * np.pi))
        place = np.clip(np.interp(energies, self.inputs, np.arange(len(self.inputs))), 0, len(self.inputs) - 1.001)
        i = place.astype(int)
        part = place - i
        return np.diff(ndtr(z), axis=0), -np.diff(bell, axis=0), (
            (1 - part)[:, None] * self.along[:, i] + part[:, None] * self.along[:, i + 1]).transpose(0, 2, 1)

    def variance(self, model):
        return np.maximum(model, 0.0) + self.extra + 1.0 + (MODEL_ERROR * model) ** 2

    def _linear(self, energies, weight, tail, start):
        """The best amounts for those energies, in a dictionary with all that the next step needs."""
        n, m = self.splines.shape[1], len(energies)
        peak, slope, out = self.peaks(energies) if m else (np.zeros((len(self.y), 0)), np.zeros((len(self.y), 0)), np.zeros((len(tail), len(self.y), 0)))
        columns = np.hstack([self.splines, peak + np.tensordot(tail, out, 1)])
        size = np.linalg.norm(columns * weight[:, None], axis=0) + 1e-12
        amounts = nnls(columns * weight[:, None] / size, self.y * weight, maxiter=50 * columns.shape[1])[0] / size
        model = columns @ amounts
        chi2 = float(np.sum(((self.y - model) * weight) ** 2))
        if m:
            chi2 += float(np.sum(((tail - USUAL_TAIL) / TAIL_ERROR) ** 2)) + float(np.sum(((energies - start) * self.hold(start)) ** 2))
        return dict(chi2=chi2, energies=energies, start=start, areas=amounts[n:], model=model, amounts=amounts, tail=tail, columns=columns,
                    peak=peak, slope=slope, out=out)

    def hold(self, start):
        """1 / sigma of how far the energies can go from the first ones: here, nothing is known."""
        return np.zeros(len(start))

    def solve(self, energies, weight, tail, steps=0):
        """Best amounts for those energies or, with `steps`, for the best energies and tail near them."""
        start = np.array(energies, float)
        best = self._linear(start, weight, tail, start)
        reach = 0.6 * self.fwhm(start)
        for _ in range(steps if len(start) else 0):
            move, better = self._step(best, weight), None
            for part in (1.0, 0.4, 0.12):
                trial = self._linear(np.clip(best["energies"] + part * move[:len(start)], start - reach, start + reach), weight,
                                     np.clip(best["tail"] + part * move[len(start):], LEAST, MOST), start)
                if trial["chi2"] < best["chi2"]:
                    better = trial
                    break
            if better is None:
                break
            gained, best = best["chi2"] - better["chi2"], better
            if gained < 0.02:
                break
        return best

    def _matrix(self, best, weight):
        """Derivatives of the model with everything that the fit can change: amounts above 0, energies, and the tail."""
        used = np.flatnonzero(best["amounts"] > 0)
        moved = np.hstack([best["slope"] * best["areas"], (best["out"] @ best["areas"]).T])
        matrix = np.hstack([best["columns"][:, used], moved]) * weight[:, None]
        known = np.append(self.hold(best["start"]), 1.0 / TAIL_ERROR)   # below, a row for what is known of each energy and of the tail
        return used, np.vstack([matrix, np.hstack([np.zeros((len(known), len(used))), np.diag(known)])])

    def _step(self, best, weight):
        used, matrix = self._matrix(best, weight)
        known = np.append((best["start"] - best["energies"]) * self.hold(best["start"]), (USUAL_TAIL - best["tail"]) / TAIL_ERROR)
        target = np.append((self.y - best["model"]) * weight, known)
        size = np.linalg.norm(matrix, axis=0) + 1e-9
        move = (np.linalg.lstsq(matrix / size, target, rcond=1e-6)[0] / size)[len(used):]
        limit = np.append(0.25 * self.fwhm(best["energies"]), 0.3 * np.ones(len(TAIL_ERROR)))
        return np.clip(move, -limit, limit)

    def errors(self, best, weight):
        """(of the energies, of the areas), one sigma."""
        used, matrix = self._matrix(best, weight)
        size = np.linalg.norm(matrix, axis=0) + 1e-9
        spread = np.sqrt(np.maximum(np.diag(np.linalg.pinv((matrix / size).T @ (matrix / size), rcond=1e-9)), 0.0)) / size
        m, n = len(best["energies"]), self.splines.shape[1]
        areas = np.zeros(m)
        for place, column in enumerate(used):
            if column >= n:
                areas[column - n] = spread[place]
        return spread[len(used):len(used) + m], areas

    def missing(self, best, weight, grid):
        """How much each line of `grid` would improve the fit, in sigmas, if the amounts of the others could change."""
        used, matrix = self._matrix(best, weight)
        matrix = matrix[:len(self.y)]
        base = np.linalg.qr(matrix / (np.linalg.norm(matrix, axis=0) + 1e-9))[0]
        peak, _, out = grid
        new = (peak + np.tensordot(best["tail"], out, 1)) * weight[:, None]
        size = np.sqrt((new ** 2).sum(0))
        new = new - base @ (base.T @ new)
        return new.T @ ((self.y - best["model"]) * weight) / np.sqrt((new ** 2).sum(0) + 0.01 * size ** 2)


def _bins(energies, counts, resolution):
    """(edges, first channel of each bin): whole channels, so that the noise of each bin is its own."""
    limits = edges_of(energies)
    first = max(int(np.searchsorted(limits, FIRST_KEV)), 0)
    last = int(np.searchsorted(limits, min(LAST_KEV, limits[-1]), side="right")) - 1
    chosen = [first]
    while chosen[-1] < last:
        want = limits[chosen[-1]] + BIN_WIDTH * float(resolution.fwhm(limits[chosen[-1]]))
        chosen.append(max(chosen[-1] + 1, int(np.searchsorted(limits, want + 1e-6, side="right")) - 1))
    if chosen[-1] > last:
        chosen.pop()
    return limits[chosen], np.array(chosen)


def _add(values, chosen):
    total = np.concatenate([[0.0], np.cumsum(np.asarray(values, float))])
    return np.diff(total[chosen])


def _search(fitter, min_sigma):
    """Energies of the lines: one more each time, and at the end without those that are not needed."""
    grid_energies = [fitter.edges[0] + 0.3 * float(fitter.fwhm(fitter.edges[0]))]
    while grid_energies[-1] < fitter.edges[-1] - 0.4 * float(fitter.fwhm(fitter.edges[-1])):
        grid_energies.append(grid_energies[-1] + 0.15 * float(fitter.fwhm(grid_energies[-1])))
    grid_energies = np.array(grid_energies)
    grid, width = fitter.peaks(grid_energies), fitter.fwhm(grid_energies)
    smooth = np.convolve(np.pad(fitter.y, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    weight = 1 / np.sqrt(fitter.variance(smooth))
    best = fitter.solve([], weight, USUAL_TAIL)
    weight = 1 / np.sqrt(fitter.variance(best["model"]))
    best = fitter.solve([], weight, USUAL_TAIL)
    refused = np.zeros(len(grid_energies), bool)
    while len(best["energies"]) < MAX_LINES:
        score = fitter.missing(best, weight, grid)
        near = np.zeros(len(score), bool)
        for e in best["energies"]:
            near |= np.abs(grid_energies - e) < 0.3 * width
        score[near | refused] = 0.0
        place = int(np.argmax(score))
        if score[place] < 0.6 * min_sigma:
            break
        new = fitter.solve(np.append(best["energies"], grid_energies[place]), weight, best["tail"], steps=8)
        new = _join(fitter, new, weight)
        if len(new["energies"]) <= len(best["energies"]) or best["chi2"] - new["chi2"] < min_sigma ** 2:
            refused |= np.abs(grid_energies - grid_energies[place]) < 0.3 * width
            continue
        weight = 1 / np.sqrt(fitter.variance(new["model"]))
        best = fitter.solve(new["energies"], weight, new["tail"], steps=3)
        refused[:] = False
    return _prune(fitter, best, weight, min_sigma)


def _join(fitter, best, weight):
    """Without the lines that have no counts, and with those that are too near each other as one."""
    while True:
        order = np.argsort(best["energies"])
        e, a = best["energies"][order], best["areas"][order]
        keep = a > 0
        for i in range(len(e) - 1):
            if keep[i] and keep[i + 1] and e[i + 1] - e[i] < CLOSEST * float(fitter.fwhm(e[i])):
                e[i + 1] = (e[i] * a[i] + e[i + 1] * a[i + 1]) / (a[i] + a[i + 1])
                keep[i] = False
                break
        if keep.all():
            return best
        best = fitter.solve(e[keep], weight, best["tail"], steps=4)


def _prune(fitter, best, weight, min_sigma):
    """(fit, sigmas of each line) without the lines that the others can replace."""
    while len(best["energies"]):
        sigmas = []
        for i in range(len(best["energies"])):
            others = fitter.solve(np.delete(best["energies"], i), weight, best["tail"], steps=4)
            sigmas.append(np.sqrt(max(others["chi2"] - best["chi2"], 0.0)))
        worst = int(np.argmin(sigmas))
        if sigmas[worst] >= min_sigma:
            return best, np.array(sigmas), weight
        best = _join(fitter, fitter.solve(np.delete(best["energies"], worst), weight, best["tail"], steps=6), weight)
    return best, np.zeros(0), weight


def sharpen(tails, energies, counts, resolution=Resolution(), crystal=1, background=None, bg_scale=1.0,
            min_sigma=MIN_SIGMA) -> Sharpened | None:
    """
    `counts` is the raw spectrum, without the overflow channels, and `background` the one of the user, already multiplied
    by `bg_scale`, or None. None if there are too few counts.
    """
    energies, counts = np.asarray(energies, float), np.asarray(counts, float)
    edges, chosen = _bins(energies, counts, resolution)
    raw = _add(counts, chosen)
    if len(raw) < 40 or raw.sum() < MIN_COUNTS:
        return None
    back = _add(background, chosen) if background is not None else np.zeros(len(raw))
    y, extra = raw - back, back * (1.0 + bg_scale)
    # With the widest peaks that the detector could give: what needs two lines even so, are two
    wide = _Fitter(tails, crystal, edges, y, extra, resolution, WIDER)
    found, sigmas, weight = _search(wide, min_sigma)
    # And they have to be needed also if the peaks are narrower: a width that is wrong leaves excesses beside a strong peak
    narrow = _Fitter(tails, crystal, edges, y, extra, resolution, -1.0)
    usual = _Fitter(tails, crystal, edges, y, extra, resolution)
    for fitter in (narrow, usual):
        best = fitter.solve(found["energies"], weight, found["tail"], steps=10)
        found, sigmas, weight = _prune(fitter, best, 1 / np.sqrt(fitter.variance(best["model"])), min_sigma)
    best = found
    weight = 1 / np.sqrt(usual.variance(best["model"]))
    best = usual.solve(best["energies"], weight, best["tail"], steps=6)
    result = Sharpened(edges, y, 1 / weight, best["model"], best["model"] - best["peak"] @ best["areas"])
    if not len(best["energies"]):
        return result
    energy_error, area_error = usual.errors(best, weight)
    other = _Fitter(tails, crystal, edges, y, extra, resolution, 1.0)
    other = other.solve(best["energies"], weight, best["tail"], steps=6)
    energy_error = np.hypot(MARGIN * energy_error, other["energies"] - best["energies"])
    area_error = np.hypot(MARGIN * area_error, other["areas"] - best["areas"])
    widths = usual.fwhm(best["energies"])
    for i in np.argsort(best["energies"]):
        e = best["energies"][i]
        gaps = np.abs(np.delete(best["energies"], i) - e)
        if best["areas"][i] > 0:
            result.lines.append(Line(float(e), float(energy_error[i]), float(best["areas"][i]), float(area_error[i]),
                                     float(sigmas[i]), float(widths[i]), bool(len(gaps) and gaps.min() < OVERLAP * widths[i])))
    return result
