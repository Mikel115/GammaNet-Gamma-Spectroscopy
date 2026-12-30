"""
Lines of the network that looks for the peaks that could be a single one. NumPy only, no Qt here.

The network does not know which sources there are, and sometimes it draws a peak as two. If the identified sources have
only one line there, and one peak explains the counts as well as two, both are marked. Nothing is taken off: a weak line
hidden beside a known one gives the same counts, and in the tests about 5 of each 100 of them were marked too.
"""
import numpy as np

from gammanet import sharpen as sh
from gammanet.isotopes import _LINES_BY_ISOTOPE
from gammanet.verdict import CLASS_ISOTOPES

WIDTHS = (-1.5, -0.75, 0.0, 0.75, 1.5, 2.25)   # of the peaks, in errors of the resolution
MOST = 4.0               # what the fit can lose with one peak instead of two, in chi2: with more, true lines are marked too
FARTHEST = 1.6           # two lines, in widths of a peak, to be the same one
AROUND = 4.0             # what is fitted at each side of the two lines, in widths: the whole spectrum takes many seconds
LEAST_INTENSITY = 0.05   # of the strongest line there: the rest do not count


def lines_of(labels):
    """[(energy, intensity)] of all that those sources have."""
    isotopes = set().union(*(CLASS_ISOTOPES.get(label, {label}) for label in labels)) if labels else set()
    return sorted((e, i) for isotope in isotopes for e, i, _ in _LINES_BY_ISOTOPE.get(isotope, ()))


def _only_line(known, first, last, width):
    """Energy of the only line that there is around those two, or None."""
    here = [(e, i) for e, i in known if first - 0.5 * width < e < last + 0.5 * width]
    here = [(e, i) for e, i in here if i > LEAST_INTENSITY * max(q[1] for q in here)]
    if not here or here[-1][0] - here[0][0] > 0.4 * width:
        return None
    energy = sum(e * i for e, i in here) / sum(i for _, i in here)
    return energy if first - 0.4 * width < energy < last + 0.4 * width else None


def _loss(fitters, y, energies, areas, i, line, width):
    """(chi2 that is lost with one peak instead of i and i + 1, its energy, its area)"""
    mean = float(np.average(energies[i:i + 2], weights=np.maximum(areas[i:i + 2], 1e-9)))
    nearest = min(energies[i:i + 2], key=lambda e: abs(e - line))
    joined = [np.r_[energies[:i], e, energies[i + 2:]] for e in (mean, nearest)]
    smooth = np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    two = one = None
    for wider, fitter in zip(WIDTHS, fitters):
        weight = 1 / np.sqrt(fitter.variance(smooth))
        for start in [energies] + joined:
            fit = fitter.solve(start, weight, sh.USUAL_TAIL, steps=5)
            chi2 = fit["chi2"] + wider ** 2
            if start is energies:
                if two is None or chi2 < two[0]:
                    two = (chi2, fit, weight)
            elif abs(fit["energies"][i] - line) < 0.35 * width and (one is None or chi2 < one[0]):   # it has to be that line
                one = (chi2, fit)
    if one is None:
        return np.inf, 0.0, 0.0
    # Where the model is not good, its errors are larger
    near = np.abs(fitters[0].centres - line) < 2 * width
    worse = max(1.0, float(np.mean(((y - two[1]["model"]) * two[2])[near] ** 2)))
    return (one[0] - two[0]) / worse, float(one[1]["energies"][i]), float(one[1]["areas"][i])


def mark(tails, found, labels, energies, counts, resolution, crystal):
    """Sets `maybe_one` in the lines of `found`, by energy, that could be one. `counts`: as measured, with the background."""
    for line in found:
        line.maybe_one = False
    known = lines_of(labels)
    if not known or len(found) < 2:
        return found
    edges, chosen = sh._bins(energies, counts, resolution)
    y = sh._add(counts, chosen)
    if len(y) < 40 or y.sum() < sh.MIN_COUNTS:
        return found
    places = np.clip([l.energy for l in found], edges[0] + 1, edges[-1] - 1)
    areas, members = np.array([l.area for l in found]), [[l] for l in found]
    tried = {}               # joining two lines does not change what is far from them
    while True:
        best = None
        for i in range(len(places) - 1):
            width = float(resolution.fwhm(places[i + 1]))
            line = _only_line(known, places[i], places[i + 1], width) if places[i + 1] - places[i] <= FARTHEST * width else None
            if line is None:
                continue
            first, last = places[i] - AROUND * float(resolution.fwhm(places[i])), places[i + 1] + AROUND * width
            a, b = max(int(np.searchsorted(edges, first)) - 1, 0), min(int(np.searchsorted(edges, last)), len(y))
            inside = np.flatnonzero((places > edges[a]) & (places < edges[b]))
            key = (i - inside[0], *places[inside])
            if key not in tried:
                fitters = [sh._Fitter(tails, crystal, edges[a:b + 1], y[a:b], np.zeros(b - a), resolution, w) for w in WIDTHS]
                tried[key] = _loss(fitters, y[a:b], places[inside], areas[inside], i - inside[0], line, width)
            trial = (*tried[key], i)
            if best is None or trial[0] < best[0]:
                best = trial
        if best is None or best[0] > MOST:
            break
        _, energy, area, i = best
        members[i:i + 2] = [members[i] + members[i + 1]]
        places, areas = np.r_[places[:i], energy, places[i + 2:]], np.r_[areas[:i], area, areas[i + 2:]]
    for group in members:
        for line in group:
            line.maybe_one = len(group) > 1
    return found
