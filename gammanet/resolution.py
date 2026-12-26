"""
Resolution of a detector: how wide its peaks are at each energy, measured with known sources. No Qt here.

The lines of the source are known, also those that overlap, so the whole spectrum is fitted with them and only two
numbers of the detector are left to find: its resolution at 662 keV and how it changes with the energy. Each Radiacode
has its own ones, so they are kept in the configuration folder of the user, one file for each serial number.
"""
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from gammanet import sharpen as sh
from gammanet.paths import config_dir, write_json
from gammanet.sharpen import Resolution

# Photons per 100 decays of the first nuclide, with its daughters in equilibrium (ENSDF, checked with those that Geant4
# simulates). Weak lines matter only near a strong one, because they make it wider
LINES = {
    "Th-232": ((129.1, 2.4), (209.3, 3.9), (238.6, 43.6), (241.0, 4.1), (270.2, 3.5), (277.4, 2.3), (300.1, 3.3), (328.0, 3.0), (338.3, 11.3),
               (409.5, 1.9), (463.0, 4.4), (510.8, 8.1), (583.2, 30.5), (727.3, 6.7), (755.3, 1.0), (772.3, 1.5), (785.4, 1.1), (794.9, 4.3),
               (835.7, 1.6), (860.6, 4.5), (911.2, 25.8), (964.8, 5.0), (969.0, 15.8), (1588.2, 3.2), (1620.5, 1.5), (1630.6, 1.5), (2614.5, 35.8)),
    "Ra-226": ((186.2, 3.6), (242.0, 7.3), (295.2, 18.4), (351.9, 35.6), (609.3, 45.5), (665.5, 1.5), (768.4, 4.9), (785.9, 1.1), (806.2, 1.3),
               (934.1, 3.1), (1120.3, 14.9), (1155.2, 1.6), (1238.1, 5.8), (1281.0, 1.4), (1377.7, 4.0), (1401.5, 1.3), (1408.0, 2.4),
               (1509.2, 2.1), (1661.3, 1.0), (1729.6, 2.9), (1764.5, 15.3), (1847.4, 2.0), (2204.1, 4.9)),
    "K-40": ((1460.8, 10.7),),
    "Cs-137": ((661.7, 85.1),),
    "Co-60": ((1173.2, 99.9), (1332.5, 100.0)),
    "Eu-152": ((121.8, 28.4), (244.7, 7.5), (344.3, 26.6), (411.1, 2.2), (444.0, 3.1), (778.9, 13.0), (867.4, 4.2), (964.1, 14.5), (1005.3, 0.7),
               (1085.8, 10.1), (1089.7, 1.7), (1112.1, 13.4), (1212.9, 1.4), (1299.1, 1.6), (1408.0, 20.9)),
    "Na-22": ((511.0, 180.0), (1274.5, 99.9)),
}
# What each one says without the rest, which are found where they are expected
STRONG = {"Th-232": (238.6, 583.2, 911.2), "Ra-226": (295.2, 351.9, 609.3), "K-40": (1460.8,), "Cs-137": (661.7,), "Co-60": (1173.2, 1332.5),
          "Eu-152": (121.8, 344.3, 1408.0), "Na-22": (511.0, 1274.5)}
USUAL = (8.4, 9.0, 7.4)              # % at 662 keV of each crystal: CsI(Tl) of 14 and 10 mm, and GAGG
USUAL_ERROR = 0.07                   # of one detector to another, relative
USUAL_SLOPE_ERROR = 0.05
SLOPE_ERROR = 0.08                   # that a measurement starts from
MIN_SERIES_COUNTS = 1e5              # with many lines that overlap, fewer counts give a wrong width
MIN_ERROR, SERIES_ERROR = 0.012, 0.035  # of a measurement, with one or two clear lines and with many that overlap
CRYSTALS = {"RC-110": 0, "RC-103G": 2}   # the rest have the second one
TOGETHER = 0.45                      # lines nearer than this, in widths, move together
HOLD = 0.1                           # how far the lines are from where they are expected, in widths, one sigma
MAX_SHIFT = 0.45                     # of a line because of the calibration, in widths
FORMAT_VERSION = 1


@dataclass
class Measured:
    serial: str
    percent: float           # at 662 keV
    slope: float
    error: float             # relative, one sigma
    slope_error: float
    sources: list
    when: float              # Unix time

    @property
    def resolution(self):
        return Resolution(self.percent, self.slope, self.error, self.slope_error)


def crystal_of(serial) -> int:
    return CRYSTALS.get((serial or "").rsplit("-", 1)[0], 1)


def usual(serial) -> Resolution:
    """Of a detector that has not been measured: that of its model."""
    return Resolution(USUAL[crystal_of(serial)], 0.0, USUAL_ERROR, USUAL_SLOPE_ERROR)


def _path(serial):
    return os.path.join(config_dir(), f"resolution_{re.sub(r'[^A-Za-z0-9_-]', '_', serial)}.json")


def save(measured: Measured):
    write_json(_path(measured.serial), {"version": FORMAT_VERSION, **asdict(measured)}, indent=2)


def load(serial) -> Measured | None:
    if not serial:
        return None
    try:
        with open(_path(serial), encoding="utf-8") as f:
            data = json.load(f)
        if data.pop("version") != FORMAT_VERSION:
            return None
        found = Measured(**data)
        numbers = (found.percent, found.slope, found.error, found.slope_error, found.when)
        if not all(isinstance(n, (int, float)) and math.isfinite(n) for n in numbers):
            return None
        return found if 3.0 < found.percent < 20.0 and abs(found.slope) < 0.5 and 0.0 < found.error < 0.5 and 0.0 <= found.slope_error < 0.5 else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def delete(serial):
    try:
        os.remove(_path(serial))
    except FileNotFoundError:
        pass


class _Groups(sh._Fitter):
    """As _Fitter, but the first columns are groups of known lines, that move together and share their counts."""

    def __init__(self, groups, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.groups = groups   # for each one, (keV from the main line, share)

    def hold(self, start):
        return 1.0 / (HOLD * self.fwhm(start))

    def peaks(self, energies):
        energies = np.atleast_1d(np.asarray(energies, float))
        owner, places, shares = [], [], []
        for i, energy in enumerate(energies):
            for offset, share in (self.groups[i] if i < len(self.groups) else ((0.0, 1.0),)):
                owner.append(i)
                places.append(energy + offset)
                shares.append(share)
        join = np.zeros((len(places), len(energies)))
        join[np.arange(len(places)), owner] = shares
        return tuple(part @ join for part in super().peaks(places))


def _group(lines, efficiency, resolution):
    """[(energy of the main line, [(offset, share)])], from the strongest to the weakest."""
    left, groups = sorted(((e, p * float(efficiency(e))) for e, p in lines), key=lambda line: -line[1]), []
    while left:
        main = left[0][0]
        near = [line for line in left if abs(line[0] - main) < TOGETHER * float(resolution.fwhm(main))]
        total = sum(counts for _, counts in near)
        groups.append((main, [(e - main, counts / total) for e, counts in near]))
        left = [line for line in left if line not in near]
    return groups


def measure(tails, sources, serial, energies, counts, background=None, bg_scale=1.0, when=None) -> Measured | None:
    """
    Resolution of the detector with a spectrum of `sources` (keys of LINES). None if their lines are not clear.
    `background`: that of the user, already multiplied by `bg_scale`.
    """
    crystal, start = crystal_of(serial), usual(serial)
    energies, counts = np.asarray(energies, float), np.asarray(counts, float)
    edges, chosen = sh._bins(energies, counts, start)
    raw = sh._add(counts, chosen)
    back = sh._add(background, chosen) if background is not None else np.zeros(len(raw))
    series = any(len(LINES[source]) > 3 for source in sources)
    if len(raw) < 40 or raw.sum() < (MIN_SERIES_COUNTS if series else sh.MIN_COUNTS):
        return None
    first = sh.sharpen(tails, energies, counts, start, crystal, background, bg_scale)
    found = {line.energy: line.sigma for line in first.lines}
    near = lambda e: min((x for x in found if abs(x - e) < MAX_SHIFT * float(start.fwhm(e))), key=lambda x: abs(x - e), default=None)
    strong = [e for source in sources for e in STRONG[source]]
    seen = [near(e) for e in strong]
    if not strong or sum(x is not None for x in seen) < 0.6 * len(strong):
        return None
    # The calibration of the device is a little off: the lines that were not seen are as far as their neighbours
    pairs = sorted((e, x) for e, x in zip(strong, seen) if x is not None)
    shift = lambda e: e * float(np.interp(e, [p[0] for p in pairs], [p[1] / p[0] for p in pairs]))
    efficiency = lambda e: np.interp(e, tails.centres, tails.efficiency[crystal])
    lines = [line for source in sources for line in LINES[source]]
    groups = [g for g in _group(lines, efficiency, start) if edges[0] + 0.5 * start.fwhm(g[0]) < shift(g[0]) < edges[-1] - 0.5 * start.fwhm(g[0])]
    places = [near(e) or shift(e) for e, _ in groups]
    # And what is there besides the sources
    others = [x for x in found if all(abs(x - p) > 0.6 * float(start.fwhm(x)) for p in places)]
    y, extra = raw - back, back * (1.0 + bg_scale)
    state = {"energies": np.array(places + others), "tail": sh.USUAL_TAIL}
    weight = 1 / np.sqrt(np.maximum(first.model, 0) + extra + 1.0 + (sh.MODEL_ERROR * first.model) ** 2)

    def left(setting):
        trial = Resolution(start.percent * math.exp(setting[0]), setting[1])
        fitter = _Groups([shape for _, shape in groups], tails, crystal, edges, y, extra, trial)
        best = fitter.solve(state["energies"], weight, state["tail"], steps=8)
        state["last"] = best
        return np.concatenate([(y - best["model"]) * weight, (best["tail"] - sh.USUAL_TAIL) / sh.TAIL_ERROR,
                               [setting[0] / (2 * USUAL_ERROR), setting[1] / SLOPE_ERROR]])

    # The fit can stay in a wrong place, so it starts from the best of a few
    cost = lambda setting: float(np.sum(left(setting) ** 2))
    state["setting"] = np.array(min(((p, s) for p in np.linspace(-0.24, 0.24, 9) for s in (-0.08, 0.0, 0.08)), key=cost))
    cost(state["setting"])
    state |= {"energies": state["last"]["energies"], "tail": state["last"]["tail"]}
    for _ in range(2):   # the second time, from the energies of the first
        # The numbers go around 1 because the steps of least_squares are relative to them
        fit = least_squares(lambda x: left(x - 1), 1 + state["setting"], bounds=([0.5, 0.7], [1.5, 1.3]), diff_step=0.01,
                            max_nfev=12)
        setting = fit.x - 1
        left(setting)
        state |= {"setting": setting, "energies": state["last"]["energies"], "tail": state["last"]["tail"]}
    spread = np.linalg.pinv(fit.jac.T @ fit.jac) * max(1.0, float(np.mean(fit.fun ** 2)))
    # The error where the peaks are: one number for all the energies that the sources cover
    where = np.log(np.array([p[0] for p in pairs]) / 661.7)
    error = max(math.sqrt(max(spread[0, 0] + 2 * w * spread[0, 1] + w ** 2 * spread[1, 1], 0.0)) for w in where)
    if error > USUAL_ERROR:
        return None
    return Measured(serial, float(start.percent * math.exp(setting[0])), float(setting[1]), float(math.hypot(error, SERIES_ERROR if series else MIN_ERROR)),
                    float(math.hypot(math.sqrt(max(spread[1, 1], 0.0)), 0.02)), list(sources),
                    time.time() if when is None else when)
