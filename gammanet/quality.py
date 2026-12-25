"""
Quality control of the detector: the same source, measured now and then in the same place. No Qt here.

The energy, the width and the counts of its main line should only change by chance. Each new measurement is compared
with the previous ones: beyond 2 sigmas it is worth a look, and beyond 3 something has changed. Many in a row on the same
side of the mean are a drift, even if none of them is far from it. The counts are corrected for the decay of the source.
"""
import csv
import json
import math
import os
from dataclasses import asdict, dataclass

import numpy as np

from gammanet.activity import SOURCES, fit_line
from gammanet.background import config_dir
from gammanet.regions import find_regions

LINE = {"Serie Ra-226": 609.3, "Serie U-238": 609.3, "Co-60": 1332.5}   # to follow; the first one of the rest
MIN_BEFORE = 5           # measurements to compare with
WARNING, ACTION = 2.0, 3.0
DRIFT = 7                # in a row on the same side
OK, WARN, BAD, DRIFTING, FEW = "ok", "warning", "action", "drift", "few"
QUANTITIES = ("energy", "resolution", "rate")
FORMAT_VERSION = 1


@dataclass
class Check:
    serial: str
    source: str
    when: float              # Unix time
    energy: float            # measured, keV
    energy_error: float
    resolution: float        # FWHM, % of the energy
    resolution_error: float
    rate: float              # net counts per second
    rate_error: float


def line_of(source) -> float:
    return LINE.get(source, SOURCES[source].lines[0][0])


def measure(source, serial, when, energies, counts, seconds, background=None, bg_scale=1.0) -> Check | None:
    """None if its line is not clear. `background` is already multiplied by `bg_scale`."""
    energy = line_of(source)
    data = (energies, counts, 3.5, background, bg_scale)
    every = SOURCES[source].lines + SOURCES[source].others
    share = next(line[1] for line in every if line[0] == energy)
    fit = fit_line(energy, find_regions(*data), [e for e, s, *_ in every if e != energy and s > 0.3 * share], *data)
    if fit is None or fit[0].fixed or not fit[0].detected:
        return None
    peak, chi2 = fit
    worse = max(1.0, math.sqrt(chi2))
    return Check(serial, source, when, peak.center, peak.center_error * worse, peak.resolution,
                 100 * peak.fwhm_error * worse / peak.center, peak.area / seconds, peak.area_error * worse / seconds)


def values(checks, quantity):
    """(values, errors) of the checks of one source, in order of date. The rate is as if it had not decayed since the first."""
    y = np.array([getattr(c, quantity) for c in checks], float)
    e = np.array([getattr(c, quantity + "_error") for c in checks], float)
    if quantity == "rate" and checks:
        days = np.array([(c.when - checks[0].when) / 86400 for c in checks])
        growth = 2.0 ** (days / SOURCES[checks[0].source].half_life_days)
        y, e = y * growth, e * growth
    return y, e


def limits(y, e):
    """(mean, sigma) that the previous values allow. The spread cannot be less than their own errors."""
    return float(np.mean(y)), max(float(np.std(y, ddof=1)), float(np.sqrt(np.mean(e ** 2))))


def judge(y, e) -> list:
    """State of each value, compared with those before it."""
    out, clean = [], []      # clean: those that are not out of control, which would widen the limits
    for i in range(len(y)):
        if len(clean) < MIN_BEFORE:
            out.append(FEW)
            clean.append(i)
            continue
        mean, sigma = limits(y[clean], e[clean])
        # The mean is not exact either
        far = abs(y[i] - mean) / math.hypot(sigma, sigma / math.sqrt(len(clean)))
        state = BAD if far > ACTION else WARN if far > WARNING else OK
        if state != BAD:
            clean.append(i)
            row = y[max(0, i - DRIFT + 1):i + 1] - mean
            if len(row) == DRIFT and i >= DRIFT + MIN_BEFORE - 1 and (np.all(row > 0) or np.all(row < 0)):
                state = DRIFTING
        out.append(state)
    return out


# --- Stored checks ---
def _path():
    return os.path.join(config_dir(), "quality.json")


def load_checks() -> list:
    """In order of date; those that cannot be read are left out."""
    try:
        with open(_path(), encoding="utf-8") as f:
            stored = json.load(f)["checks"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    out = []
    for item in stored if isinstance(stored, list) else []:
        try:
            check = Check(**item)
            if check.source in SOURCES and all(math.isfinite(v) for v in list(item.values())[2:]):
                out.append(check)
        except TypeError:
            pass
    return sorted(out, key=lambda c: c.when)


def save_checks(checks):
    os.makedirs(config_dir(), exist_ok=True)
    with open(_path() + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"version": FORMAT_VERSION, "checks": [asdict(c) for c in checks]}, f, indent=1)
    os.replace(_path() + ".tmp", _path())


def write_csv(path, checks, date):
    """`date` gives the text of a time."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Energy (keV)", "Error (keV)", "Resolution (%)", "Error (%)", "Net cps", "Error (cps)", "State"])
        states = list(zip(*(judge(*values(checks, q)) for q in QUANTITIES)))
        for c, state in zip(checks, states):
            writer.writerow([date(c.when), f"{c.energy:.2f}", f"{c.energy_error:.2f}", f"{c.resolution:.2f}", f"{c.resolution_error:.2f}",
                             f"{c.rate:.4f}", f"{c.rate_error:.4f}", " / ".join(f"{q}: {s}" for q, s in zip(QUANTITIES, state))])
