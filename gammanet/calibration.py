"""Energy calibration with the gamma lines of known sources. No Qt here."""
from dataclasses import dataclass

import numpy as np

from gammanet.background import fwhm_kev

# Each source: lines (keV) that a Radiacode sees apart from the others of the same source, and its other strong lines
SOURCES = {
    "Th-232": ((238.6, 583.2, 911.2, 2614.5), (338.3, 969.0)),         # with its daughters
    "Ra-226": ((186.2, 351.9, 609.3, 1120.3, 1764.5), (242.0, 295.2)),  # with its daughters
    "K-40": ((1460.8,), ()),
    "Cs-137": ((661.7,), ()),
    "Am-241": ((59.5,), ()),
    "Co-60": ((1173.2, 1332.5), ()),
    "Eu-152": ((121.8, 344.3, 778.9, 1408.0), (244.7, 964.1, 1112.1)),
    "Na-22": ((511.0, 1274.5), ()),
}
MIN_SIGNIFICANCE = 5.0
MIN_TOP_KEV = 500.0  # 2 keV of error in a lower peak would be tens of keV at high energies
# How the calibration of the device is corrected
GAIN, LINE, CURVE = "gain", "line", "curve"
# Those that are enough on their own
SINGLE_SOURCES = [source for source, (lines, _) in SOURCES.items() if lines[-1] >= MIN_TOP_KEV]


@dataclass
class Peak:
    source: str
    energy: float  # the real one
    channel: float
    before: float  # energies that both calibrations give to the peak
    after: float = 0.0


@dataclass
class Calibration:
    coefficients: tuple  # energy = a0 + a1 * channel + a2 * channel ** 2
    kind: str
    peaks: list
    missing: list  # (source, energy) of the lines that were not found

    @property
    def doubtful(self) -> bool:
        """Whether the peaks found do not look like the lines of the sources chosen."""
        return len(self.missing) > len(self.peaks) or self.error("before") > 3.0 or self.error("after") > 1.2

    def error(self, when: str) -> float:
        """RMS distance of the peaks to their energies, in %, "before" or "after"."""
        return float(100 * np.sqrt(np.mean([(getattr(p, when) / p.energy - 1) ** 2 for p in self.peaks])))


def lines_for(sources) -> list:
    """(source, energy) of the lines to look for. Those that another source would hide are left out."""
    chosen = []
    for source in sources:
        others = [e for other in sources if other != source for group in SOURCES[other] for e in group]
        chosen += [(source, e) for e in SOURCES[source][0] if all(abs(e - o) > fwhm_kev(e) for o in others)]
    return sorted(chosen, key=lambda line: line[1])


def _fit_bell(x, y, center, sigma):
    """Height of a gaussian over a straight line, and the squared error of the fit."""
    columns = np.stack([np.exp(-0.5 * ((x - center) / sigma) ** 2), x - x.mean(), np.ones(len(x))], axis=1)
    found = np.linalg.lstsq(columns, y, rcond=None)[0]
    return found[0], float(np.sum((columns @ found - y) ** 2))


def find_line(energies, counts, energy):
    """
    Channel of the peak of a line, with less error than a channel, or None if it is not clear.

    First, with the width of the detector, the place near the line where the peak has the most counts for its error: that
    way it also finds wide and weak ones. Then the centre and the width that fit it best, in a grid that is made finer.
    """
    middle = int(np.argmin(np.abs(energies - energy)))
    width = fwhm_kev(energy) / np.gradient(energies)[middle]  # in channels
    sigma, half = width / 2.355, int(0.9 * width + 0.5)
    centers = range(max(half, int(middle - 0.6 * width)), min(len(counts) - half, int(middle + 0.6 * width) + 2))
    if half < 3 or len(centers) < 3:
        return None
    clear = []
    for c in centers:
        y = counts[c - half:c + half + 1]
        height, _ = _fit_bell(np.arange(c - half, c + half + 1.0), y, c, sigma)
        clear.append(height * sigma * 2.507 / np.sqrt(max(y.sum(), 1.0)))
    best = int(np.argmax(clear))
    if clear[best] < MIN_SIGNIFICANCE or best in (0, len(clear) - 1):  # at an end, it is the side of something else
        return None
    center, spread = float(centers[best]), sigma
    x, y = np.arange(center - half, center + half + 1), counts[centers[best] - half:centers[best] + half + 1]
    step_c, step_s = 0.3 * width, 0.4 * sigma
    for _ in range(8):
        tries = []
        for c in center + step_c * np.linspace(-1, 1, 9):
            for s in np.clip(spread + step_s * np.linspace(-1, 1, 9), 0.6 * sigma, 1.5 * sigma):
                height, error = _fit_bell(x, y, c, s)
                if height > 0:
                    tries.append((error, float(c), float(s)))
        if not tries:
            return None
        _, center, spread = min(tries)
        step_c, step_s = step_c / 2.5, step_s / 2.5
    return center


def calibrate(energies, counts, sources) -> Calibration | None:
    """
    New calibration from a spectrum with those sources, or None if no line above 500 keV is clear.

    The peaks of a Radiacode are up to 1 or 2% away from any smooth curve, so a few lines say little about the energies far
    from them. Only with lines from low energies to above 2000 keV a new curve is fitted. Otherwise the one of the device
    is kept, and corrected with a straight line or, if the lines are few or near each other, only with a factor.
    """
    size = len(counts) - 4 if len(counts) > 10 else len(counts)  # the last 4 channels hold the overflow
    e, c = np.asarray(energies[:size], dtype=float), np.asarray(counts[:size], dtype=float)
    channels = np.arange(size, dtype=float)
    peaks, missing = [], []
    for source, energy in lines_for(sources):
        channel = find_line(e, c, energy)
        if channel is None:
            missing.append((source, energy))
        else:
            peaks.append(Peak(source, energy, channel, float(np.interp(channel, channels, e))))
    if not peaks or peaks[-1].energy < MIN_TOP_KEV:
        return None
    known = np.array([p.energy for p in peaks])
    before = np.array([p.before for p in peaks])
    weights = 1 / np.sqrt(4.0 + (0.01 * known) ** 2)  # that 1% of the energy, and 2 keV
    wide = len(peaks) >= 3 and known[-1] >= 3 * known[0]
    if wide and known[0] <= 400 and known[-1] >= 2000:
        kind, (a2, a1, a0) = CURVE, np.polyfit([p.channel for p in peaks], known, 2, w=weights)
    else:
        if wide:
            kind, (factor, offset) = LINE, np.polyfit(before, known, 1, w=weights)
        else:
            kind, offset = GAIN, 0.0
            factor = np.sum(weights ** 2 * known * before) / np.sum(weights ** 2 * before ** 2)
        a2, a1, a0 = np.polyfit(channels, e, 2) * factor + (0.0, 0.0, offset)
    if a1 <= 0 or a1 + 2 * a2 * size <= 0:
        return None
    for p in peaks:
        p.after = float(a0 + a1 * p.channel + a2 * p.channel ** 2)
    return Calibration((float(a0), float(a1), float(a2)), kind, peaks, missing)
