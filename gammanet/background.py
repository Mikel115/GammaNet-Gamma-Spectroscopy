"""
The user's own background: storage per device, checks and use in the analysis.

The background depends on the place and on the detector, so each user measures their own. It is
stored in the user's configuration folder (never in the repository), one file per serial number.
No Qt here: the app and the benchmark share this module.
"""
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks

MAX_AGE_DAYS = 30
MIN_BACKGROUND_S = 600         # shorter backgrounds are too noisy to be saved by the assistant
MAX_CAL_SHIFT_KEV = 5.0        # largest tolerated energy difference below 1500 keV
FORMAT_VERSION = 1
MIN_AREA_SIGMA = 3.0           # a peak with a smaller area, in units of its error, is taken as noise


def config_dir() -> str:
    """Per-user configuration folder; GAMMANET_CONFIG_DIR overrides it (used for testing)."""
    override = os.environ.get("GAMMANET_CONFIG_DIR")
    if override:
        return override
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "GammaNet")


@dataclass
class Background:
    energies: np.ndarray        # device calibration, without the custom Th-232 one
    counts: np.ndarray
    live_time_s: float | None
    serial: str | None = None
    measured_at: float | None = None  # Unix time
    source: str = ""

    def age_days(self, now=None):
        if self.measured_at is None:
            return None
        return max(0.0, ((time.time() if now is None else now) - self.measured_at) / 86400.0)

    def is_old(self, now=None):
        age = self.age_days(now)
        return age is not None and age > MAX_AGE_DAYS

    def same_calibration(self, energies) -> bool:
        """Whether the device still has the calibration the background was measured with."""
        if energies is None or len(energies) != len(self.energies):
            return False
        band = self.energies < 1500.0
        return bool(np.max(np.abs(np.asarray(energies)[band] - self.energies[band]), initial=0.0) <= MAX_CAL_SHIFT_KEV)


def _path(serial: str) -> str:
    return os.path.join(config_dir(), f"background_{re.sub(r'[^A-Za-z0-9_-]', '_', serial)}.json")


def save_background(bg: Background) -> str:
    """Write the background of `bg.serial`, replacing the previous one. Returns the path."""
    if not bg.serial:
        raise ValueError("A background without a serial number cannot be stored")
    os.makedirs(config_dir(), exist_ok=True)
    data = asdict(bg)
    data.update(version=FORMAT_VERSION, energies=np.asarray(bg.energies).tolist(), counts=np.asarray(bg.counts).tolist())
    path = _path(bg.serial)
    if os.path.exists(path):  # keep the previous one, in case this was a mistake
        os.replace(path, path + ".bak")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)
    return path


def load_background(serial: str) -> Background | None:
    """Stored background of a device, or None if it does not exist or cannot be read."""
    try:
        with open(_path(serial), "r", encoding="utf-8") as f:
            data = json.load(f)
        energies = np.array(data["energies"], dtype=float)
        counts = np.array(data["counts"], dtype=float)
        live = data.get("live_time_s")
        when = data.get("measured_at")
        if (data.get("serial") != serial or energies.ndim != 1 or len(energies) < 10 or energies.shape != counts.shape
                or not np.all(np.isfinite(energies)) or not np.all(np.isfinite(counts)) or np.any(counts < 0)):
            return None
        return Background(energies, counts, float(live) if live else None, serial,
                          float(when) if when else None, str(data.get("source", "")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def delete_background(serial: str):
    """Forget the background of a device, and its previous copy."""
    for path in (_path(serial), _path(serial) + ".bak"):
        if os.path.exists(path):
            os.remove(path)


def rebin(energies, bg_energies, bg_counts):
    """Background counts on another energy axis, keeping the counts per keV."""
    if len(energies) == len(bg_energies) and np.allclose(energies, bg_energies):
        return np.asarray(bg_counts, dtype=float).copy()
    density = np.asarray(bg_counts, dtype=float) / np.clip(np.gradient(bg_energies), 1e-6, None)
    return np.interp(energies, bg_energies, density, left=0.0, right=0.0) * np.gradient(energies)


# ------------------------------------------------------------------
# Peak detection
# ------------------------------------------------------------------
def detect_peaks(energies, counts, min_snr=3.5, scaled_bg=None, bg_scale=1.0):
    """
    Peaks of `counts`: (channel indices, counts above the local baseline).

    If a background has been subtracted from `counts`, pass it as `scaled_bg` together with the
    factor applied to it: its statistical noise stays in the result and has to be counted.
    """
    if len(counts) == 0 or np.max(counts) < 10:
        return np.array([], dtype=int), np.array([])
    kernel = np.ones(5) / 5
    smoothed = np.convolve(counts, kernel, mode="same")
    log_smoothed = np.log1p(np.clip(smoothed, 0.0, None))
    peaks, props = find_peaks(log_smoothed, prominence=0.13, distance=8)
    min_peak_counts = max(12.0, float(np.max(smoothed)) * 0.004)
    bg_var = np.convolve(scaled_bg, kernel, mode="same") * (1.0 + bg_scale) if scaled_bg is not None else None
    kept, net = [], []
    n_ch = len(smoothed)
    for i, p in enumerate(peaks):
        if smoothed[p] < min_peak_counts:
            continue
        left = max(0, min(int(props["left_bases"][i]), n_ch - 1))
        right = max(0, min(int(props["right_bases"][i]), n_ch - 1))
        base = 0.5 * (float(smoothed[left]) + float(smoothed[right]))
        net_c = max(0.0, float(smoothed[p]) - base)
        variance = base + (float(bg_var[p]) if bg_var is not None else 0.0)
        if net_c / np.sqrt(max(variance, 1.0)) >= min_snr and net_c >= 6.0:
            kept.append(p)
            net.append(net_c)
    return np.array(kept, dtype=int), np.array(net, dtype=float)


@dataclass
class PeakArea:
    first: int            # channels of the region, both included
    last: int
    base: np.ndarray      # line under the peak, in counts per channel
    area: float           # counts above it
    error: float          # statistical, one sigma

    @property
    def percent(self):
        return 100.0 * self.error / self.area


def fwhm_kev(energy):
    """Typical width of a peak in a Radiacode: 8.5% at 662 keV."""
    return 0.085 * 661.7 * np.sqrt(np.maximum(energy, 10.0) / 661.7)


def peak_areas(energies, counts, peaks, scaled_bg=None, bg_scale=1.0):
    """
    Net area of each peak of `peaks` (channels, in order): a PeakArea, or None if it is not above its error.

    The region is 1.55 times the width of the peak to each side, or up to the valley if there is another
    peak before. The line under it joins the means of the channels at both ends. Peaks that overlap share
    the line, from the first to the last of them, because the valley between them is above it. `counts` is
    the raw spectrum; pass the scaled background, and its factor, if it has to be subtracted.
    """
    counts = np.asarray(counts, dtype=float)
    net = counts if scaled_bg is None else counts - scaled_bg
    noise = counts if scaled_bg is None else counts + scaled_bg * bg_scale
    smoothed = np.convolve(net, np.ones(5) / 5, mode="same")
    peaks = [int(p) for p in peaks]
    widths = [float(fwhm_kev(energies[p])) for p in peaks]
    valleys = [int(a + np.argmin(smoothed[a:b + 1])) for a, b in zip(peaks[:-1], peaks[1:])]
    overlap = [energies[b] - energies[a] < 1.1 * (wa + wb)
               for a, b, wa, wb in zip(peaks[:-1], peaks[1:], widths[:-1], widths[1:])]
    first = [max(int(np.searchsorted(energies, energies[p] - 1.55 * w)), valleys[i - 1] if i else 0)
             for i, (p, w) in enumerate(zip(peaks, widths))]
    last = [min(int(np.searchsorted(energies, energies[p] + 1.55 * w, side="right")) - 1,
                valleys[i] if i < len(valleys) else len(net) - 1)
            for i, (p, w) in enumerate(zip(peaks, widths))]
    areas = []
    start = 0
    while start < len(peaks):
        end = start
        while end < len(overlap) and overlap[end]:
            end += 1
        group = _group_areas(net, noise, peaks[start:end + 1], first[start:end + 1], last[start:end + 1])
        for i, area in enumerate(group, start):  # a long line can pass over a small peak: it is measured alone
            areas.append(area or _group_areas(net, noise, peaks[i:i + 1], first[i:i + 1], last[i:i + 1])[0])
        start = end + 1
    return areas


def significant_peaks(energies, counts, min_snr=3.5, scaled_bg=None, bg_scale=1.0):
    """
    Peaks of the raw spectrum `counts` whose net area is at least MIN_AREA_SIGMA times its error:
    (channel indices, counts above the local baseline, areas).

    detect_peaks only looks at the height, and on a steep continuum it takes noise for peaks. The least
    significant one is discarded each time, because without it the region of its neighbours changes.
    """
    net = counts if scaled_bg is None else np.clip(counts - scaled_bg, 0.0, None)
    peaks, heights = detect_peaks(energies, net, min_snr, scaled_bg, bg_scale)
    while len(peaks):
        areas = peak_areas(energies, counts, peaks, scaled_bg, bg_scale)
        sigmas = [a.area / a.error if a else 0.0 for a in areas]
        worst = int(np.argmin(sigmas))
        if sigmas[worst] >= MIN_AREA_SIGMA:
            return peaks, heights, areas
        peaks, heights = np.delete(peaks, worst), np.delete(heights, worst)
    return peaks, heights, []


def _group_areas(net, noise, peaks, first, last):
    """Areas of one peak, or of several that overlap, over the line that joins both ends of the group."""
    lo, hi = first[0], last[-1]
    m = max(1, min((hi - lo + 1) // (6 * len(peaks)), 6))  # channels averaged at each end
    if hi - lo < 4 or peaks[0] < lo + m or peaks[-1] > hi - m:
        return [None] * len(peaks)
    # The line goes through the middle of each group of channels
    x0, x1 = lo + (m - 1) / 2, hi - (m - 1) / 2
    y0, y1 = net[lo:lo + m].mean(), net[hi - m + 1:hi + 1].mean()
    v0, v1 = noise[lo:lo + m].sum() / m ** 2, noise[hi - m + 1:hi + 1].sum() / m ** 2
    areas = []
    for a, b in zip(first, last):
        t = (np.arange(a, b + 1) - x0) / (x1 - x0)
        base = y0 + (y1 - y0) * t
        inside = slice(max(a, lo + m) - a, min(b, hi - m) - a + 1)
        area = float((net[a:b + 1] - base)[inside].sum())
        left, right = (1.0 - t)[inside].sum(), t[inside].sum()  # weight of each end in the counts taken off
        error = float(np.sqrt(max(noise[a:b + 1][inside].sum() + left ** 2 * v0 + right ** 2 * v1, 1.0)))
        areas.append(PeakArea(a, b, base, area, error) if area > error else None)
    return areas


# ------------------------------------------------------------------
# Natural series and K-40: are they more than the background?
# ------------------------------------------------------------------
_RADIUM_LINES = (295.2, 351.9, 609.3, 1764.5)
NATURAL_LINES = {
    "K-40": (1460.8,),
    "Serie Th-232": (238.6, 583.2, 911.2, 2614.5),
    "Serie Ra-226": _RADIUM_LINES,
    "Serie U-238": _RADIUM_LINES,
}
MIN_EXCESS_SIGMA = 3.0
# The background itself changes between measurements, radon above all: part of it counts as uncertainty
BG_VARIATION = {"K-40": 0.10, "Serie Th-232": 0.15, "Serie Ra-226": 0.30, "Serie U-238": 0.30}


def _peak_area(energies, counts, line):
    """(area above the continuum, variance) in a window around `line`; continuum from both sides."""
    fwhm = fwhm_kev(line)
    d = np.abs(energies - line)
    window, sides = d <= 0.6 * fwhm, (d > 0.9 * fwhm) & (d <= 1.5 * fwhm)
    if window.sum() < 3 or sides.sum() < 3:
        return 0.0, 0.0
    k = window.sum() / sides.sum()
    return float(counts[window].sum() - k * counts[sides].sum()), float(counts[window].sum() + k * k * counts[sides].sum())


def excess_sigma(label, energies, counts, scaled_bg, bg_scale):
    """
    Significance of the excess of a natural class over the background, adding its main lines.
    `counts` is the raw spectrum and `scaled_bg` the background already multiplied by `bg_scale`.
    """
    area = variance = bg_area = 0.0
    for line in NATURAL_LINES[label]:
        a, v = _peak_area(energies, counts, line)
        b, bv = _peak_area(energies, scaled_bg, line)
        area += a - b
        variance += v + bv * bg_scale
        bg_area += max(b, 0.0)
    variance += (BG_VARIATION[label] * bg_area) ** 2
    return area / np.sqrt(max(variance, 1.0))


def may_be_background(label, energies, counts, scaled_bg, bg_scale) -> bool:
    """Whether a natural class could be just the background (no significant excess over it)."""
    return label in NATURAL_LINES and excess_sigma(label, energies, counts, scaled_bg, bg_scale) < MIN_EXCESS_SIGMA


# ------------------------------------------------------------------
# Pure beta emitters: an excess without peaks
# ------------------------------------------------------------------
# Set with real spectra of radium, thorium and uranium diluted in a background: above both limits, their peaks
# are always seen. The background itself changes by a few percent, so a small excess proves nothing.
MIN_BETA_SIGMA = 40.0
MIN_BETA_EXCESS = 0.30
MIN_BETA_KEV = 40.0  # below, the threshold of the detector gives the continuum the shape of a peak


def beta_excess(energies, counts, scaled_bg, bg_scale) -> float | None:
    """
    Excess over the background, as a fraction of it, if it is large and no peak explains it; None otherwise.

    This is what a pure beta emitter such as Sr-90/Y-90 gives: betas that enter the detector and
    bremsstrahlung, both continuous. It does not tell which one it is, and a gamma source behind a thick
    shield can look the same. `counts` is the raw spectrum.
    """
    band = energies >= MIN_BETA_KEV
    total, bg = float(np.sum(counts[band])), float(np.sum(scaled_bg[band]))
    excess = total - bg
    if bg <= 0.0 or excess < MIN_BETA_EXCESS * bg or excess < MIN_BETA_SIGMA * np.sqrt(total + bg * bg_scale):
        return None
    peaks, _, _ = significant_peaks(energies, counts, scaled_bg=scaled_bg, bg_scale=bg_scale)
    return None if np.any(energies[peaks] >= MIN_BETA_KEV) else float(np.sum(counts) / np.sum(scaled_bg)) - 1.0
