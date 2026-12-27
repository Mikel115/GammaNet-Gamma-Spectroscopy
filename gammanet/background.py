"""
The user's own background: storage per device, checks and use in the analysis.

The background depends on the place and on the detector, so each user measures their own. It is
stored in the user's configuration folder (never in the repository), one file per serial number.
No Qt here: the app and the benchmark share this module.
"""
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from gammanet.paths import config_dir, write_json

MAX_AGE_DAYS = 30
MIN_BACKGROUND_S = 600         # shorter backgrounds are too noisy to be saved by the assistant
MAX_CAL_SHIFT_KEV = 5.0        # largest tolerated energy difference below 1500 keV
FORMAT_VERSION = 1
MIN_AREA_SIGMA = 3.0           # a peak with a smaller area, in units of its error, is taken as noise
MIN_SEPARATION = 0.85          # of the width of a peak: two equal ones that are closer have no valley between them


@dataclass
class Background:
    energies: np.ndarray        # device calibration, without the custom one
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
    data = asdict(bg)
    data.update(version=FORMAT_VERSION, energies=np.asarray(bg.energies).tolist(), counts=np.asarray(bg.counts).tolist())
    path = _path(bg.serial)
    if os.path.exists(path):  # keep the previous one, in case this was a mistake
        shutil.copyfile(path, path + ".bak")
    write_json(path, data)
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
    # With few counts, noise splits the top of a wide peak in two. The highest one stays
    apart = []
    for i in sorted(range(len(kept)), key=lambda i: -net[i]):
        if all(abs(energies[kept[i]] - energies[kept[j]]) >= MIN_SEPARATION * fwhm_kev(max(energies[kept[i]], energies[kept[j]]))
               for j in apart):
            apart.append(i)
    apart.sort()
    return np.array([kept[i] for i in apart], dtype=int), np.array([net[i] for i in apart], dtype=float)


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


# For small_peaks: counts above the line under the peak, in times their error, for a `min_snr` of 3.5, and
# relative to that line. Measured in real spectra: the 2614 keV peak of Tl-208 gives 24 and 1.0 with thorium,
# and that of K-40 gives 7 and 0.4 in the background. The humps of the continuum stay below 0.15.
SMALL_PEAK_SIGMA = 6.0
SMALL_PEAK_CONTRAST = 0.25
SMALL_PEAK_MIN_KEV = 100.0   # below it, the threshold of the detector looks like a peak


def small_peaks(energies, counts, peaks, min_snr=3.5, scaled_bg=None, bg_scale=1.0):
    """
    Peaks that detect_peaks leaves out because they are tiny next to the highest one: channel indices.

    Each one is compared only with what it has around: the counts in the width of a peak, against those at
    both sides. `peaks` are the ones already found, and nothing is looked for next to them. They are only
    shown, in the plot and in the table of peaks: they do not count for the result.
    """
    energies, counts = np.asarray(energies, dtype=float), np.asarray(counts, dtype=float)
    if len(energies) < 20:
        return np.array([], dtype=int)
    net = counts if scaled_bg is None else counts - scaled_bg
    noise = counts if scaled_bg is None else counts + scaled_bg * bg_scale
    net_sum, noise_sum = np.r_[0.0, np.cumsum(net)], np.r_[0.0, np.cumsum(noise)]
    width = fwhm_kev(energies)
    lo, a, b, hi = (np.searchsorted(energies, energies + k * width) for k in (-1.25, -0.5, 0.5, 1.25))
    ratio = (b - a) / np.maximum((a - lo) + (hi - b), 1)
    line = ratio * (net_sum[a] - net_sum[lo] + net_sum[hi] - net_sum[b])
    area = net_sum[b] - net_sum[a] - line
    error = np.sqrt(np.maximum(noise_sum[b] - noise_sum[a]
                               + ratio ** 2 * (noise_sum[a] - noise_sum[lo] + noise_sum[hi] - noise_sum[b]), 1.0))
    sigmas = area / error
    good = ((sigmas >= SMALL_PEAK_SIGMA * min_snr / 3.5) & (area >= SMALL_PEAK_CONTRAST * np.maximum(line, 1.0))
            & (energies >= SMALL_PEAK_MIN_KEV) & (energies - 1.25 * width > energies[0]) & (hi < len(energies)))
    found, taken = [], [float(energies[p]) for p in peaks]
    smoothed = gaussian_filter1d(net, 4.0)
    for i in sorted(np.flatnonzero(good), key=lambda i: -sigmas[i]):
        if all(abs(energies[i] - e) > 1.25 * width[i] for e in taken):
            taken.append(float(energies[i]))
            near = np.flatnonzero(np.abs(energies - energies[i]) <= 0.3 * width[i])
            found.append(int(near[np.argmax(smoothed[near])]))
    return np.array(sorted(found), dtype=int)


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
