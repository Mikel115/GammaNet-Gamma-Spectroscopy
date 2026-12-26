"""
Regions of interest: fit of the peaks in a section of the spectrum. No Qt here.

Each region is a smooth continuum (a straight line, or a parabola if it has several peaks) plus one Gaussian per peak,
with free position, width and area. If that does not find a peak, only the area is fitted, with the typical width: at the
energy that the user asked for or at the middle of the region. That gives a meaningful upper limit. If the user has a background, it is subtracted before, and
its own statistical error counts. The errors are statistical, one sigma.
"""
import csv
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from gammanet.background import fwhm_kev, significant_peaks

SIGMA_TO_FWHM = 2.354820045
HALF_WIDTH = 1.4          # of an automatic region, in FWHM to each side of the peak
WIDTH_RANGE = (0.5, 1.7)  # allowed FWHM, relative to the typical one
MAX_PEAKS = 5             # in a region: with more, the fit is not stable
MIN_KEV = 20.0
DETECTED_SIGMA = 3.0      # a peak below this many times its error is not detected


@dataclass
class Region:
    low: float   # keV
    high: float
    target: float | None = None  # energy that the user asked for


@dataclass
class FittedPeak:
    center: float         # keV
    center_error: float
    fwhm: float           # keV
    fwhm_error: float
    area: float           # net counts
    area_error: float
    limit: float          # detection limit, in counts (Currie, 95%)
    fixed: bool = False   # nothing was found: the center and the width were set, not fitted

    @property
    def detected(self):
        return self.area >= DETECTED_SIGMA * self.area_error

    @property
    def reliable(self):
        """Whether the fit can tell if there is a peak. If its area is not clear of its error, but any of them is above
        the detection limit, the peak and the continuum are mixed up: neither the area nor the limit mean anything."""
        return self.detected or max(abs(self.area), self.area_error) <= self.limit

    @property
    def resolution(self):
        return 100.0 * self.fwhm / self.center


@dataclass
class RegionFit:
    region: Region
    peaks: list = field(default_factory=list)  # empty if the fit was not possible
    energies: np.ndarray | None = None
    net: np.ndarray | None = None          # counts per channel, without the background
    error: np.ndarray | None = None
    model: np.ndarray | None = None
    continuum: np.ndarray | None = None
    chi2: float = 0.0                      # per degree of freedom: around 1 in a good fit

    @property
    def residuals(self):
        """In sigmas."""
        return (self.net - self.model) / self.error


def around(energy) -> Region:
    """Region for one peak at `energy`."""
    half = HALF_WIDTH * float(fwhm_kev(energy))
    return Region(max(MIN_KEV, energy - half), energy + half)


def peak_energies(energies, counts, min_snr=3.5, scaled_bg=None, bg_scale=1.0) -> list[float]:
    """Energies of the detected peaks. To fit several regions of a spectrum, find them once and pass them on."""
    peaks, _, _ = significant_peaks(energies, counts, min_snr, scaled_bg, bg_scale)
    return [float(e) for e in energies[peaks]]


def find_regions(energies, counts, min_snr=3.5, scaled_bg=None, bg_scale=1.0, peaks=None) -> list[Region]:
    """A region for each detected peak. Peaks that overlap share it, because they can only be fitted together."""
    if peaks is None:
        peaks = peak_energies(energies, counts, min_snr, scaled_bg, bg_scale)
    regions, inside, last = [], 0, 0.0
    for energy in peaks:
        if energy < MIN_KEV:
            continue
        new = around(energy)
        if regions and new.low < regions[-1].high and inside < MAX_PEAKS:
            regions[-1].high = max(regions[-1].high, new.high)
            inside += 1
        else:
            if regions and new.low < regions[-1].high:
                regions[-1].high = new.low = (last + energy) / 2
            regions.append(new)
            inside = 1
        last = energy
    end = float(energies[-1])
    return [Region(r.low, min(r.high, end)) for r in regions]


def fit_regions(regions, energies, counts, min_snr=3.5, scaled_bg=None, bg_scale=1.0, known=(), peaks=None) -> list[RegionFit]:
    """
    `counts` is the raw spectrum and `scaled_bg` the background already multiplied by `bg_scale`, or None. `known`:
    energies where there has to be a peak too, even if it was not detected apart from its neighbours.
    `peaks`: what peak_energies() gives, if it is known.
    """
    if peaks is None:
        peaks = peak_energies(energies, counts, min_snr, scaled_bg, bg_scale)
    peaks = peaks + [k for k in known if all(abs(k - p) > 0.6 * float(fwhm_kev(k)) for p in peaks)]
    return [_fit(r, energies, counts, sorted(peaks), scaled_bg, bg_scale) for r in regions]


def _fit(region, energies, counts, peaks, scaled_bg, bg_scale) -> RegionFit:
    inside = (energies >= region.low) & (energies <= region.high)
    e = energies[inside].astype(float)
    raw = counts[inside].astype(float)
    bg = np.zeros(len(e)) if scaled_bg is None else np.asarray(scaled_bg, dtype=float)[inside]
    centers = [float(p) for p in peaks if region.low < p < region.high][:MAX_PEAKS]
    if len(e) < 3 * max(len(centers), 1) + 5 or raw.sum() <= 0:
        return RegionFit(region)
    net = raw - bg
    width = np.gradient(energies.astype(float))[inside]  # keV per channel
    middle, half = (e[0] + e[-1]) / 2, (e[-1] - e[0]) / 2
    edge = max(2, len(e) // 10)
    left, right = np.mean((net / width)[:edge]), np.mean((net / width)[-edge:])
    target = region.target if region.target is not None and region.low < region.target < region.high else None
    if target is not None and any(abs(c - target) < 0.5 * float(fwhm_kev(target)) for c in centers):
        target = None  # it is one of the detected peaks
    detected = bool(centers)
    if not detected and target is None:  # the highest point above the line, or the middle if there is none
        above = net / width - np.interp(e, (e[0], e[-1]), (left, right))
        smooth = np.convolve(above, np.ones(5) / 5, mode="same")
        best = edge + int(np.argmax(smooth[edge:-edge]))
        centers = [float(e[best]) if smooth[best] > 0 else middle]

    x = (e - middle) / half

    def gaussian(center, fwhm, area):
        sigma = fwhm / SIGMA_TO_FWHM
        return area * width / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((e - center) / sigma) ** 2)

    def solve(peaks):
        """`peaks`: (center, whether its position and width are fitted too) pairs."""
        shapes = [width, x * width] + ([x ** 2 * width] if len(peaks) > 1 else [])
        n = len(shapes)

        def expand(p):
            """(center, fwhm, area) and place of the area in `p`, for each peak."""
            i = n
            for center, free in peaks:
                yield (*p[i:i + 3], i + 2) if free else (center, float(fwhm_kev(center)), p[i], i)
                i += 3 if free else 1

        def model(_, *p):
            return (sum(a * shape for a, shape in zip(p, shapes))
                    + sum(gaussian(center, fwhm, area) for center, fwhm, area, _ in expand(p)))

        def slopes(_, *p):
            """Derivatives of the model: without them, the fit has to try a small change of each parameter."""
            columns = list(shapes)
            for (center, fwhm, area, _), (_, free) in zip(expand(p), peaks):
                unit = gaussian(center, fwhm, 1.0)
                if free:
                    sigma = fwhm / SIGMA_TO_FWHM
                    u = (e - center) / sigma
                    columns += [area * unit * u / sigma, area * unit * (u ** 2 - 1) / fwhm]
                columns.append(unit)
            return np.stack(columns, axis=1)

        start = [(left + right) / 2, (right - left) / 2, 0.0][:n]
        low, high = [-np.inf] * n, [np.inf] * n
        for center, free in peaks:
            typical = float(fwhm_kev(center))
            height = max(float(np.interp(center, e, net / width) - np.interp(center, (e[0], e[-1]), (left, right))), 0.0)
            if free:
                start += [center, typical]
                low += [center - 0.5 * typical, WIDTH_RANGE[0] * typical]
                high += [center + 0.5 * typical, WIDTH_RANGE[1] * typical]
            start.append(height * typical * 1.064)
            low.append(-np.inf)
            high.append(np.inf)
        first_error = np.sqrt(np.maximum(raw, 1.0) + bg * bg_scale)

        def fit(start, scale):
            """(parameters, their covariance, model, its error)"""
            # The first time with the error of the data; then with that of the model, which is not biased with few counts
            error = first_error
            for _ in range(3):
                fitted, covariance = curve_fit(model, e, net, start, sigma=error, absolute_sigma=True, bounds=(low, high),
                                               x_scale=scale, max_nfev=400, method="trf", jac=slopes)
                start = np.clip(fitted, np.nextafter(low, np.inf), np.nextafter(high, -np.inf))
                scale = np.maximum(np.abs(start), 1.0)
                shown = model(e, *fitted)
                error = np.sqrt(np.maximum(shown + bg, 1.0) + bg * bg_scale)
            return fitted, covariance, shown, error

        def nearer(start):
            """(start, scale) with the best heights and continuum for its positions and widths."""
            linear = [*range(n), *(i for *_, i in expand(start))]
            start = np.array(start)
            start[linear] = 1.0
            columns = slopes(e, *start)[:, linear] / first_error[:, None]
            size = np.linalg.norm(columns, axis=0)
            start[linear] = np.linalg.lstsq(columns / size, net / first_error, rcond=None)[0] / size
            scale = np.maximum(np.abs(start), 1.0)
            scale[linear] = np.maximum(np.abs(start[linear]), 1.0 / size)
            return start, scale

        try:
            try:
                fitted, covariance, shown, error = fit(start, np.maximum(np.abs(start), 1.0))
            except RuntimeError:   # too slow
                fitted, covariance, shown, error = fit(*nearer(start))
        except (RuntimeError, ValueError):  # it does not converge
            return RegionFit(region, [], e, net, first_error)
        if not np.all(np.isfinite(covariance)):
            return RegionFit(region, [], e, net, error)
        errors = np.sqrt(np.diag(covariance))
        result = RegionFit(region, [], e, net, error, shown, sum(a * shape for a, shape in zip(fitted, shapes)))
        result.chi2 = float(np.sum(result.residuals ** 2) / (len(e) - len(fitted)))
        for (center, fwhm, area, i), (_, free) in zip(expand([float(v) for v in fitted]), peaks):
            under = np.abs(e - center) <= 1.25 * fwhm
            others = shown - gaussian(center, fwhm, area)
            blank = max(float(np.sum((others + bg)[under])), 0.0)             # what there is there without the peak
            known = max(float(np.sum((others + bg * bg_scale)[under])), 0.0)  # and the variance of its estimate
            center_error, fwhm_error = (float(errors[i - 2]), float(errors[i - 1])) if free else (0.0, 0.0)
            result.peaks.append(FittedPeak(center, center_error, fwhm, fwhm_error, area, float(errors[i]),
                                           2.71 + 3.29 * float(np.sqrt(blank + known)), not free))
        return result

    if centers:
        wanted = [(c, True) for c in centers] + ([(target, False)] if target is not None else [])
        result = solve(sorted(wanted))
        if any(p.detected and not p.fixed for p in result.peaks):
            return result
    return solve([(target if target is not None else centers[0] if detected else middle, False)])


def write_csv(path, rows, live_time_s):
    """`rows`: (RegionFit, FittedPeak, line) for each peak; `line` is the isotope with its energy, or empty."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Low (keV)", "High (keV)", "Line", "Centroid (keV)", "Center error", "FWHM (keV)", "FWHM error",
                         "Resolution (%)", "Net area", "Area error", "Net cps", "Detection limit (counts)", "Detected",
                         "Chi2/dof"])
        for fit, p, line in rows:
            writer.writerow([f"{fit.region.low:.1f}", f"{fit.region.high:.1f}", line, f"{p.center:.2f}",
                             f"{p.center_error:.2f}", f"{p.fwhm:.2f}", f"{p.fwhm_error:.2f}", f"{p.resolution:.2f}",
                             f"{p.area:.1f}", f"{p.area_error:.1f}", f"{p.area / live_time_s:.5f}" if live_time_s else "",
                             f"{p.limit:.1f}", "yes" if p.detected else "no" if p.reliable else "unreliable fit", f"{fit.chi2:.2f}"])
