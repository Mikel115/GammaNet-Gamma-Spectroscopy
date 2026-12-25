"""The same analysis for many spectra, and the sum of several of them. No Qt here."""
import csv
from dataclasses import dataclass, field

import numpy as np

from gammanet import activity as act
from gammanet.background import beta_excess, load_background, rebin, significant_peaks
from gammanet.isotopes import identify_peak, score_isotopes
from gammanet.spectra import Spectrum
from gammanet.verdict import Verdict, judge, supported_isotopes

OVERFLOW = 4   # last channels, which are not used


@dataclass
class Result:
    spectrum: Spectrum
    path: str
    verdict: Verdict
    counts: float
    excess: float | None                         # over the background, as a fraction; None without background
    peaks: list = field(default_factory=list)    # (keV, isotope or "")
    activities: dict = field(default_factory=dict)   # source -> Activity or None; empty without a geometry


def analyse(spectrum, path, network, min_snr=3.5, geometry=None) -> Result:
    """The background is the one saved in the file or, if there is none, the stored one of its detector."""
    energies, counts = spectrum.energies[:-OVERFLOW], spectrum.counts[:-OVERFLOW]
    background = spectrum.background or (load_background(spectrum.serial) if spectrum.serial else None)
    scaled, scale = None, 1.0
    if background is not None and background.live_time_s and spectrum.live_time_s:
        scale = spectrum.live_time_s / background.live_time_s
        aligned = rebin(spectrum.energies, background.energies, background.counts)[:-OVERFLOW]
        scaled = aligned * scale
    peaks, heights, _ = significant_peaks(energies, counts, min_snr=min_snr, scaled_bg=scaled, bg_scale=scale)
    candidates = score_isotopes(energies[peaks], heights) if len(peaks) else []
    predictions = []
    if network is not None and counts.sum() > 0:
        probabilities, shares = network(energies, counts, *((aligned, scale) if scaled is not None else ()))
        predictions = sorted(zip(network.labels, (100.0 * probabilities).tolist(), shares.tolist()), key=lambda item: -item[1])
    total = float(counts.sum())
    excess = total / max(float(scaled.sum()), 1.0) - 1.0 if scaled is not None else None
    beta = scaled is not None and beta_excess(energies, counts, scaled, scale) is not None
    verdict = judge(predictions, candidates, total, excess, beta)
    supported = supported_isotopes(verdict)
    scores = {c["isotope"]: c["confidence"] for c in candidates}
    out = Result(spectrum, path, verdict, total, excess)
    if verdict.state != "few":
        for energy in energies[peaks]:
            match = identify_peak(energy, candidate_scores=scores, supported=supported)
            out.peaks.append((float(energy), match[0] if match else ""))
        if geometry is not None and geometry.serial == (spectrum.serial or "") and scaled is not None:
            sources = [f.label for f in verdict.findings if f.label in act.SOURCES]
            out.activities = act.activities(sources, sources, geometry, energies, counts, spectrum.live_time_s, scaled, scale)
    return out


def add_up(spectra, name) -> Spectrum:
    """
    One spectrum with the counts and the time of all, on the energies of the first one. ValueError, with "detectors" or
    "times", if they cannot be added.
    """
    if len({s.serial for s in spectra}) > 1:
        raise ValueError("detectors")
    if not all(s.live_time_s for s in spectra):
        raise ValueError("times")
    first = spectra[0]
    counts = sum(rebin(first.energies, s.energies, s.counts) for s in spectra)
    dates = [s.measured_at for s in spectra if s.measured_at]
    background = next((s.background for s in spectra if s.background is not None), None)
    return Spectrum(first.energies, np.round(counts), sum(s.live_time_s for s in spectra), name, first.serial,
                    max(dates) if dates else None, background)


def write_csv(path, results, answer, label, date):
    """`answer` gives the text of a verdict, `label` that of a source and `date` that of a time."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["File", "Spectrum", "Measured", "Time (s)", "Counts", "Cps", "Excess over background (%)", "Result", "Peaks (keV)",
                         "Activity (Bq)"])
        for r in results:
            s = r.spectrum
            writer.writerow([
                r.path, s.name, date(s.measured_at) if s.measured_at else "", f"{s.live_time_s:.0f}" if s.live_time_s else "",
                f"{r.counts:.0f}", f"{r.counts / s.live_time_s:.3f}" if s.live_time_s else "",
                f"{100 * r.excess:.1f}" if r.excess is not None else "", answer(r.verdict),
                "; ".join(f"{e:.1f}" + (f" ({label(iso)})" if iso else "") for e, iso in r.peaks),
                "; ".join(f"{label(k)}: {a.value:.4g} +- {a.error:.3g}" if a.value is not None else f"{label(k)}: < {a.limit:.3g}"
                          for k, a in r.activities.items() if a)])
