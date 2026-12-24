"""
A single answer from the neural network and the peaks: what there is, how sure it is and why. No Qt here.

The network decides, because in the benchmark with real spectra it makes far fewer mistakes than the peak rules; the
peaks confirm it or lower the confidence. The rules alone never name a source: with few counts, or in rich spectra
such as Ra-226, they match isotopes that are not there.

With the user's background and a weak sample, the fit of the whole spectrum decides instead (see spectrum_fit.py),
because the network does not know what the background is.
"""
import math
from dataclasses import dataclass, field

from gammanet.isotopes import DECAY_CHAINS, PEAK_CONFIDENCE
from gammanet.spectrum_fit import alike

# Total counts, background included. A strong sample reaches them in seconds and a weak one in several minutes, so they
# also set the time. Chosen by diluting real spectra of radium, thorium and uranium in a real background.
MIN_COUNTS = 5000         # below, nothing is said
RELIABLE_COUNTS = 20000   # below, the confidence is never high, and seeing nothing is not a final answer
SEEN_PCT = 50.0           # probability from which the network says that something is there
SURE_PCT = 80.0
# Excess over the background, as a fraction of it
STRONG_EXCESS = 1.0       # above, the network decides alone
CLEAR_EXCESS = 0.30       # below, what the network sees and the fit does not is taken as background
RADON_EXCESS = 0.10       # below, the radium series can be just a change in the radon of the air
RADIUM = {"Serie Ra-226", "Serie U-238"}
NATURAL = {"K-40", "Serie Th-232", "Serie Ra-226", "Serie U-238"}
# Isotopes whose peaks confirm a class that is not just one isotope
CONFIRMED_BY = {
    "Serie Th-232": {"Ac-228", "Pb-212", "Bi-212", "Tl-208"},
    "Serie Ra-226": {"Ra-226", "Pb-214", "Bi-214"},
    "Serie U-238": {"Th-234", "Pa-234m", "Ra-226", "Pb-214", "Bi-214"},
    "Uranio purificado (sin Ra)": {"Th-234", "Pa-234m", "U-235"},
}
# Isotopes that each of those classes contains, as in the training: any of them can be behind a peak. Except Ra-224:
# its line cannot be told apart from that of Pb-212, which is about 11 times stronger in the series
CLASS_ISOTOPES = {
    "Serie Th-232": DECAY_CHAINS["Th-232"] - {"Ra-224"},
    "Serie Ra-226": {"Ra-226", "Pb-214", "Bi-214", "Pb-210"},
    "Serie U-238": DECAY_CHAINS["U-238"] | {"U-235"},
    "Uranio purificado (sin Ra)": {"Th-234", "Pa-234m", "U-235"},
    "Fallout (Fisión reciente)": {"I-131", "Te-132", "I-132", "Mo-99", "Tc-99m", "Ba-140", "La-140", "Xe-133",
                                  "Ru-103", "Ce-141"},
    "Fallout (Fisión persistente)": {"Cs-137", "Cs-134", "Zr-95", "Nb-95", "Ru-106", "Ce-144", "Sb-125"},
    "Activación / Material fisible": {"Co-60", "Mn-54", "Eu-152", "Eu-154", "U-235", "Am-241", "Pu-239"},
}
LEVELS = ("low", "medium", "high")


@dataclass
class Finding:
    label: str                 # class of the network
    level: str                 # one of LEVELS
    probability: float         # %, of the network
    peaks: list = field(default_factory=list)  # isotopes of the rules that confirm it
    background: bool = False   # could be just the user's background
    unchecked: bool = False    # natural, and there is no background to compare it with
    fitted: bool = False       # the fit with the background finds it
    radon: bool = False        # in `background`, because it could be a change in the radon of the air


@dataclass
class Verdict:
    state: str                 # "few" counts, "nothing" seen, only "background", possible "beta" emitter, or "found"
    findings: list = field(default_factory=list)  # the surest first
    missing_counts: int = 0    # how many more are needed: for a first answer if "few", for a reliable one otherwise
    compared: bool = False     # whether the fit with the background was used


def _classes(seen, fit):
    """Classes of the result, from those that the network sees and the fit with the background (None without it)."""
    if fit is None or fit.excess > STRONG_EXCESS:
        return seen or (fit.sure[:1] if fit else [])
    if not fit.sure:
        return seen if fit.excess >= CLEAR_EXCESS else []
    first = fit.sure[0]  # the others can be small differences between the simulated shapes and the real detector
    both = [label for label in seen if any(label == c or alike(label, c) for c in fit.sure + fit.possible)]
    return both if any(label == first or alike(label, first) for label in both) else [first] + both


def judge(predictions, candidates, total_counts, in_background=(), has_background=False, beta=False,
          fit=None) -> Verdict:
    """
    `predictions`: (class, probability in %) pairs of the network. `candidates`: the result of score_isotopes.
    `in_background`: classes that do not clearly exceed the user's background. `beta`: whether there is a large
    excess over it without any peak. It goes before the network, which sometimes sees gamma sources in it.
    `fit`: the result of SpectrumFit, or None if there is no background or its scale is not known.
    """
    if total_counts < MIN_COUNTS:
        return Verdict("few", missing_counts=math.ceil(MIN_COUNTS - total_counts))
    missing = max(0, math.ceil(RELIABLE_COUNTS - total_counts))
    confident = {c["isotope"] for c in candidates if c["confidence"] >= PEAK_CONFIDENCE}
    probability = dict(predictions)
    seen = [label for label, pct in predictions if pct >= SEEN_PCT]
    classes = _classes(seen, fit)
    fitted = {label for label in classes if fit and any(label == c or alike(label, c) for c in fit.sure)}
    radon = bool(classes) and fit is not None and fit.excess < RADON_EXCESS and set(classes) <= RADIUM
    findings = []
    # Of what the network sees and the fit does not, only what looks like the background is mentioned
    for label in classes + [label for label in seen if label in in_background and label not in classes]:
        pct = probability.get(label, 0.0)
        peaks = sorted(confident & CONFIRMED_BY.get(label, {label}))
        enough = 2 if label.startswith("Serie ") else 1  # a series has several isotopes: one may be a coincidence
        rank = (1 if pct >= SURE_PCT or label in fitted else 0) + (1 if len(peaks) >= enough else 0)
        maybe_radon = radon and label in classes
        background = maybe_radon or (label in in_background and label not in fitted)
        unchecked = label in NATURAL and not has_background
        if missing:
            rank = min(rank, 1)
        if background:
            rank = 0
        findings.append(Finding(label, LEVELS[rank], pct, peaks, background, unchecked,
                                label in fitted, maybe_radon))
    if beta:
        return Verdict("beta", findings, missing, fit is not None)
    if not findings:
        return Verdict("nothing", missing_counts=missing, compared=fit is not None)
    findings.sort(key=lambda f: (f.background, -LEVELS.index(f.level), -round(f.probability / 10), f.label in NATURAL))
    return Verdict("background" if all(f.background for f in findings) else "found", findings, missing,
                   fit is not None)


def supported_isotopes(verdict):
    """Isotopes that the result contains, for the labels of the peaks (see identify_peak). None if there is no result."""
    if verdict.state not in ("found", "background"):
        return None
    return set().union(*(CLASS_ISOTOPES.get(f.label, {f.label}) for f in verdict.findings))


def shown_candidates(candidates, matches, supported):
    """
    Candidates of the rules for the table: with a result, only its isotopes and those that label a peak. The rest match
    lines by coincidence. `matches`: what identify_peak gives for each peak. `supported`: see supported_isotopes.
    """
    if supported is None:
        return candidates
    shown = supported | {match[0] for match in matches if match}
    return [c for c in candidates if c["isotope"] in shown]
