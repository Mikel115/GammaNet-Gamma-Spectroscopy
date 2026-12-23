"""
A single answer from the neural network and the peaks: what there is, how sure it is and why. No Qt here.

The network decides, because in the benchmark with real spectra it makes far fewer mistakes than the peak rules; the
peaks confirm it or lower the confidence. The rules alone never name a source: with few counts, or in rich spectra
such as Ra-226, they match isotopes that are not there.
"""
import math
from dataclasses import dataclass, field

# Total counts, background included. A strong sample reaches them in seconds and a weak one in several minutes, so they
# also set the time. Chosen by diluting real spectra of radium, thorium and uranium in a real background.
MIN_COUNTS = 5000         # below, nothing is said
RELIABLE_COUNTS = 20000   # below, the confidence is never high, and seeing nothing is not a final answer
SEEN_PCT = 50.0           # probability from which the network says that something is there
SURE_PCT = 80.0
PEAK_CONFIDENCE = 40.0    # confidence of the rules from which an isotope confirms the network
NATURAL = {"K-40", "Serie Th-232", "Serie Ra-226", "Serie U-238"}
# Isotopes whose peaks confirm a class that is not just one isotope
CONFIRMED_BY = {
    "Serie Th-232": {"Ac-228", "Pb-212", "Bi-212", "Tl-208"},
    "Serie Ra-226": {"Ra-226", "Pb-214", "Bi-214"},
    "Serie U-238": {"Th-234", "Pa-234m", "Ra-226", "Pb-214", "Bi-214"},
    "Uranio purificado (sin Ra)": {"Th-234", "Pa-234m", "U-235"},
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


@dataclass
class Verdict:
    state: str                 # "few" counts, "nothing" seen, only "background", possible "beta" emitter, or "found"
    findings: list = field(default_factory=list)  # the surest first
    missing_counts: int = 0    # how many more are needed: for a first answer if "few", for a reliable one otherwise


def judge(predictions, candidates, total_counts, in_background=(), has_background=False, beta=False) -> Verdict:
    """
    `predictions`: (class, probability in %) pairs of the network. `candidates`: the result of score_isotopes.
    `in_background`: classes that do not clearly exceed the user's background. `beta`: whether there is a large
    excess over it without any peak. It goes before the network, which sometimes sees gamma sources in it.
    """
    if total_counts < MIN_COUNTS:
        return Verdict("few", missing_counts=math.ceil(MIN_COUNTS - total_counts))
    missing = max(0, math.ceil(RELIABLE_COUNTS - total_counts))
    confident = {c["isotope"] for c in candidates if c["confidence"] >= PEAK_CONFIDENCE}
    findings = []
    for label, pct in predictions:
        if pct < SEEN_PCT:
            continue
        peaks = sorted(confident & CONFIRMED_BY.get(label, {label}))
        enough = 2 if label.startswith("Serie ") else 1  # a series has several isotopes: one may be a coincidence
        rank = (1 if pct >= SURE_PCT else 0) + (1 if len(peaks) >= enough else 0)
        background = label in in_background
        unchecked = label in NATURAL and not has_background
        if missing:
            rank = min(rank, 1)
        if background:
            rank = 0
        findings.append(Finding(label, LEVELS[rank], pct, peaks, background, unchecked))
    if beta:
        return Verdict("beta", findings, missing)
    if not findings:
        return Verdict("nothing", missing_counts=missing)
    findings.sort(key=lambda f: (f.background, -LEVELS.index(f.level), -round(f.probability / 10), f.label in NATURAL))
    return Verdict("background" if all(f.background for f in findings) else "found", findings, missing)
