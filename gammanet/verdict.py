"""
A single answer from the neural network and the peaks: what there is, how sure it is and why. No Qt here.

The network decides: it receives the whole spectrum and, if there is one, the background of the user, and in the
benchmark with real spectra it makes far fewer mistakes than the peak rules. The peaks confirm it or lower the
confidence. The rules alone never name a source: with few counts, or in rich spectra such as Ra-226, they match isotopes
that are not there.
"""
import math
from dataclasses import dataclass, field

from gammanet.isotopes import DECAY_CHAINS, PEAK_CONFIDENCE

# Total counts, background included. A strong sample reaches them in seconds and a weak one in several minutes, so they
# also set the time
MIN_COUNTS = 1000         # below, nothing is said
RELIABLE_COUNTS = 20000   # below, the confidence is never high, and seeing nothing is not a final answer
SEEN_PCT = 80.0           # probability from which something is named: about 1% of the simulated spectra get a wrong name
SURE_PCT = 95.0           # and 0.3% from this one
MAYBE_PCT = 50.0          # from here to SEEN_PCT, it is only mentioned as possible
SMALL_EXCESS = 0.10       # of the background: below, it changes that much by itself, and most of all the radon of the air
RADIUM, URANIUM = "Serie Ra-226", "Serie U-238"
BETA, UNKNOWN = "Emisor beta puro (Sr-90)", "Emisor gamma desconocido"   # neither of them says which isotope it is
POSITRON = "Emisor de positrones (F-18)"
NATURAL = {"K-40", "Serie Th-232", RADIUM, URANIUM}
# Isotopes whose peaks confirm a class that is not just one isotope
CONFIRMED_BY = {
    "Serie Th-232": {"Ac-228", "Pb-212", "Bi-212", "Tl-208"},
    "Serie Ra-226": {"Ra-226", "Pb-214", "Bi-214"},
    "Serie U-238": {"Th-234", "Pa-234m", "Ra-226", "Pb-214", "Bi-214"},
    "Uranio purificado (sin Ra)": {"Th-234", "Pa-234m", "U-235"},
    POSITRON: {"Aniq. e+e-"},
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
    POSITRON: {"Aniq. e+e-"},
}
# Without one of its peaks, these are not said. The network was not trained with X-ray tubes, and it takes the spectra
# of some for Cd-109, whose own X-rays are at 22 keV; the 88 keV peak tells them apart
NEED_A_PEAK = {"Cd-109"}
LEVELS = ("low", "medium", "high")


@dataclass
class Finding:
    label: str                 # class of the network
    level: str                 # one of LEVELS
    probability: float         # %, of the network
    peaks: list = field(default_factory=list)  # isotopes of the rules that confirm it
    unchecked: bool = False    # natural, and there is no background to compare it with


@dataclass
class Verdict:
    # "few" counts, "nothing" seen, only "background", a "beta" emitter or an "unknown" gamma source, or "found"
    state: str
    findings: list = field(default_factory=list)  # the surest first
    missing_counts: int = 0    # how many more are needed: for a first answer if "few", for a reliable one otherwise
    radon: bool = False        # the network also sees radium, but too little of it to tell it from the radon of the air
    beta: float = 0.0          # %, probability that the network gives to a beta emitter, if there is nothing else
    unknown: float = 0.0       # %, and to a source that is none of its classes
    possible: list = field(default_factory=list)  # (class, %) of what may also be there, the most likely first


def judge(predictions, candidates, total_counts, excess=None, beta=False) -> Verdict:
    """
    `predictions`: (class, probability in %, share of the counts) of each class, from the network; the share can be left
    out. `candidates`: the result of score_isotopes. `excess`: how much the sample adds to the background of the user, as
    a fraction of it, or None if there is none. `beta`: whether it is a lot and there are no peaks (see beta_excess).
    """
    if total_counts < MIN_COUNTS:
        return Verdict("few", missing_counts=math.ceil(MIN_COUNTS - total_counts))
    missing = max(0, math.ceil(RELIABLE_COUNTS - total_counts))
    confident = {c["isotope"] for c in candidates if c["confidence"] >= PEAK_CONFIDENCE}
    seen = {label: pct for label, pct, *_ in predictions if pct >= MAYBE_PCT}
    for label in NEED_A_PEAK - confident:
        seen.pop(label, None)
    others = {name: pct if pct >= SEEN_PCT else 0.0 for name, pct in (("beta", seen.get(BETA, 0.0)), ("unknown", seen.get(UNKNOWN, 0.0)))}
    others["radon"] = False
    if seen.get(URANIUM, 0.0) >= min(seen.get(RADIUM, 0.0), SEEN_PCT):   # it contains the series of radium
        seen.pop(RADIUM, None)
    if RADIUM in seen and excess is not None:
        share = {label: s[0] for label, _, *s in predictions if s}.get(RADIUM, 1.0)
        if share * (1 + excess) < SMALL_EXCESS or len(seen) == 1 and excess < SMALL_EXCESS:
            seen.pop(RADIUM)
            others["radon"] = True
    findings = []
    for label, pct in seen.items():
        if pct < SEEN_PCT or label in (BETA, UNKNOWN):
            continue
        peaks = sorted(confident & CONFIRMED_BY.get(label, {label}))
        enough = 2 if label.startswith("Serie ") else 1  # a series has several isotopes: one may be a coincidence
        rank = (1 if pct >= SURE_PCT else 0) + (1 if len(peaks) >= enough else 0)
        findings.append(Finding(label, LEVELS[min(rank, 1) if missing else rank], pct, peaks,
                                label in NATURAL and excess is None))
    findings.sort(key=lambda f: (-LEVELS.index(f.level), -round(f.probability / 10), f.label in NATURAL))
    if findings:
        state = "found"
        others["beta"] = 0.0   # most sources emit betas too: next to another one, they are not a finding
    elif others["unknown"]:
        state = "unknown"
    elif others["beta"] or beta and not set(seen) - {BETA}:   # few counts of a rock have no clear peaks either
        state = "beta"
    else:
        state = "background" if excess is not None and excess < SMALL_EXCESS else "nothing"
    said = {BETA} if state in ("found", "beta") else set()
    if excess is None:
        said |= NATURAL   # they are in every background
    possible = sorted(((label, pct) for label, pct in seen.items() if pct < SEEN_PCT and label not in said), key=lambda item: -item[1])
    return Verdict(state, findings, missing, possible=possible, **others)


def supported_isotopes(verdict):
    """
    Isotopes that the result contains, for the labels of the peaks (see identify_peak). None if there is no result, or if
    there is also something unknown: then the peaks can be of any isotope.
    """
    if verdict.unknown or verdict.state not in ("found", "background"):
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
