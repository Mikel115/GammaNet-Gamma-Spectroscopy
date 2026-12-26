"""
What is known of each isotope of the library, and whether its lines are in a spectrum. No Qt here.

An isotope is not there only because one of its lines matches a peak: all those that should be seen have to be there, in
the right proportion. The expected counts of each line come from its intensity and from the simulated efficiency of the
crystal, taking the line that should give most counts as the reference.
"""
import math
from dataclasses import dataclass

from gammanet.activity import CURVE_KEV, Geometry, fit_line
from gammanet.background import fwhm_kev
from gammanet.isotopes import ISOTOPE_LIBRARY
from gammanet.regions import find_regions, peak_energies

MINUTE, HOUR, DAY, YEAR = 60.0, 3600.0, 86400.0, 365.2422 * 86400.0
NATURAL, FISSION, ACTIVATION, MEDICAL, INDUSTRIAL, ARTEFACT = "natural", "fission", "activation", "medical", "industrial", "artefact"
# Half-life, in seconds, and where it is usually found
NUCLIDES = {
    "K-40": (1.25e9 * YEAR, NATURAL), "Be-7": (53.2 * DAY, NATURAL), "Lu-176": (3.8e10 * YEAR, NATURAL),
    "Th-234": (24.1 * DAY, NATURAL), "Pa-234m": (1.17 * MINUTE, NATURAL), "Ra-226": (1600 * YEAR, NATURAL),
    "Pb-214": (26.8 * MINUTE, NATURAL), "Bi-214": (19.9 * MINUTE, NATURAL), "Pb-210": (22.2 * YEAR, NATURAL),
    "Ac-228": (6.15 * HOUR, NATURAL), "Ra-224": (3.66 * DAY, NATURAL), "Pb-212": (10.64 * HOUR, NATURAL),
    "Bi-212": (60.55 * MINUTE, NATURAL), "Tl-208": (3.053 * MINUTE, NATURAL), "U-235": (7.04e8 * YEAR, NATURAL),
    "Cs-137": (30.1 * YEAR, FISSION), "Cs-134": (2.065 * YEAR, FISSION), "I-131": (8.02 * DAY, FISSION),
    "I-132": (2.295 * HOUR, FISSION), "Te-132": (3.204 * DAY, FISSION), "Ba-140": (12.75 * DAY, FISSION),
    "La-140": (1.678 * DAY, FISSION), "Zr-95": (64.03 * DAY, FISSION), "Nb-95": (34.99 * DAY, FISSION),
    "Ru-103": (39.26 * DAY, FISSION), "Ru-106": (1.02 * YEAR, FISSION), "Ce-141": (32.5 * DAY, FISSION),
    "Ce-144": (284.9 * DAY, FISSION), "Sb-125": (2.76 * YEAR, FISSION), "Xe-133": (5.24 * DAY, FISSION),
    "Mo-99": (65.9 * HOUR, MEDICAL), "Tc-99m": (6.01 * HOUR, MEDICAL), "I-123": (13.2 * HOUR, MEDICAL),
    "In-111": (2.80 * DAY, MEDICAL), "Ga-67": (3.26 * DAY, MEDICAL), "Tl-201": (3.04 * DAY, MEDICAL),
    "Lu-177": (6.65 * DAY, MEDICAL), "Sm-153": (46.3 * HOUR, MEDICAL),
    "Co-60": (5.27 * YEAR, ACTIVATION), "Mn-54": (312.2 * DAY, ACTIVATION), "Zn-65": (243.9 * DAY, ACTIVATION),
    "Eu-152": (13.5 * YEAR, ACTIVATION), "Eu-154": (8.6 * YEAR, ACTIVATION),
    "Am-241": (432.6 * YEAR, INDUSTRIAL), "Ba-133": (10.5 * YEAR, INDUSTRIAL), "Cd-109": (461.9 * DAY, INDUSTRIAL),
    "Co-57": (271.8 * DAY, INDUSTRIAL), "Ir-192": (73.83 * DAY, INDUSTRIAL), "Na-22": (2.60 * YEAR, INDUSTRIAL),
    "Se-75": (119.8 * DAY, INDUSTRIAL), "Pu-239": (24110 * YEAR, INDUSTRIAL),
    "Aniq. e+e-": (None, ARTEFACT), "Pb X-ray": (None, ARTEFACT),
}
MIN_INTENSITY = 0.05    # of the main line: weaker ones are not looked for
EXPECTED_INTENSITY = 0.10   # the same, for the lines marked in the plot of the main page
ABSORBED_KEV = 100.0    # below, the sample itself or a thin container can hide a line
LINES = {}              # isotope -> [(keV, relative intensity)], the main one first
for _isotope, _energy, _intensity, _ in ISOTOPE_LIBRARY:
    LINES.setdefault(_isotope, []).append((_energy, _intensity))
for _lines in LINES.values():
    _lines.sort(key=lambda line: (line[1] != 1.0, -line[1]))   # some X-rays are stronger than the main line

# Isotopes whose lines tell the classes of the network that are a series
OF_CLASS = {"Serie Ra-226": ("Pb-214", "Bi-214"), "Serie U-238": ("Pb-214", "Bi-214", "Pa-234m"),
            "Serie Th-232": ("Pb-212", "Ac-228", "Tl-208"), "Uranio purificado (sin Ra)": ("U-235", "Pa-234m")}

SEEN, MISSING, WEAK, SHARED, UNCLEAR = "seen", "missing", "weak", "shared", "unclear"


@dataclass
class Evidence:
    energy: float
    intensity: float       # relative to the main line
    area: float            # net counts, and their error
    error: float
    limit: float
    expected: float        # counts, if the isotope explained the reference line
    state: str             # SEEN, MISSING, WEAK (it may not be seen), SHARED (another source gives most
                           # of it) or UNCLEAR (hidden by its neighbours)


def search(text) -> list:
    """(isotope, keV, relative intensity) that match an energy, the nearest first, or the name of an isotope."""
    text = text.strip().lower()
    try:
        energy = float(text.replace("kev", "").replace(",", "."))
    except ValueError:
        wanted = text.replace("-", "").replace(" ", "")
        return [(isotope, *lines[0]) for isotope, lines in sorted(LINES.items()) if wanted in isotope.lower().replace("-", "")]
    if not 0 < energy < 1e5:
        return []
    width = 0.45 * float(fwhm_kev(energy))
    found = [(isotope, e, i) for isotope, lines in LINES.items() for e, i in lines if abs(e - energy) <= width]
    # A weak line has to be nearer than a strong one to be as likely
    return sorted(found, key=lambda line: abs(line[1] - energy) / width - 0.3 * math.log10(max(line[2], 0.01)))


def summary(lines) -> tuple:
    """(lines seen, lines that should be seen)."""
    seen = sum(line.state == SEEN for line in lines)
    return seen, seen + sum(line.state == MISSING for line in lines)


def left(isotope, seconds) -> float:
    """Fraction that is left after some time."""
    return 0.5 ** (seconds / NUCLIDES[isotope][0])


def _visible_lines(isotope, last):
    """Lines to look for, with those that a Radiacode cannot separate together."""
    groups = []
    for energy, intensity in sorted(LINES[isotope]):
        if not CURVE_KEV[0] <= energy <= min(CURVE_KEV[-1], last):
            continue
        if groups and energy - groups[-1][0] < 0.5 * float(fwhm_kev(energy)):
            e, i = groups[-1]
            groups[-1] = ((e * i + energy * intensity) / (i + intensity), i + intensity)
        else:
            groups.append((energy, intensity))
    return [g for g in groups if g[1] >= MIN_INTENSITY]


def expected_lines(isotopes, last, seen) -> list:
    """
    (isotope, keV, relative intensity) of the lines of `isotopes` that are at none of the peaks in `seen` (keV), up
    to `last`. Lines that would make a single peak are given once, with the strongest of them.
    """
    lines = sorted(((isotope, *line) for isotope in isotopes if isotope in LINES for line in _visible_lines(isotope, last)),
                   key=lambda line: (-line[2], line[1]))
    out, taken = [], list(seen)
    for isotope, middle, intensity in lines:
        energy = max((i, e) for e, i in LINES[isotope] if abs(e - middle) < 0.5 * float(fwhm_kev(middle)))[1]
        if intensity >= EXPECTED_INTENSITY and all(abs(energy - e) > 0.6 * float(fwhm_kev(energy)) for e in taken):
            out.append((isotope, energy, intensity))
            taken.append(energy)
    return out


def evidence(isotope, serial, energies, counts, background=None, bg_scale=1.0) -> list[Evidence]:
    """What the spectrum says of each line of `isotope`. `background` is already multiplied by `bg_scale`."""
    lines = _visible_lines(isotope, float(energies[-1]))
    if not lines:
        return []
    efficiency, _ = Geometry("", serial).efficiency([energy for energy, _ in lines])
    data, found = (energies, counts, 3.5, background, bg_scale), []
    peaks = peak_energies(*data)
    detected = find_regions(*data, peaks=peaks)
    for (energy, intensity), eff in zip(lines, efficiency):
        fit = fit_line(energy, detected, [energy], *data, peaks=peaks)
        if fit:
            peak, chi2 = fit
            found.append((energy, intensity, peak, peak.area_error * max(1.0, math.sqrt(chi2)), intensity * float(eff)))
    if not found:
        return []
    _, _, main, main_error, most = max(found, key=lambda item: (item[0] > ABSORBED_KEV, item[4]))
    scale = main.area / most if main.area > 3 * main_error else 0.0
    out = []
    for energy, intensity, peak, error, weight in found:
        expected = scale * weight
        if peak.area < -3 * error:   # the continuum is not what the fit takes it for
            state = UNCLEAR
        elif peak.area + 2 * error < 0.4 * expected:
            state = MISSING if expected > peak.limit and energy > ABSORBED_KEV else WEAK
        elif peak.area > 3 * error:
            state = SEEN if peak.area - 2 * error < 2.5 * expected else SHARED
        else:
            state = MISSING if peak is main else WEAK
        out.append(Evidence(energy, intensity, peak.area, error, peak.limit, expected, state))
    return out
