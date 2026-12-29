"""
Peaks and humps that are not a line of an isotope: what the photons do in the crystal and around it. No Qt here.

They only explain peaks that nothing else names, or that have the name of an isotope that the result does not contain and
that is not seen anywhere else. They are not evidence of any isotope and do not change the result. How often each one is
seen, and where, was measured in simulated spectra of the three crystals.
"""
from dataclasses import dataclass

from gammanet.background import fwhm_kev
from gammanet.i18n import number, tr
from gammanet.isotopes import DECAY_CHAINS

COMPTON, BACKSCATTER, ESCAPE, XRAYS, SUM = "compton", "backscatter", "escape", "xrays", "sum"
ANNIHILATION, LEAD, PAIR = "annihilation", "lead", "pair"     # they have a line in the library, and are only described here
ELECTRON_KEV = 511.0
# The photons that come back have at most half of ELECTRON_KEV, whatever the line. Compton edges below this are not named: in
# simulated spectra of Ba-133, I-131 and Ir-192, what was found there was the backscatter
COMPTON_MIN_KEV = ELECTRON_KEV / 2
BACK_MIN_KEV = 85.0         # below, what comes back is mixed with the X-rays and the continuum
ESCAPE_MAX_KEV = 160.0       # above, the escape peak is lost in the width of the line
XRAY_KEV = {"I / Cs": 29.5, "Gd": 43.0}    # what leaves the crystal: iodine and caesium in CsI, gadolinium in GAGG
GAGG = ("RC-103G",)
# X-rays of the source: the atom that is left after the decay, or the material that holds it
SOURCE_XRAYS = {"Cs-137": ("Ba", 32.2), "Ba-133": ("Cs", 31.0), "Tl-208": ("W", 59.3)}
# Photons that one decay gives at once
SUMS = {
    "Na-22": ((511.0, 511.0), (511.0, 1274.5)),
    "Co-60": ((1173.2, 1332.5),),
    "Cs-134": ((604.7, 795.9),),
    "Lu-176": ((88.3, 201.8), (88.3, 306.8), (201.8, 306.8), (88.3, 201.8, 306.8)),
}
# Isotopes with a line at the same place, that name the peak if nobody explains it
MISTAKEN = {COMPTON: (), BACKSCATTER: ("Ra-226",), ESCAPE: ("Pb X-ray",), XRAYS: (), SUM: ("Aniq. e+e-", "Pa-234m", "Bi-214")}


@dataclass(frozen=True)
class Phenomenon:
    kind: str
    lines: tuple = ()     # keV of the lines that cause it
    expected: float = 0.0  # keV where it should be
    element: str = ""     # that gives the X-rays


def compton_edge(line):
    return line - backscatter(line)


def backscatter(line):
    """Energy of a photon of `line` that has turned back."""
    return line / (1.0 + 2.0 * line / ELECTRON_KEV)


def _possible(lines, highest, isotopes, serial):
    """(phenomenon, middle, half width, greatest height) of all those that these lines can leave."""
    out = []
    main = max((height for line, height in lines if backscatter(line) > BACK_MIN_KEV), default=0.0)
    for line, height in lines:
        edge, back = compton_edge(line), backscatter(line)
        if edge > COMPTON_MIN_KEV:   # its top is below the edge, by up to twice the width of a peak
            out.append((Phenomenon(COMPTON, (line,), edge), edge - 0.9 * fwhm_kev(edge), fwhm_kev(edge), height))
        if height >= 0.5 * main and back > BACK_MIN_KEV:   # a thick sample leaves much more than the line
            # Those that do not turn straight back keep more energy
            out.append((Phenomenon(BACKSCATTER, (line,), back), back + 0.2 * fwhm_kev(back), 0.8 * fwhm_kev(back), 6.0 * height))
        if serial and line < ESCAPE_MAX_KEV:
            element = "Gd" if serial.rsplit("-", 1)[0] in GAGG else "I / Cs"
            left = line - XRAY_KEV[element]
            if left > 12.0:
                out.append((Phenomenon(ESCAPE, (line,), left, element), left, 0.5 * fwhm_kev(left), 0.6 * height))
    for isotope, (element, energy) in SOURCE_XRAYS.items():
        if isotope in isotopes:
            out.append((Phenomenon(XRAYS, (), energy, element), energy, 0.6 * fwhm_kev(energy), float("inf")))
    for isotope, sums in SUMS.items():
        for parts in sums if isotope in isotopes else ():
            total = sum(parts)
            out.append((Phenomenon(SUM, parts, total), total, 0.4 * fwhm_kev(total), 0.7 * highest))
    return out


def explain(energies, heights, matches, supported=None, serial="") -> list:
    """
    The Phenomenon of each peak, or None. `matches`: what identify_peak gives for each one. `supported`: the isotopes of the
    result, see supported_isotopes. `serial`: of the detector, to know its crystal; empty if unknown.

    The lines of the decay chains do not count: with so many, there would be an edge almost anywhere.
    """
    chains = set().union(*DECAY_CHAINS.values())
    named = [m[0] for m in matches if m]
    known = set(named) if supported is None else set(supported)

    def doubtful(match):
        """The name may be a coincidence."""
        return match is not None and match[0] not in (supported or ()) and named.count(match[0]) == 1

    lines = [(m[1], h) for m, h in zip(matches, heights) if m and h > 0 and m[0] not in chains and m[0] != "Pb X-ray"]
    possible = _possible(lines, max((h for _, h in lines), default=0.0), known, serial)
    out = []
    for energy, height, match in zip(energies, heights, matches):
        best, least = None, 1.0
        for phenomenon, middle, half, greatest in possible:
            away = abs(energy - middle) / half
            if away > least or height > greatest or any(abs(energy - line) < 0.5 * fwhm_kev(line) for line in phenomenon.lines):
                continue
            if match and not (match[0] in MISTAKEN[phenomenon.kind] and doubtful(match)):
                continue
            # In GAGG there is always an escape peak; in CsI it is weak, and it can be lead
            if match and match[0] == "Pb X-ray" and phenomenon.element != "Gd" and abs(energy - match[1]) < abs(energy - middle):
                continue
            best, least = phenomenon, away
        out.append(best)
    return out


def of_line(match) -> Phenomenon | None:
    """The phenomenon behind a line of the library, if it is not the gamma line of an isotope."""
    if match is None:
        return None
    if match[0] == "Aniq. e+e-":
        return Phenomenon(ANNIHILATION, (), match[1])
    if match[0] == "Pb X-ray":
        return Phenomenon(LEAD, (), match[1])
    if match[0] == "Tl-208" and abs(match[1] - 2103.5) < 1.0:
        return Phenomenon(PAIR, (2614.5,), match[1])
    return None


def name(p: Phenomenon) -> str:
    return {COMPTON: tr("Compton edge"), BACKSCATTER: tr("Backscatter"), ESCAPE: tr("X-ray escape"),
            XRAYS: tr("{element} X-rays", element=p.element), SUM: tr("Sum peak")}[p.kind]


def describe(p: Phenomenon) -> str:
    """What it is, why it is there and what it says of the spectrum, in a few sentences."""
    lines = " + ".join(number(line) for line in p.lines)
    expected = number(p.expected)
    if p.kind == COMPTON:
        return tr("A photon of the {line} keV line can hit an electron of the crystal, give it part of its energy and escape. The most "
                  "that it can leave is {expected} keV, when it turns straight back: there the counts drop, and just below there is a "
                  "hump. Every strong line has one. It is not another isotope.", line=lines, expected=expected)
    if p.kind == BACKSCATTER:
        return tr("Photons of the {line} keV line that go past the detector, hit the table, the walls or the sample itself, and turn back "
                  "into the crystal with less energy: about {expected} keV. The peak is wide because they do not all turn by the same "
                  "angle, and it grows with more material around. It is not another isotope, although U-235 and Ra-226 have a line at "
                  "186 keV.", line=lines, expected=expected)
    if p.kind == ESCAPE:
        return tr("When the crystal absorbs a photon of the {line} keV line, one of its atoms ({element}) gives an X-ray. If it is near "
                  "the surface, the X-ray gets out and takes its energy with it, about {lost} keV, so the count appears at {expected} keV "
                  "instead of {line}. It is only seen with lines of low energy, which are absorbed near the surface. It is not another "
                  "isotope.", line=lines, element=p.element, lost=number(p.lines[0] - p.expected), expected=expected)
    if p.kind == XRAYS and p.element == "W":
        return tr("X-rays of tungsten, at 59 and 67 keV. They are usual in thoriated welding rods: the radiation of the thorium knocks "
                  "electrons out of the tungsten atoms, which give these X-rays when they fill the gap. In a sample of thorium without "
                  "tungsten, this peak has another origin.")
    if p.kind == XRAYS:
        return tr("X-rays of {element}, at about {expected} keV. They come from the source itself: its nucleus becomes one of {element}, "
                  "which often loses an inner electron and gives an X-ray when the gap is filled. They are easily absorbed, so they are only "
                  "seen with little material between the source and the detector.", element=p.element, expected=expected)
    if p.kind == SUM:
        return tr("One decay of this source gives several photons at once. When they reach the crystal together, the detector takes them "
                  "for a single one with all their energy: {lines} = {expected} keV. It grows quickly as the source gets closer, and "
                  "almost disappears a few centimetres away. It is not another isotope.", lines=lines, expected=expected)
    if p.kind == ANNIHILATION:
        return tr("A positron and an electron annihilate and give two photons of 511 keV. The positrons come from sources such as "
                  "Na-22 or F-18, or from photons of more than 1022 keV that turn into a pair in the material around the detector.")
    if p.kind == LEAD:
        return tr("X-rays of lead, at 75 and 85 keV. Lead gives them when other radiation hits it, as in a shield, and so do the natural "
                  "sources that contain it. They do not tell which isotope is there.")
    return tr("A photon of the {line} keV line can turn into an electron and a positron inside the crystal. The positron gives two photons "
              "of 511 keV, and if one of them escapes the count appears 511 keV lower, at {expected} keV.", line=lines, expected=expected)
