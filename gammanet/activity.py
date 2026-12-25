"""
Activity of a sample, in becquerels, from the net area of its peaks. No Qt here.

    activity = net rate of the peak / (photons per decay * efficiency)

The efficiency is the share of those photons that end in the peak. It depends on the detector, the distance, the
container and the sample, so it has to be measured with a known source in the same geometry. How it changes with the
energy is taken from a simulation of the crystal, so one known source is enough to have the whole curve: it sets the
height, and several of them also correct the slope. The farther from the energies measured, the larger the error.
"""
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from gammanet.background import config_dir, fwhm_kev
from gammanet.regions import Region, around, find_regions, fit_regions, peak_energies

# Geant4 (training/physics.npz): photons that leave all their energy in the crystal, for the same flux, in cm2
CURVE_KEV = (40, 50, 60, 70, 80, 100, 122, 150, 186, 239, 295, 352, 450, 511, 609, 662, 800, 911, 1120, 1332, 1461, 1765, 2200, 2614, 2800)
CURVES = (
    (1.89, 2.04, 2.17, 2.24, 2.29, 2.30, 2.23, 2.06, 1.74, 1.30, 0.926, 0.676, 0.432, 0.342, 0.248, 0.216, 0.159, 0.128,
     0.0925, 0.0693, 0.0600, 0.0439, 0.0319, 0.0229, 0.0207),        # CsI(Tl) of 14 mm: Radiacode 110
    (0.951, 1.03, 1.09, 1.12, 1.14, 1.13, 1.07, 0.949, 0.764, 0.521, 0.353, 0.245, 0.150, 0.117, 0.0811, 0.0694, 0.0491, 0.0380,
     0.0265, 0.0202, 0.0170, 0.0127, 0.00841, 0.00563, 0.00483),     # CsI(Tl) of 10 mm: 101, 102, 103
    (1.22, 1.13, 1.03, 1.06, 1.08, 1.10, 1.07, 0.992, 0.841, 0.619, 0.452, 0.333, 0.215, 0.175, 0.129, 0.113, 0.0819, 0.0666,
     0.0481, 0.0372, 0.0324, 0.0252, 0.0173, 0.0134, 0.0120),        # GAGG of 10 mm: 103G
)
CRYSTALS = {"RC-110": 0, "RC-103G": 2}   # the rest have the second one


@dataclass(frozen=True)
class Source:
    half_life_days: float
    lines: tuple            # (keV, photons per decay, error) to measure with. Lines that a Radiacode cannot separate are
                            # together. The error is a fraction: what the lines and the continuum around it may do to its area
    others: tuple = ()      # and other strong ones, which can spoil the lines of another source


# Evaluated values (ENSDF), checked with the decays that Geant4 simulates. In the series, per decay of the first nuclide
# and with all its daughters in equilibrium
_RADIUM = Source(584000, ((351.9, 0.356, 0.12), (609.3, 0.455, 0.05), (1120.3, 0.149, 0.15), (1764.5, 0.153, 0.10)),
               ((186.2, 0.036), (242.0, 0.073), (295.2, 0.184), (768.4, 0.049), (1238.1, 0.058), (1377.7, 0.040), (2204.1, 0.049)))
SOURCES = {
    "K-40": Source(4.56e11, ((1460.8, 0.1066, 0.05),)),
    "Cs-137": Source(10976, ((661.7, 0.851, 0.05),)),
    "Co-60": Source(1925.3, ((1173.2, 0.9985, 0.15), (1332.5, 0.9998, 0.15))),
    "Na-22": Source(950.6, ((1274.5, 0.9994, 0.05),), ((511.0, 1.80),)),
    "Mn-54": Source(312.2, ((834.8, 0.9998, 0.05),)),
    "Zn-65": Source(243.9, ((1115.5, 0.500, 0.05),), ((511.0, 0.028),)),
    "Am-241": Source(158000, ((59.5, 0.359, 0.10),)),
    "Co-57": Source(271.8, ((123.6, 0.962, 0.10),)),
    "Cs-134": Source(754.0, ((796.5, 0.942, 0.05),), ((604.7, 0.976), (569.3, 0.154), (563.2, 0.084))),
    "Eu-152": Source(4940, ((121.8, 0.284, 0.12), (344.3, 0.266, 0.08), (1408.0, 0.209, 0.12)),
                     ((244.7, 0.076), (778.9, 0.130), (964.1, 0.145), (1085.8, 0.101), (1112.1, 0.134))),
    "I-131": Source(8.025, ((364.5, 0.815, 0.08),), ((284.3, 0.061), (637.0, 0.072))),
    "Be-7": Source(53.2, ((477.6, 0.104, 0.05),)),
    "Serie Ra-226": _RADIUM,
    "Serie U-238": _RADIUM,
    "Serie Th-232": Source(5.1e12, ((238.6, 0.474, 0.18), (583.2, 0.305, 0.20), (2614.5, 0.358, 0.20)),
                           ((338.3, 0.113), (510.8, 0.081), (727.3, 0.066), (911.2, 0.258), (966.0, 0.208), (860.6, 0.045), (1588.2, 0.032))),
    "Uranio purificado (sin Ra)": Source(1.63e12, ((1001.0, 0.0084, 0.15),), ((92.6, 0.056), (185.7, 0.027), (766.4, 0.0032))),
}
# True coincidence summing. When a decay gives several photons at once and two of them reach the crystal, their energies add
# up and the count leaves the peak. (keV: share of the peak lost, efficiency) of whole decays simulated with Geant4 at 5 mm
# from the case (training/physics/gnmc.cc, mode "close"), for the crystals of 14 and of 10 mm. The share that is lost grows
# with the efficiency, so that of any other geometry comes from it. Lines that are not here lose less than 1%
SUMMING = {
    "Co-60": ({1173.2: (0.024, 0.0033), 1332.5: (0.022, 0.0027)}, {1173.2: (0.012, 0.0013), 1332.5: (0.011, 0.0010)}),
    "Na-22": ({1274.5: (0.067, 0.0031)}, {1274.5: (0.038, 0.0012)}),
    "Cs-134": ({796.5: (0.048, 0.0063)}, {796.5: (0.022, 0.0026)}),
    "Eu-152": ({121.8: (0.153, 0.105), 344.3: (0.030, 0.029), 1408.0: (0.169, 0.0028)},
               {121.8: (0.095, 0.064), 344.3: (0.013, 0.0135), 1408.0: (0.132, 0.00072)}),
    "Serie Ra-226": ({609.3: (0.035, 0.0099), 1764.5: (0.035, 0.0014)}, {609.3: (0.018, 0.0040), 1764.5: (0.018, 0.0006)}),
    "Serie Th-232": ({583.2: (0.036, 0.030), 2614.5: (0.036, 0.0024)}, {583.2: (0.019, 0.0135), 2614.5: (0.019, 0.00085)}),
}
SUMMING["Serie U-238"] = SUMMING["Serie Ra-226"]
MAX_SUMMING = 0.4                        # nothing is known of geometries that lose more
MAX_EFFICIENCY = 0.5                     # half of the photons do not even go towards the detector
POTASSIUM_BQ_PER_G = 31.7                # of K-40 in any natural potassium
KCL_BQ_PER_G = 0.5245 * POTASSIUM_BQ_PER_G   # potassium chloride
CI = 3.7e10
UNITS = {"Bq": 1.0, "kBq": 1e3, "nCi": 1e-9 * CI, "µCi": 1e-6 * CI}

# Attenuation of water, cm2/g. The one of glass, soil or plastic is almost the same from 150 keV up
WATER_KEV = (40, 50, 60, 80, 100, 122, 150, 200, 300, 400, 500, 662, 800, 1000, 1250, 1500, 2000, 3000)
WATER = (0.268, 0.227, 0.206, 0.184, 0.171, 0.160, 0.151, 0.137, 0.119, 0.106, 0.0969, 0.0857, 0.0786, 0.0707, 0.0632, 0.0575, 0.0494, 0.0397)
# How the efficiency can differ from the curve of the crystal, until known sources say more: (usual value, error) of the
# logarithm of its height, of the matter on the way (g/cm2), of the slope of the curve (per factor e of energy) and of the
# extra absorption of heavier elements below LOW_KEV (also per factor e)
LOW_KEV = 150.0
PRIOR = ((0.0, 20.0), (3.0, 4.0), (0.0, 0.12), (0.3, 0.35))
SPOILED = 0.15                           # a line with more than this share of those of other sources is not used
FORMAT_VERSION = 1


@dataclass
class Point:
    """Efficiency measured with a line of a known source."""
    source: str
    energy: float
    efficiency: float
    error: float             # relative, of the area
    activity_error: float    # relative, of the known activity: the same for all its lines
    line_error: float        # relative, see Source.lines
    measured_at: float = 0.0


@dataclass
class Geometry:
    name: str
    serial: str = ""
    points: list = field(default_factory=list)

    @property
    def crystal(self):
        return CRYSTALS.get(self.serial.rsplit("-", 1)[0], 1) if self.serial else 0

    def _shape(self, energies):
        e = np.asarray(energies, float)
        return np.interp(np.log(e), np.log(CURVE_KEV), np.log(CURVES[self.crystal]))

    @property
    def sources(self):
        return list(dict.fromkeys(p.source for p in self.points))

    def add(self, points):
        """Points of one known source. They take the place of those that the geometry had of it."""
        self.points = [p for p in self.points if p.source != points[0].source] + points

    @staticmethod
    def _terms(energies):
        """How much each value of PRIOR changes the logarithm of the efficiency."""
        x = np.log(np.asarray(energies, float))
        matter = np.interp(661.7, WATER_KEV, WATER) - np.interp(np.exp(x), WATER_KEV, WATER)
        return np.stack([np.ones_like(x), matter, x - math.log(661.7), np.minimum(x - math.log(LOW_KEV), 0.0)], axis=-1)

    def efficiency(self, energies):
        """(efficiency at each energy, covariance of their logarithms). The error of each line is apart, see Source."""
        usual, error = np.array(PRIOR).T
        prior = np.diag(error ** 2)
        terms, known = self._terms(energies), self._terms([p.energy for p in self.points])
        noise = np.diag([p.error ** 2 + p.line_error ** 2 for p in self.points])
        for i, a in enumerate(self.points):
            for j, b in enumerate(self.points):
                if a.source == b.source:
                    noise[i, j] += a.activity_error ** 2
        gain = prior @ known.T @ np.linalg.inv(known @ prior @ known.T + noise)
        seen = np.log([p.efficiency for p in self.points]) - self._shape([p.energy for p in self.points])
        state, left = usual + gain @ (seen - known @ usual), prior - gain @ known @ prior
        return np.exp(self._shape(energies) + terms @ state), terms @ left @ terms.T


@dataclass
class Line:
    energy: float
    intensity: float
    error: float             # relative, see Source.lines
    rate: float              # net counts per second
    rate_error: float
    limit: float             # counts per second (Currie, 95%)
    chi2: float

    @property
    def detected(self):
        return self.rate >= 3.0 * self.rate_error


@dataclass
class Activity:
    source: str
    value: float | None      # Bq; None if it was not detected
    error: float             # one sigma
    limit: float | None      # Bq, the smallest activity that would be detected 95% of the times
    limit_rate: float        # the same in counts per second of its line
    lines: list = field(default_factory=list)       # (Line, its activity, its error without that of the efficiency)
    summing: float = 0.0     # largest share of a line that was corrected, see SUMMING

    @property
    def consistent(self):
        """Whether its lines give the same activity."""
        if len(self.lines) < 2 or self.value is None:
            return True
        return all(abs(a - self.value) < 3.0 * math.hypot(e, 2 * line.error * a) for line, a, e in self.lines)


def fit_line(energy, detected, near, *data, peaks=None):
    """
    (peak, chi2) of the fit at `energy`, together with the peaks that overlap with it; None if there is no fit there.
    `detected`: what find_regions(*data) gives. `near`: other energies where there has to be a peak. `peaks`:
    what peak_energies(*data) gives.
    """
    region = around(energy)
    for other in detected:   # peaks that overlap have to be fitted together
        if other.low < region.high and region.low < other.high:
            region.low, region.high = min(region.low, other.low), max(region.high, other.high)
    region = Region(region.low, min(region.high, float(data[0][-1])), energy)
    fit, = fit_regions([region], *data, known=[e for e in near if region.low < e < region.high], peaks=peaks)
    peak = min(fit.peaks, key=lambda p: abs(p.center - energy), default=None)
    return (peak, fit.chi2) if peak and abs(peak.center - energy) < 0.6 * fwhm_kev(energy) else None


def measure(source, lines, energies, counts, seconds, background=None, bg_scale=1.0) -> list[Line]:
    """Fit the peaks at `lines`, some of those of `source`. `background` is already multiplied by `bg_scale`."""
    data = (energies, counts, 3.5, background, bg_scale)
    peaks = peak_energies(*data)
    detected, out = find_regions(*data, peaks=peaks), []
    every = SOURCES[source].lines + SOURCES[source].others
    for energy, intensity, error in lines:
        # With its neighbours of the same source, if they are not much weaker
        fit = fit_line(energy, detected, [e for e, share, *_ in every if e != energy and share > 0.3 * intensity], *data, peaks=peaks)
        if fit:
            peak, chi2 = fit
            out.append(Line(energy, intensity, error, peak.area / seconds, peak.area_error / seconds * max(1.0, math.sqrt(chi2)),
                            peak.limit / seconds, chi2))
    return out


def summing_loss(source, energy, efficiency, crystal) -> float:
    """Share of the counts of a line that leave its peak because another photon of the same decay arrives with it."""
    lost, close = SUMMING.get(source, ({}, {}))[min(crystal, 1)].get(energy, (0.0, 1.0))
    return min(MAX_SUMMING, lost * efficiency / close)


def decayed(activity, source, days):
    """Activity `days` after the date of the certificate."""
    return activity * 0.5 ** (days / SOURCES[source].half_life_days)


def calibrate(source, activity, activity_error, lines, now=None, crystal=0) -> list[Point]:
    """Points for a geometry, from the lines of a source of `activity` Bq today; `activity_error` is relative."""
    now = time.time() if now is None else now
    out = []
    for line in lines:
        if line.detected:
            seen = efficiency = line.rate / (activity * line.intensity)
            for _ in range(5):   # the loss depends on the efficiency without it
                efficiency = seen / (1 - summing_loss(source, line.energy, efficiency, crystal))
            out.append(Point(source, line.energy, efficiency, line.rate_error / line.rate, activity_error, line.error, now))
    return out


def activity(source, geometry, lines) -> Activity | None:
    """None if none of its lines could be measured."""
    if not lines:
        return None
    efficiency, covariance = geometry.efficiency([line.energy for line in lines])
    known = np.array([line.error for line in lines])
    lost = np.array([summing_loss(source, line.energy, e, geometry.crystal) for line, e in zip(lines, efficiency)])
    factor = efficiency * [line.intensity for line in lines] * (1 - lost)
    values, errors = (np.array([getattr(line, name) for line in lines]) / factor for name in ("rate", "rate_error"))
    limits = np.array([line.limit for line in lines]) / factor * np.exp(np.sqrt(np.diag(covariance) + known ** 2))
    limit, limit_rate = float(limits.min()), lines[int(limits.argmin())].limit
    good = [i for i, line in enumerate(lines) if line.detected]
    if not good:
        return Activity(source, None, 0.0, limit, limit_rate)
    v = values[good]
    middle = float(np.median(v))
    own = errors[good] ** 2 + (known[good] * middle) ** 2
    shared = covariance[np.ix_(good, good)]
    weights = 1.0 / (own + np.diag(shared) * middle ** 2)
    weights /= weights.sum()
    value = float(weights @ v)
    spread = max(1.0, float(((v - value) ** 2 / own).sum() / (len(v) - 1))) if len(v) > 1 else 1.0
    error = math.sqrt(float((weights ** 2 * own).sum()) * spread + float(weights @ shared @ weights) * value ** 2)
    return Activity(source, value, error, limit, limit_rate, [(lines[i], float(values[i]), float(errors[i])) for i in good],
                    float(lost[good].max()))


def time_to_detect(target, measured, seconds):
    """Seconds to have a limit of `target` Bq, if `measured` was the activity after `seconds`. The background stays the same."""
    wanted = target * measured.limit_rate / measured.limit
    # Currie: the counts of the limit are 2.71 plus something that grows with the square root of the time
    noise = max(0.0, measured.limit_rate * seconds - 2.71) / math.sqrt(seconds)
    return ((noise + math.sqrt(noise ** 2 + 4 * wanted * 2.71)) / (2 * wanted)) ** 2


def activities(sources, present, geometry, *spectrum) -> dict:
    """
    Activity of each of the `sources`; None for those without a line to measure. `present`: all those of the spectrum.
    A line with another source next to it is only used if it is known that this one gives little there. `spectrum`: the
    last arguments of measure().
    """
    present = [s for s in dict.fromkeys([*sources, *present]) if s in SOURCES]
    lines = {s: measure(s, SOURCES[s].lines, *spectrum) for s in present}

    def near(source, line):
        """(source, photons per decay) of the lines of the others that go into the same peak."""
        return [(s, share) for s in present if SOURCES[s] is not SOURCES[source]
                for energy, share, *_ in SOURCES[s].lines + SOURCES[s].others if abs(energy - line.energy) < fwhm_kev(line.energy)]

    def clean(source, line):
        return all(share <= 0.1 * SPOILED * line.intensity for _, share in near(source, line))

    # First with the lines that nobody can spoil. Then they tell how much each source gives in those of the others
    first = {s: activity(s, geometry, [line for line in lines[s] if clean(s, line)]) for s in present}
    out = {}
    for s in sources:
        good = []
        for line in lines[s]:
            others = near(s, line)
            if clean(s, line):
                good.append(line)
            elif line.detected and all(first[other] for other, _ in others):
                most = sum(share * (first[other].limit if first[other].value is None else first[other].value + 2 * first[other].error)
                           for other, share in others) * float(geometry.efficiency([line.energy])[0][0])
                if most < SPOILED * line.rate:
                    good.append(replace(line, error=math.hypot(line.error, most / line.rate)))
        out[s] = activity(s, geometry, good)
    return out


# --- Stored geometries ---
def _path():
    return os.path.join(config_dir(), "geometries.json")


def load_geometries() -> list[Geometry]:
    """Those of the user; the ones that cannot be read are left out."""
    try:
        with open(_path(), encoding="utf-8") as f:
            stored = json.load(f)["geometries"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    out = []
    for item in stored if isinstance(stored, list) else []:
        try:
            points = [Point(**p) for p in item["points"]]
            if points and all(p.source in SOURCES and p.energy > 0 and p.efficiency > 0 and math.isfinite(p.efficiency) for p in points):
                out.append(Geometry(str(item["name"]), str(item["serial"]), points))
        except (KeyError, TypeError, AttributeError):
            pass
    return out


def save_geometries(geometries):
    os.makedirs(config_dir(), exist_ok=True)
    with open(_path() + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"version": FORMAT_VERSION, "geometries": [asdict(g) for g in geometries]}, f, indent=1)
    os.replace(_path() + ".tmp", _path())
