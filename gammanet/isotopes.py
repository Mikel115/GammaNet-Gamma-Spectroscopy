"""
Curated database of isotopes and their main gamma lines for spectrometry
with CsI(Tl)-type scintillators (e.g. Radiacode 10X / 110).

Source of the lines: ENSDF, accessed on 20 December 2026 through the IAEA LiveChart API. Energies and
intensities are computed with `tools/ensdf_lines.py`, which documents the criterion: at least 8% of the
reference gamma, with justified exceptions. Weaker lines barely change the spectrum and slow down the
simulator. X-rays are grouped into Kα and Kβ.

Includes the approximate relative intensity (0.0–1.0 with respect to the main line
of each isotope) and functions to:
  1. `identify_peak(energy_kev, candidate_scores=...)`: identify a single peak.
  2. `score_isotopes(peak_energies, peak_counts=None)`: score which isotopes best explain
     the spectrum as a whole (multi-line matching + chain consistency).

The descriptions in ISOTOPE_LIBRARY are in Spanish; the app does not show them. Those containing "rayos X" (X-rays) are also matched by the code below.
"""
import math

from gammanet.background import fwhm_kev

# Format: (isotope, energy_keV, relative_intensity, description)
ISOTOPE_LIBRARY = [
    # ------------------------------------------------------------------
    # 1. NATURAL / NORM (environmental background, minerals, radon, potassium)
    # ------------------------------------------------------------------
    ("K-40", 1460.8, 1.00, "Potasio-40 (natural)"),

    # U-238 / Ra-226 chain
    ("Th-234", 63.3, 0.88, "Torio-234 (cadena U-238)"),
    ("Th-234", 92.6, 1.00, "Torio-234 (cadena U-238, doblete)"),
    ("Pa-234m", 766.4, 0.38, "Protactinio-234m (cadena U-238)"),
    ("Pa-234m", 1001.0, 1.00, "Protactinio-234m (cadena U-238)"),
    ("Pa-234m", 258.2, 0.090, "Protactinio-234m"),
    ("Pa-234m", 742.8, 0.13, "Protactinio-234m"),
    ("Ra-226", 186.2, 1.00, "Radio-226 (se solapa con U-235 a 185.7 keV)"),
    ("Ra-226", 82.8, 0.14, "Radio-226 (rayos X Kα)"),
    ("Pb-214", 242.0, 0.20, "Plomo-214 (cadena U-238 / radón)"),
    ("Pb-214", 295.2, 0.52, "Plomo-214 (cadena U-238 / radón)"),
    ("Pb-214", 351.9, 1.00, "Plomo-214 (cadena U-238 / radón)"),
    ("Bi-214", 609.3, 1.00, "Bismuto-214 (cadena U-238 / radón)"),
    ("Bi-214", 768.4, 0.11, "Bismuto-214 (cadena U-238)"),
    ("Bi-214", 1120.3, 0.33, "Bismuto-214 (cadena U-238)"),
    ("Bi-214", 1238.1, 0.13, "Bismuto-214 (cadena U-238)"),
    ("Bi-214", 1764.5, 0.34, "Bismuto-214 (cadena U-238)"),
    ("Bi-214", 2204.1, 0.11, "Bismuto-214 (cadena U-238)"),
    ("Bi-214", 1377.7, 0.088, "Bismuto-214"),
    ("Pb-210", 46.5, 1.00, "Plomo-210 (cadena U-238)"),

    # Th-232 chain
    ("Ra-224", 241.0, 1.00, "Radio-224 (cadena Th-232, se solapa con Pb-212)"),
    ("Ra-224", 82.8, 0.084, "Radio-224 (rayos X Kα)"),
    ("Pb-212", 74.8, 0.23, "Plomo-212 (rayos X Pb Kα, cadena Th-232)"),
    ("Pb-212", 77.1, 0.38, "Plomo-212 (rayos X Pb Kα, cadena Th-232)"),
    ("Pb-212", 238.6, 1.00, "Plomo-212 (cadena Th-232)"),
    ("Pb-212", 300.1, 0.076, "Plomo-212 (cadena Th-232)"),
    ("Ac-228", 209.3, 0.15, "Actinio-228 (cadena Th-232)"),
    ("Ac-228", 338.3, 0.44, "Actinio-228 (cadena Th-232)"),
    ("Ac-228", 463.0, 0.17, "Actinio-228 (cadena Th-232)"),
    ("Ac-228", 794.9, 0.16, "Actinio-228 (cadena Th-232)"),
    ("Ac-228", 911.2, 1.00, "Actinio-228 (cadena Th-232)"),
    ("Ac-228", 969.0, 0.61, "Actinio-228 (cadena Th-232)"),
    ("Ac-228", 92.0, 0.20, "Actinio-228 (rayos X Kα)"),
    ("Ac-228", 129.1, 0.094, "Actinio-228"),
    ("Ac-228", 270.2, 0.13, "Actinio-228"),
    ("Ac-228", 328.0, 0.12, "Actinio-228"),
    ("Ac-228", 964.8, 0.19, "Actinio-228"),
    ("Ac-228", 1588.2, 0.12, "Actinio-228"),
    ("Bi-212", 727.3, 1.00, "Bismuto-212 (cadena Th-232)"),
    ("Bi-212", 785.4, 0.17, "Bismuto-212 (cadena Th-232)"),
    ("Bi-212", 1620.5, 0.22, "Bismuto-212 (cadena Th-232)"),
    ("Bi-212", 39.9, 0.16, "Bismuto-212"),
    ("Bi-212", 1078.6, 0.085, "Bismuto-212"),
    ("Tl-208", 510.8, 0.23, "Talio-208 (cadena Th-232, cerca de 511 keV)"),
    ("Tl-208", 583.2, 0.85, "Talio-208 (cadena Th-232)"),
    ("Tl-208", 860.6, 0.13, "Talio-208 (cadena Th-232)"),
    ("Tl-208", 2614.5, 1.00, "Talio-208 (cadena Th-232)"),

    # Uranium-235 and cosmogenic isotopes
    ("U-235", 143.8, 0.19, "Uranio-235"),
    ("U-235", 163.4, 0.089, "Uranio-235"),
    ("U-235", 185.7, 1.00, "Uranio-235 (se solapa con Ra-226 a 186.2 keV)"),
    ("U-235", 205.3, 0.088, "Uranio-235"),
    ("U-235", 92.1, 0.14, "Uranio-235 (rayos X Kα)"),
    ("Be-7", 477.6, 1.00, "Berilio-7 (cosmogénico)"),
    ("Lu-176", 88.3, 0.15, "Lutecio-176 (natural, en el lutecio)"),
    ("Lu-176", 201.8, 0.83, "Lutecio-176 (natural, en el lutecio)"),
    ("Lu-176", 306.8, 1.00, "Lutecio-176 (natural, en el lutecio)"),
    ("Lu-176", 55.5, 0.28, "Lutecio-176 (rayos X Kα)"),

    # ------------------------------------------------------------------
    # 2. CALIBRATION, INDUSTRIAL AND COMMON SOURCES
    # ------------------------------------------------------------------
    ("Am-241", 59.5, 1.00, "Americio-241 (detectores de humo / Pu-241)"),
    ("Am-241", 26.3, 0.063, "Americio-241"),
    ("Cd-109", 88.0, 1.00, "Cadmio-109 (calibración)"),
    ("Cd-109", 22.1, 23.15, "Cadmio-109 (rayos X Kα)"),
    ("Cd-109", 25.2, 4.92, "Cadmio-109 (rayos X Kβ)"),
    ("Co-57", 122.1, 1.00, "Cobalto-57 (calibración)"),
    ("Co-57", 136.5, 0.12, "Cobalto-57 (calibración)"),

    ("Ba-133", 81.0, 0.53, "Bario-133 (calibración)"),
    ("Ba-133", 276.4, 0.12, "Bario-133 (calibración)"),
    ("Ba-133", 302.9, 0.30, "Bario-133 (calibración)"),
    ("Ba-133", 356.0, 1.00, "Bario-133 (calibración)"),
    ("Ba-133", 383.8, 0.14, "Bario-133 (calibración)"),
    ("Ba-133", 30.9, 1.50, "Bario-133 (rayos X Kα)"),
    ("Ba-133", 35.4, 0.35, "Bario-133 (rayos X Kβ)"),

    ("Cs-137", 661.7, 1.00, "Cesio-137 (calibración / fisión)"),
    ("Cs-137", 32.1, 0.066, "Cesio-137 (rayos X Kα)"),
    ("Cs-134", 569.3, 0.16, "Cesio-134 (fisión)"),
    ("Cs-134", 604.7, 1.00, "Cesio-134 (fisión)"),
    ("Cs-134", 795.9, 0.88, "Cesio-134 (fisión)"),
    ("Cs-134", 802.0, 0.089, "Cesio-134 (fisión)"),
    ("Cs-134", 563.2, 0.085, "Cesio-134"),

    ("Co-60", 1173.2, 1.00, "Cobalto-60 (industrial / activación)"),
    ("Co-60", 1332.5, 1.00, "Cobalto-60 (industrial / activación)"),

    ("Na-22", 511.0, 1.00, "Sodio-22 (aniquilación e+e-)"),
    ("Na-22", 1274.5, 0.56, "Sodio-22 (calibración)"),

    ("Eu-152", 121.8, 1.00, "Europio-152 (calibración / activación)"),
    ("Eu-152", 244.7, 0.26, "Europio-152 (calibración / activación)"),
    ("Eu-152", 344.3, 0.93, "Europio-152 (calibración / activación)"),
    ("Eu-152", 778.9, 0.45, "Europio-152 (calibración / activación)"),
    ("Eu-152", 964.1, 0.51, "Europio-152 (calibración / activación)"),
    ("Eu-152", 1112.1, 0.48, "Europio-152 (calibración / activación)"),
    ("Eu-152", 1408.0, 0.73, "Europio-152 (calibración / activación)"),
    ("Eu-152", 39.9, 2.08, "Europio-152 (rayos X Kα)"),
    ("Eu-152", 46.0, 0.53, "Europio-152 (rayos X Kβ)"),
    ("Eu-152", 444.0, 0.11, "Europio-152"),
    ("Eu-152", 867.4, 0.15, "Europio-152"),
    ("Eu-152", 1085.8, 0.35, "Europio-152"),

    ("Eu-154", 123.1, 1.00, "Europio-154 (activación / combustible)"),
    ("Eu-154", 723.3, 0.50, "Europio-154 (activación / combustible)"),
    ("Eu-154", 1004.8, 0.45, "Europio-154 (activación / combustible)"),
    ("Eu-154", 1274.4, 0.86, "Europio-154 (activación / combustible)"),
    ("Eu-154", 42.7, 0.50, "Europio-154 (rayos X Kα)"),
    ("Eu-154", 49.3, 0.13, "Europio-154 (rayos X Kβ)"),
    ("Eu-154", 247.9, 0.17, "Europio-154"),
    ("Eu-154", 591.8, 0.12, "Europio-154"),
    ("Eu-154", 756.8, 0.11, "Europio-154"),
    ("Eu-154", 873.2, 0.30, "Europio-154"),
    ("Eu-154", 996.3, 0.26, "Europio-154"),

    ("Mn-54", 834.8, 1.00, "Manganeso-54 (calibración / activación)"),
    ("Zn-65", 1115.5, 1.00, "Zinc-65 (calibración / activación)"),
    ("Zn-65", 511.0, 0.058, "Zinc-65"),
    ("Ir-192", 296.0, 0.35, "Iridio-192 (gammagrafía industrial)"),
    ("Ir-192", 308.5, 0.36, "Iridio-192 (gammagrafía industrial)"),
    ("Ir-192", 316.5, 1.00, "Iridio-192 (gammagrafía industrial)"),
    ("Ir-192", 468.1, 0.58, "Iridio-192 (gammagrafía industrial)"),
    ("Ir-192", 65.0, 0.13, "Iridio-192 (rayos X Kα)"),
    ("Ir-192", 604.4, 0.099, "Iridio-192"),
    ("Se-75", 121.1, 0.29, "Selenio-75 (gammagrafía industrial)"),
    ("Se-75", 136.0, 0.99, "Selenio-75 (gammagrafía industrial)"),
    ("Se-75", 264.7, 1.00, "Selenio-75 (gammagrafía industrial)"),
    ("Se-75", 279.5, 0.42, "Selenio-75 (gammagrafía industrial)"),
    ("Se-75", 400.7, 0.19, "Selenio-75 (gammagrafía industrial)"),

    # ------------------------------------------------------------------
    # 3. NUCLEAR ACCIDENT / FALLOUT (fission and fissile material)
    # ------------------------------------------------------------------
    ("Te-132", 49.7, 0.17, "Telurio-132 (fisión reciente)"),
    ("Te-132", 228.2, 1.00, "Telurio-132 (fisión reciente)"),
    ("Te-132", 28.5, 0.67, "Telurio-132 (rayos X Kα)"),
    ("Te-132", 32.7, 0.15, "Telurio-132 (rayos X Kβ)"),
    ("I-132", 522.6, 0.16, "Yodo-132 (hija de Te-132, fisión reciente)"),
    ("I-132", 667.7, 1.00, "Yodo-132 (hija de Te-132, fisión reciente)"),
    ("I-132", 772.6, 0.77, "Yodo-132 (hija de Te-132, fisión reciente)"),
    ("I-132", 954.6, 0.18, "Yodo-132 (hija de Te-132, fisión reciente)"),
    ("I-132", 630.2, 0.14, "Yodo-132"),
    ("Mo-99", 181.1, 0.50, "Molibdeno-99 (fisión / padre de Tc-99m)"),
    ("Mo-99", 739.5, 1.00, "Molibdeno-99 (fisión / padre de Tc-99m)"),
    ("Mo-99", 777.9, 0.35, "Molibdeno-99 (fisión / padre de Tc-99m)"),
    ("Mo-99", 40.6, 0.085, "Molibdeno-99"),
    ("Mo-99", 366.4, 0.098, "Molibdeno-99"),
    ("Ba-140", 162.7, 0.26, "Bario-140 (fisión reciente)"),
    ("Ba-140", 304.8, 0.18, "Bario-140 (fisión reciente)"),
    ("Ba-140", 537.3, 1.00, "Bario-140 (fisión reciente)"),
    ("Ba-140", 30.0, 0.58, "Bario-140"),
    ("Ba-140", 423.7, 0.13, "Bario-140"),
    ("La-140", 328.8, 0.21, "Lantano-140 (hija de Ba-140)"),
    ("La-140", 487.0, 0.48, "Lantano-140 (hija de Ba-140)"),
    ("La-140", 815.8, 0.24, "Lantano-140 (hija de Ba-140)"),
    ("La-140", 1596.2, 1.00, "Lantano-140 (hija de Ba-140)"),
    ("Xe-133", 81.0, 1.00, "Xenón-133 (gas de fisión reciente)"),
    ("Xe-133", 30.9, 1.05, "Xenón-133 (rayos X Kα)"),
    ("Xe-133", 35.4, 0.25, "Xenón-133 (rayos X Kβ)"),
    ("Ru-103", 497.1, 1.00, "Rutenio-103 (fisión reciente)"),
    ("Ru-103", 610.3, 0.063, "Rutenio-103 (fisión reciente)"),
    ("Ce-141", 145.4, 1.00, "Cerio-141 (fisión reciente)"),
    ("Ce-141", 35.9, 0.28, "Cerio-141 (rayos X Kα)"),

    ("Zr-95", 724.2, 0.81, "Circonio-95 (fisión persistente)"),
    ("Zr-95", 756.7, 1.00, "Circonio-95 (fisión persistente)"),
    ("Nb-95", 765.8, 1.00, "Niobio-95 (hija de Zr-95)"),
    ("Ru-106", 511.9, 1.00, "Rutenio-106 / Rh-106 (fisión persistente)"),
    ("Ru-106", 621.9, 0.49, "Rutenio-106 / Rh-106 (fisión persistente)"),
    ("Ru-106", 1050.4, 0.076, "Rutenio-106 / Rh-106 (fisión persistente)"),
    ("Ce-144", 133.5, 1.00, "Cerio-144 (fisión persistente)"),
    ("Ce-144", 35.9, 0.63, "Cerio-144 (rayos X Kα)"),
    ("Ce-144", 41.3, 0.16, "Cerio-144 (rayos X Kβ)"),
    ("Ce-144", 80.1, 0.12, "Cerio-144"),
    ("Ce-144", 696.5, 0.12, "Cerio-144"),
    ("Sb-125", 427.9, 1.00, "Antimonio-125 (fisión persistente)"),
    ("Sb-125", 600.6, 0.60, "Antimonio-125 (fisión persistente)"),
    ("Sb-125", 636.0, 0.38, "Antimonio-125 (fisión persistente)"),
    ("Sb-125", 27.4, 1.27, "Antimonio-125 (rayos X Kα)"),
    ("Sb-125", 31.4, 0.29, "Antimonio-125 (rayos X Kβ)"),
    ("Sb-125", 35.5, 0.15, "Antimonio-125"),
    ("Sb-125", 176.3, 0.23, "Antimonio-125"),
    ("Sb-125", 463.4, 0.35, "Antimonio-125"),
    ("Sb-125", 606.7, 0.17, "Antimonio-125"),

    # Fissile material
    ("Pu-239", 129.3, 1.00, "Plutonio-239 (emisión gamma muy débil)"),
    ("Pu-239", 375.1, 0.25, "Plutonio-239 (emisión gamma muy débil)"),
    ("Pu-239", 413.7, 0.23, "Plutonio-239 (emisión gamma muy débil)"),

    # ------------------------------------------------------------------
    # 4. MEDICAL ISOTOPES
    # ------------------------------------------------------------------
    ("Tc-99m", 140.5, 1.00, "Tecnecio-99m (medicina nuclear / hija Mo-99)"),
    ("Tl-201", 167.4, 1.00, "Talio-201 (cardiología nuclear)"),
    ("Tl-201", 70.1, 7.28, "Talio-201 (rayos X Kα)"),
    ("Tl-201", 81.3, 2.01, "Talio-201 (rayos X Kβ)"),
    ("Tl-201", 135.3, 0.26, "Talio-201"),
    ("Sm-153", 103.2, 1.00, "Samario-153 (terapia ósea)"),
    ("Sm-153", 41.3, 1.60, "Samario-153 (rayos X Kα)"),
    ("Sm-153", 47.6, 0.41, "Samario-153 (rayos X Kβ)"),
    ("Sm-153", 69.7, 0.16, "Samario-153"),
    ("I-123", 159.0, 1.00, "Yodo-123 (tiroides / diagnóstico)"),
    ("I-123", 27.4, 0.84, "Yodo-123 (rayos X Kα)"),
    ("I-123", 31.4, 0.19, "Yodo-123 (rayos X Kβ)"),
    ("I-131", 284.3, 0.075, "Yodo-131 (tiroides / fisión)"),
    ("I-131", 364.5, 1.00, "Yodo-131 (tiroides / fisión)"),
    ("I-131", 637.0, 0.088, "Yodo-131 (tiroides / fisión)"),
    ("I-131", 29.7, 0.051, "Yodo-131 (rayos X Kα)"),
    ("I-131", 80.2, 0.032, "Yodo-131"),
    ("Ga-67", 93.3, 1.00, "Galio-67 (medicina nuclear)"),
    ("Ga-67", 184.6, 0.55, "Galio-67 (medicina nuclear)"),
    ("Ga-67", 300.2, 0.43, "Galio-67 (medicina nuclear)"),
    ("Ga-67", 91.3, 0.080, "Galio-67"),
    ("Ga-67", 393.5, 0.12, "Galio-67"),
    ("In-111", 171.3, 0.96, "Indio-111 (medicina nuclear)"),
    ("In-111", 245.4, 1.00, "Indio-111 (medicina nuclear)"),
    ("In-111", 23.1, 0.72, "Indio-111 (rayos X Kα)"),
    ("In-111", 26.4, 0.16, "Indio-111 (rayos X Kβ)"),
    ("Lu-177", 112.9, 0.60, "Lutecio-177 (terapia)"),
    ("Lu-177", 208.4, 1.00, "Lutecio-177 (terapia)"),
    ("Lu-177", 55.4, 0.42, "Lutecio-177 (rayos X Kα)"),
    ("Lu-177", 64.1, 0.11, "Lutecio-177 (rayos X Kβ)"),

    # ------------------------------------------------------------------
    # 5. ARTEFACTS AND USEFUL BACKGROUND LINES
    # ------------------------------------------------------------------
    ("Aniq. e+e-", 511.0, 1.00, "Pico de aniquilación (F-18 / Na-22 / pares)"),
    ("Pb X-ray", 74.9, 1.00, "Rayos X característicos de plomo (blindaje)"),
    ("Pb X-ray", 84.9, 0.50, "Rayos X característicos de plomo (blindaje)"),
]

# Natural decay chains, for the consistency bonus between daughters
DECAY_CHAINS: dict[str, set[str]] = {
    "Th-232": {"Ra-224", "Pb-212", "Ac-228", "Bi-212", "Tl-208"},
    "U-238": {"Th-234", "Pa-234m", "Ra-226", "Pb-214", "Bi-214", "Pb-210"},
}
_ISO_TO_CHAIN: dict[str, str] = {
    iso: chain
    for chain, members in DECAY_CHAINS.items()
    for iso in members
}

# Grouping by isotope for multi-line scoring
_LINES_BY_ISOTOPE: dict[str, list[tuple[float, float, str]]] = {}
for _iso, _e, _inten, _desc in ISOTOPE_LIBRARY:
    _LINES_BY_ISOTOPE.setdefault(_iso, []).append((_e, _inten, _desc))

# The rules do not use the whole library: the simulator does need the weak lines, but only visible ones
# are useful when scoring peaks. Lines below 5% of the main one, and those that fall within the device's
# low-energy threshold, are discarded.
RULES_MIN_INTENSITY = 0.0495
RULES_MIN_ENERGY = 27.0
# K X-rays can be more intense than the main gamma, but they are easily absorbed. If the isotope has at
# least 3 strong gammas, the X-rays should not decide the result, so their weight is capped.
XRAY_MAX_WEIGHT = 0.5


def _rule_lines(lines):
    strong = sum(1 for _, inten, desc in lines if "rayos X" not in desc and inten >= 0.10)
    out = []
    for e, inten, desc in lines:
        main = inten >= 0.99 and "rayos X" not in desc
        if not main and (inten < RULES_MIN_INTENSITY or e < RULES_MIN_ENERGY):
            continue
        if "rayos X" in desc and strong >= 3:
            inten = min(inten, XRAY_MAX_WEIGHT)
        out.append((e, inten, desc))
    return out


# Peaks below this are not evidence for the rules: scintillator escape, X-rays of the surrounding
# materials and the detector threshold make them appear with many sources. The lines stay in the
# library, so an isotope that should show them still loses confidence.
MIN_PEAK_KEV = 40.0

_RULE_LINES = {iso: _rule_lines(lines) for iso, lines in _LINES_BY_ISOTOPE.items()}


def _default_tolerance(energy_kev: float) -> float:
    """
    Adaptive tolerance matching the resolution of a CsI(Tl) scintillator:
    narrower at low energy and somewhat wider at high energy.
    """
    return max(8.0, min(28.0, 0.022 * energy_kev))


# Confidence cap for an identification that the rest of the spectrum contradicts (below the 50 threshold)
CONTRADICTED_MAX = 45.0
# In the real Ra-226 spectrum, Pb-214 (352 keV) is about 1.6 times higher than Ra-226 (186 keV); the margin
# allows for radon loss. A peak near 352 keV below this ratio is noise, not a radium daughter.
MIN_PB214_RA226_RATIO = 0.3
# Highest 60-70 keV peak that each source explains by itself, relative to a companion line. Measured in real
# spectra: 0.55 in uranium glass (Th-234: 63 against 93 keV) and 1.8 in Th-232 (against Pb-212, 239 keV),
# a thoriated tungsten welding rod, where the peak is the K X-rays of tungsten. Adding Am-241 at 5 counts/s gives about 3 and 4.
MAX_LOW_PEAK_TH234_RATIO = 1.5
MAX_LOW_PEAK_PB212_RATIO = 2.5


def _resolve_radium_uranium(results, heights):
    """
    Ra-226 (186.2 keV) and U-235 (185.7 keV) cannot be told apart by that line, so use their companions:
      - Radium shows its daughters: Pb-214 at 352 keV, or at least 295 keV plus Bi-214 at 609 keV.
      - Without them, a Th-234 peak (93 keV) means that the 186 keV line is U-235, not Ra-226. With
        no Th-234 either (short measurements) the line stays ambiguous and nothing is changed.
      - With the daughters present, U-235 needs a line of its own (143.8 keV) or the Th-234 pair.
      - Th-234 (63 + 93 keV) and U-235 without radium daughters is purified uranium (glass, glazes,
        depleted uranium): isotopes that explain nothing beyond its peaks are contradicted too.
      - The 60-70 keV peak of uranium and thorium samples is not evidence of Am-241 (59.5 keV) or of
        the Tl-201 X-rays (70 keV), unless it is too high for them. Its position does not help: these
        detectors can be off by several keV there, as much as the distance between the lines.
    """
    by_iso = {r["isotope"]: r for r in results}

    def lines(iso):
        return set(by_iso[iso]["matched_lines"]) if iso in by_iso else set()

    def cap(r):
        r["confidence"] = min(r["confidence"], CONTRADICTED_MAX)

    pb214, bi214 = lines("Pb-214"), lines("Bi-214")
    radium = 351.9 in pb214 or (295.2 in pb214 and 609.3 in bi214)
    if radium and heights and "Ra-226" in by_iso:
        h186 = heights.get(by_iso["Ra-226"]["_match"].get(186.2), 0.0)
        strongest = max(heights[pk] for line, pk in by_iso["Pb-214"]["_match"].items() if line in (295.2, 351.9))
        radium = strongest >= MIN_PB214_RA226_RATIO * h186
    th234 = lines("Th-234")
    thorium234 = {63.3, 92.6} <= th234
    u235 = lines("U-235")

    th232 = 238.6 in lines("Pb-212") and (583.2 in lines("Tl-208") or len(lines("Ac-228")) >= 2)
    limit = 0.0
    if thorium234:
        limit = MAX_LOW_PEAK_TH234_RATIO * heights.get(by_iso["Th-234"]["_match"][92.6], 0.0)
    if th232:
        limit = max(limit, MAX_LOW_PEAK_PB212_RATIO * heights.get(by_iso["Pb-212"]["_match"][238.6], 0.0))
    am241_excess = False
    for iso, line in (("Am-241", 59.5), ("Tl-201", 70.1)):
        if limit > 0.0 and iso in by_iso and by_iso[iso]["_peaks"] == {by_iso[iso]["_match"].get(line)}:
            if heights[by_iso[iso]["_match"][line]] <= limit:
                cap(by_iso[iso])
            elif iso == "Am-241":
                am241_excess = True

    if radium:
        if "U-235" in by_iso and 143.8 not in u235 and not thorium234:
            cap(by_iso["U-235"])
        return
    if "Ra-226" in by_iso and 92.6 in th234:
        cap(by_iso["Ra-226"])
    if thorium234 and 185.7 in u235:
        uranium = {"Th-234", "Pa-234m", "U-235"}
        explained = set().union(*(by_iso[i]["_peaks"] for i in uranium if i in by_iso))
        for r in results:
            if r["isotope"] == "Am-241" and am241_excess:
                continue
            if r["isotope"] not in uranium and r["_peaks"] <= explained:
                cap(r)


def score_isotopes(peak_energies, peak_counts=None, tolerance_kev: float | None = None):
    """
    Evaluate which isotopes best explain the set of detected peaks.

    Includes:
      - A penalty for single-line isotopes, to avoid false positives
        (e.g. Ra-224 or Am-241 with 1/1) over multi-line emitters.
      - A chain consistency bonus (Th-232 / U-238) when several daughters
        of the same natural parent appear in the spectrum at once.
      - Ra-226 versus U-235 at 186 keV, resolved by their companion lines.
      - Peaks below MIN_PEAK_KEV are ignored.
    """
    if peak_energies is None or len(peak_energies) == 0:
        return []
    keep = [i for i, e in enumerate(peak_energies) if e >= MIN_PEAK_KEV]
    if not keep:
        return []
    if peak_counts is not None and len(peak_counts) == len(peak_energies):
        peak_counts = [peak_counts[i] for i in keep]
    peak_energies = [peak_energies[i] for i in keep]

    energies = [float(e) for e in peak_energies]
    if peak_counts is not None and len(peak_counts) == len(energies):
        max_log = math.log1p(max(float(max(peak_counts)), 1.0))
        weights = [
            max(0.25, math.log1p(max(float(c), 0.0)) / max(max_log, 1e-6))
            for c in peak_counts
        ]
    else:
        weights = [1.0] * len(energies)
    heights = dict(zip(energies, map(float, peak_counts))) if peak_counts is not None and len(peak_counts) == len(energies) else {}

    results = []
    for iso, lines in _RULE_LINES.items():
        total_weight = sum(inten for _, inten, _ in lines)
        matched_weight = 0.0
        weighted_signal = 0.0
        matched_lines = []
        matched_peaks = {}
        proximity_bonus = 0.0
        main_line_matched = False
        max_matched_inten = 0.0

        max_inten = max(inten for _, inten, _ in lines)

        for line_e, inten, _ in lines:
            tol = _default_tolerance(line_e) if tolerance_kev is None else tolerance_kev
            best_diff = float("inf")
            best_w = 0.0
            best_peak = None
            for pe, pw in zip(energies, weights):
                d = abs(pe - line_e)
                if d <= tol and d < best_diff:
                    best_diff = d
                    best_w = pw
                    best_peak = pe
            if best_diff <= tol:
                matched_lines.append(line_e)
                matched_peaks[line_e] = best_peak
                matched_weight += inten
                weighted_signal += inten * (0.35 + 0.65 * best_w)
                prox = 1.0 - (best_diff / max(tol, 1e-6))
                proximity_bonus += inten * prox * (0.4 + 0.6 * best_w)
                if inten > max_matched_inten:
                    max_matched_inten = inten
                if inten >= max_inten * 0.99:
                    main_line_matched = True

        if not matched_lines:
            continue

        coverage = weighted_signal / max(total_weight, 1e-6)
        avg_prox = proximity_bonus / max(matched_weight, 1e-6)

        # Strong penalty if only a weak secondary line (<35%) appears without the main one
        if main_line_matched:
            main_factor = 1.0
        elif max_matched_inten < 0.35 * max_inten:
            main_factor = 0.28
        else:
            main_factor = 0.55

        # Moderate penalty for single-line isotopes (keeps 1/1 from beating chains/multi-line emitters)
        single_line_factor = 0.72 if len(lines) == 1 else 1.0

        # Bonus for confirming multiple lines
        multi_bonus = min(0.24, 0.08 * (len(matched_lines) - 1))

        raw_conf = 100.0 * (0.62 * coverage + 0.30 * avg_prox + multi_bonus) * main_factor * single_line_factor
        score = matched_weight * (1.0 + 0.4 * avg_prox) * main_factor * single_line_factor + multi_bonus

        results.append({
            "isotope": iso,
            "confidence": min(99.0, raw_conf),
            "matched_lines": sorted(matched_lines),
            "total_lines": len(lines),
            "score": score,
            "_peaks": set(matched_peaks.values()),
            "_match": matched_peaks,
        })

    # Second pass: natural chain consistency (Th-232 / U-238)
    # Only daughters with at least 1 match and a reasonable base confidence (>= 18%) count
    chain_hits: dict[str, int] = {}
    for r in results:
        chain = _ISO_TO_CHAIN.get(r["isotope"])
        if chain and r["confidence"] >= 18.0:
            chain_hits[chain] = chain_hits.get(chain, 0) + 1

    for r in results:
        chain = _ISO_TO_CHAIN.get(r["isotope"])
        if chain and chain_hits.get(chain, 0) >= 2:
            extra_daughters = chain_hits[chain] - 1
            chain_bonus = min(22.0, 9.0 * extra_daughters)
            r["confidence"] = min(99.0, r["confidence"] + chain_bonus)
            r["score"] += 0.25 * extra_daughters

    _resolve_radium_uranium(results, heights)

    # Third pass: if another well-identified isotope explains the same peaks and at least two more,
    # the first one cannot rank above it (e.g. Xe-133, 31 + 81 keV, versus Ba-133).
    base = {r["isotope"]: r["confidence"] for r in results}
    for r in results:
        for o in results:
            if (base[o["isotope"]] >= 50.0 and len(o["_peaks"]) >= len(r["_peaks"]) + 2 and r["_peaks"] < o["_peaks"]
                    and not (_ISO_TO_CHAIN.get(r["isotope"]) and _ISO_TO_CHAIN.get(r["isotope"]) == _ISO_TO_CHAIN.get(o["isotope"]))):
                r["confidence"] = min(r["confidence"], base[o["isotope"]] - 5.0)
    for r in results:
        chain = _ISO_TO_CHAIN.get(r["isotope"])
        r["alone"] = bool(chain) and len(r["matched_lines"]) == 1 and chain_hits.get(chain, 0) < 2
        del r["_peaks"], r["_match"]
        r["confidence"] = round(r["confidence"], 1)

    results.sort(key=lambda r: (r["confidence"], r["score"]), reverse=True)
    return results


# Confidence of score_isotopes from which an isotope counts as seen in the peaks
PEAK_CONFIDENCE = 40.0
# The photons that scatter in the sample and around it leave humps below this energy, and more so when a background
# measured without the sample is subtracted. In a real spectrum of potassium, one at 94 keV looked like Th-234 (92.6 keV)
SCATTER_MAX_KEV = 150.0
# They can label a peak whatever the result says: the natural background is in every spectrum, and the artefacts
# are not a source. Ra-224 is left out because its line is hidden under that of Pb-212, much stronger
_NATURAL = {"K-40"}.union(*DECAY_CHAINS.values()) - {"Ra-224"}
_ARTEFACTS = {"Aniq. e+e-", "Pb X-ray"}
# The isotopes of the result are known to be there, so their lines can be somewhat further from the peak than in
# _default_tolerance (0.022): in a real Ra-226 spectrum, the 768 keV line of Bi-214 appears at 751 keV
SUPPORTED_TOLERANCE = 0.03
# Limit of that tolerance, in keV, for a peak that nothing else explains: about half the width of a peak at
# 1600 keV. In a real spectrum of thorium and uranium, the 1588 keV line of Ac-228 appears at 1550 keV,
# joined with weaker lines below it
SUPPORTED_MAX_KEV = 48.0
# Peaks that a strong line leaves lower down, when one of the two 511 keV photons of a pair escapes from the
# crystal. They only label peaks of an isotope of the result: they are not evidence for the rules
_ESCAPE_LINES = (("Tl-208", 2614.5 - 511.0, "Talio-208 (escape simple de 2614.5 keV)"),)

# The photons of a line that scatter once in the crystal and escape leave a hump that ends at the Compton edge. Its top is
# below the edge: between these limits, in widths of a peak, in simulated spectra of the three crystals
COMPTON_WIDTHS = (-0.1, 1.9)
# Edges below this are not named: the photons that come back from what is around the detector leave a hump at up to half of
# 511 keV, and in simulated spectra of Ba-133, I-131 and Ir-192 it is what was found there
COMPTON_MIN_KEV = 255.5


def compton_edges(energies, heights, matches) -> list:
    """
    For each peak, True if nothing names it and it is where a line of the spectrum leaves its Compton edge. `matches`: what
    identify_peak gives for each one. The line has to be at least as high as the hump. The decay chains do not count:
    with so many lines, there would be an edge almost anywhere.
    """
    chains = set().union(*DECAY_CHAINS.values())
    lines = [(m[1], height) for m, height in zip(matches, heights) if m and m[0] not in chains and height > 0]
    found = []
    for energy, height, match in zip(energies, heights, matches):
        near = False
        for line, line_height in lines if match is None else ():
            edge = line * (1.0 - 1.0 / (1.0 + 2.0 * line / 511.0))
            low, high = COMPTON_WIDTHS
            near |= edge > COMPTON_MIN_KEV and line_height >= height and low <= (edge - energy) / fwhm_kev(edge) <= high
        found.append(bool(near))
    return found


def label_scores(candidates, supported=None) -> dict:
    """
    {isotope: confidence} of the result of score_isotopes, to label the peaks. With a result (`supported`, see
    identify_peak), an isotope of a natural series that is not in it needs more than one low line: that can be scatter.
    """
    return {c["isotope"]: c["confidence"] for c in candidates
            if supported is None or c["isotope"] in supported or not c["alone"] or c["matched_lines"][0] >= SCATTER_MAX_KEV}


def _closest_line(energy_kev, tol, isotopes, scores):
    best_match = None
    best_rank = float("-inf")
    for iso, line_e, desc in ((i, e, d) for i, lines in _RULE_LINES.items() for e, _, d in lines):
        diff = abs(energy_kev - line_e)
        if diff <= tol and (isotopes is None or iso in isotopes):
            rank = 1.0 - (diff / max(tol, 1e-6)) + 0.90 * (scores.get(iso, 0.0) / 100.0)
            if rank > best_rank:
                best_rank = rank
                best_match = (iso, line_e, desc, diff)
    if best_match is None:
        return None
    # Lines that a Radiacode cannot separate make one peak, and it belongs to the strongest: the peak that appears
    # at 328-334 keV is the 338 keV line of Ac-228, not the one of 328 keV, almost four times weaker
    iso, line_e, _, _ = best_match
    intensity = max(i for e, i, _ in _RULE_LINES[iso] if e == line_e)
    together = [(i, e, d) for e, i, d in _RULE_LINES[iso]
                if i >= 2.0 * intensity and max(abs(e - line_e), abs(e - energy_kev)) < 0.5 * fwhm_kev(e)]
    if together:
        _, line_e, desc = max(together)
        best_match = (iso, line_e, desc, abs(energy_kev - line_e))
    return best_match


def identify_peak(energy_kev: float, tolerance_kev: float | None = None, candidate_scores: dict | None = None,
                  supported: set | None = None):
    """
    Find the most likely gamma line for `energy_kev`.

    If `candidate_scores` is given (a dict `{isotope: confidence}` obtained from
    `score_isotopes`), it breaks ties and favours isotopes with several confirmed lines
    or consistency within a natural chain (e.g. Tl-208 versus Cs-134 at ~575 keV). Isotopes
    below PEAK_CONFIDENCE are left out: the rest of the spectrum does not show them.

    `supported` is the set of isotopes of the result (`verdict.supported_isotopes`), or None if there is no
    result. They go first, whatever their confidence. Of the rest, only the natural background and the
    artefacts can label a peak, so that no label contradicts the result.

    Returns a tuple:
        (isotope, reference_energy, description, abs_difference)
    or None if there is no match within the tolerance or the peak is below MIN_PEAK_KEV.
    """
    if energy_kev < MIN_PEAK_KEV:
        return None
    tol = _default_tolerance(energy_kev) if tolerance_kev is None else tolerance_kev
    scores = candidate_scores or {}
    if supported:
        wide = max(tol, min(28.0, SUPPORTED_TOLERANCE * energy_kev)) if tolerance_kev is None else tol
        match = _closest_line(energy_kev, wide, supported, scores)
        if match:
            return match
        for iso, line_e, desc in _ESCAPE_LINES:
            if iso in supported and abs(energy_kev - line_e) <= wide:
                return iso, line_e, desc, abs(energy_kev - line_e)
    allowed = None
    if candidate_scores is not None or supported is not None:
        allowed = {iso for iso, confidence in scores.items() if confidence >= PEAK_CONFIDENCE}
        if supported is not None:
            allowed &= _NATURAL
        allowed |= _ARTEFACTS
    match = _closest_line(energy_kev, tol, allowed, scores)
    if match is None and supported and tolerance_kev is None:
        match = _closest_line(energy_kev, min(SUPPORTED_MAX_KEV, SUPPORTED_TOLERANCE * energy_kev), supported, scores)
    return match
