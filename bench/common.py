"""
Benchmark utilities.

Reuses the real code of the app (the gammanet package) whenever possible,
to measure exactly what the user sees:
  - file loading:            app.load_spectrum_file
  - Th-232 self-calibration: app.compute_th232_calibration
  - neural network:          network.Network
  - rules:                   isotopes.score_isotopes
  - peak detection:          background.significant_peaks
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(REPO_DIR, "bench")
DATA_DIR = os.path.join(BENCH_DIR, "data")

sys.path[:0] = [REPO_DIR, os.path.join(REPO_DIR, "training")]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


from gammanet import app  # noqa: E402
from gammanet.background import beta_excess, significant_peaks  # noqa: E402
from gammanet.isotopes import score_isotopes  # noqa: E402
from gammanet.network import Network  # noqa: E402
from gammanet.paths import NETWORK_PATH  # noqa: E402
from gammanet.verdict import BETA, UNKNOWN, judge  # noqa: E402

# True class of each real file. Class names are in Spanish, as in the training.
# "acceptable": classes that are not the correct one but physically describe the same thing
# (a Ra-226 source has the same daughters as the U-238 series).
REAL_SPECTRA = {
    "Thorium-232.xml": {"truth": "Serie Th-232", "acceptable": set()},
    "Radium-226.xml": {"truth": "Serie Ra-226", "acceptable": {"Serie U-238"}},
    # Uranium glass ("Uranio" = uranium), same place as the background. It has its own section in the
    # report. Test only, not for tuning the simulator.
    "Uranio.xml": {"truth": "Uranio purificado (sin Ra)", "acceptable": set()},
    # Environmental background without a sample ("Fondo" = background): the correct result is to detect
    # nothing except K-40 and, at most, traces of the natural series (NATURAL_TRACES). Test only, not
    # for tuning the simulator.
    "Fondo.xml": {"truth": None, "acceptable": set()},
}
NATURAL_TRACES = {"Serie Th-232", "Serie Ra-226", "Serie U-238"}

# Daughters -> chain, to convert the output of the rules (single isotopes) into chains
RULES_TO_CHAIN = {
    "Ra-224": "Serie Th-232", "Ac-228": "Serie Th-232", "Pb-212": "Serie Th-232",
    "Bi-212": "Serie Th-232", "Tl-208": "Serie Th-232",
    "Ra-226": "Serie Ra-226", "Pb-214": "Serie Ra-226", "Bi-214": "Serie Ra-226",
    "Pb-210": "Serie Ra-226",
    "Th-234": "Serie U-238", "Pa-234m": "Serie U-238",
}


def load_real(name):
    """Return (energies_keV, counts, time_s) using the app's reader."""
    return app.load_spectrum_file(os.path.join(DATA_DIR, name))


def trim_overflow(energies, counts):
    """The app discards the last 4 channels (overflow) before analysing."""
    if len(energies) > 10:
        return energies[:-4], counts[:-4]
    return energies, counts


# ------------------------------------------------------------------
# Neural network
# ------------------------------------------------------------------
NETWORK = Network(NETWORK_PATH)


def predictions(energies, counts, background=None, factor=0.0):
    """
    (class, probability in %, share of the counts) of each class, as `judge` wants them. `background`: its raw counts;
    `factor`: time of the sample / time of the background.
    """
    probabilities, shares = NETWORK(energies, counts, background, factor)
    return list(zip(NETWORK.labels, (100.0 * probabilities).tolist(), shares.tolist()))


# ------------------------------------------------------------------
# Rules (same peak detection as the app)
# ------------------------------------------------------------------
def rules_predict(energies, counts, scaled_bg=None, bg_scale=1.0):
    """`counts` is the raw spectrum, also when there is a background to subtract."""
    idx, peak_c, _ = significant_peaks(energies, counts, scaled_bg=scaled_bg, bg_scale=bg_scale)
    peak_e = energies[idx]
    if len(peak_e) == 0:
        return [], peak_e
    return score_isotopes(peak_e, peak_c), peak_e


def verdict(energies, counts, background=None, factor=0.0):
    """What the app says, with the same steps. `background` and `factor`: see predictions."""
    known = background is not None and factor > 0
    scaled = np.asarray(background) * factor if known else None
    candidates, _ = rules_predict(energies, counts, scaled, factor if known else 1.0)
    total = float(counts.sum())
    excess = total / max(float(scaled.sum()), 1.0) - 1.0 if known else None
    beta = known and beta_excess(energies, counts, scaled, factor) is not None
    return judge(predictions(energies, counts, background, factor), candidates, total, excess, beta)


def named(result):
    """Classes that a verdict names."""
    names = {f.label for f in result.findings}
    if result.state == "beta":
        names.add(BETA)
    return names | ({UNKNOWN} if result.unknown else set())


# ------------------------------------------------------------------
# Augmentation with real data
# ------------------------------------------------------------------
def thin(counts, n_target, rng):
    """Binomial subsampling: simulates a shorter measurement of the same spectrum."""
    total = counts.sum()
    p = min(1.0, n_target / total)
    return rng.binomial(counts.astype(np.int64), p).astype(float)
