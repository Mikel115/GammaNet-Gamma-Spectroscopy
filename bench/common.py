"""
Benchmark utilities.

Reuses the real code of the app (app-v20.py) and isotopes.py whenever possible,
to measure exactly what the user sees:
  - file loading:            app.load_spectrum_file
  - Th-232 self-calibration: app.compute_th232_calibration
  - CNN prediction:          app.GammaSpecApp._predict_cnn (called without a window)
  - rules:                   isotopes.score_isotopes
  - peak detection:          background.detect_peaks
"""
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(REPO_DIR, "bench")
DATA_DIR = os.path.join(BENCH_DIR, "data")

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _load_app_module():
    spec = importlib.util.spec_from_file_location("gamma_app", os.path.join(REPO_DIR, "app-v20.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


app = _load_app_module()
from background import detect_peaks  # noqa: E402
from isotopes import score_isotopes  # noqa: E402

# True label of each real file -> CNN class. Class names are in Spanish, as in gamma_labels.json.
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
# CNN (app code)
# ------------------------------------------------------------------
_cnn_ctx = None


def _cnn_context():
    global _cnn_ctx
    if _cnn_ctx is None:
        import torch
        with open(os.path.join(REPO_DIR, "gamma_labels.json"), encoding="utf-8") as f:
            labels = json.load(f)
        model = app.GammaCNN1D(len(labels))
        model.load_state_dict(torch.load(os.path.join(REPO_DIR, "gamma_cnn.pt"), map_location="cpu", weights_only=True))
        model.eval()
        _cnn_ctx = SimpleNamespace(cnn_model=model, cnn_labels=labels, cnn_device=torch.device("cpu"))
    return _cnn_ctx


def cnn_labels():
    return list(_cnn_context().cnn_labels)


def cnn_predict(energies, counts):
    """The app's top 5: list of (label, prob_%, evidence)."""
    return app.GammaSpecApp._predict_cnn(_cnn_context(), energies, counts)


def cnn_probs(energies, counts):
    """Probabilities of all classes (same preprocessing as the app)."""
    import torch
    ctx = _cnn_context()
    clean = counts.astype(np.float32).copy()
    if len(clean) > 6:
        clean[-4:] = 0.0
    grid_e = np.linspace(0.0, 3000.0, 1024, dtype=np.float32)
    interp_c = np.interp(grid_e, energies, clean, left=0.0, right=0.0).astype(np.float32)
    x0 = np.log1p(np.clip(interp_c, 0.0, None)).astype(np.float32)
    if x0.max() <= 0:
        return {lbl: 0.0 for lbl in ctx.cnn_labels}
    x0 /= x0.max()
    k = np.ones(41, dtype=np.float32) / 41.0
    base = np.convolve(np.pad(x0, 20, mode="edge"), k, mode="valid")
    x1 = x0 - base
    if np.abs(x1).max() > 1e-6:
        x1 /= np.abs(x1).max()
    x = torch.from_numpy(np.stack([x0, x1])[None].astype(np.float32))
    with torch.no_grad():
        p = torch.sigmoid(ctx.cnn_model(x)[0]).numpy()
    return dict(zip(ctx.cnn_labels, p.tolist()))


# ------------------------------------------------------------------
# Rules (same peak detection as the app)
# ------------------------------------------------------------------
def rules_predict(energies, counts, scaled_bg=None, bg_scale=1.0):
    idx, peak_c = detect_peaks(energies, counts, scaled_bg=scaled_bg, bg_scale=bg_scale)
    peak_e = energies[idx]
    if len(peak_e) == 0:
        return [], peak_e
    return score_isotopes(peak_e, peak_c), peak_e


def rules_chain_scores(candidates):
    """Maximum confidence of the rules per chain (and per single isotope)."""
    out = {}
    for c in candidates:
        key = RULES_TO_CHAIN.get(c["isotope"], c["isotope"])
        out[key] = max(out.get(key, 0.0), float(c["confidence"]))
    return out


# ------------------------------------------------------------------
# Augmentation with real data
# ------------------------------------------------------------------
def thin(counts, n_target, rng):
    """Binomial subsampling: simulates a shorter measurement of the same spectrum."""
    total = counts.sum()
    p = min(1.0, n_target / total)
    return rng.binomial(counts.astype(np.int64), p).astype(float)
