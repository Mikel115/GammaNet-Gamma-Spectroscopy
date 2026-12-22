"""
GPU-optimised training (RTX 3080) of a lightweight 1D CNN
with support for DECAY CHAINS (parent isotopes), FALLOUT and mixtures.

Requirements:
    pip install torch numpy

Spectra are simulated in batches on the GPU itself: every training step uses new spectra.

Output:
    - training/gamma_cnn.pt             (PyTorch weights (2 channels))
    - gammanet/model/gamma_cnn.npz      (the same weights ready for the app, which does not use PyTorch)
    - gammanet/model/gamma_labels.json  (exact order of the parent classes / isotopes)
"""

import copy
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "tools")]
from export_cnn import export  # noqa: E402
from gammanet.isotopes import ISOTOPE_LIBRARY  # noqa: E402
from gammanet.paths import LABELS_PATH, MODEL_PATH  # noqa: E402


# ------------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------------
NUM_CHANNELS = 1024
E_MIN, E_MAX = 0.0, 3000.0
ENERGIES = np.linspace(E_MIN, E_MAX, NUM_CHANNELS, dtype=np.float32)

# Generic labels/artefacts that do not get a class of their own
EXCLUDE_LABELS = {"Aniq. e+e-", "Pb X-ray"}

# Definition of families / decay chains (parent isotope -> {daughter: relative_weight})
# Class names are in Spanish because gamma_labels.json stores them; the app translates them (see i18n.py).
# In the natural series, the weight is the emission probability per decay of the main line of each
# daughter in equilibrium, relative to Pb-212 (238.6 keV, 43.6%) or Pb-214 (351.9 keV, 35.6%).
# Exception: Th-234, Pa-234m and U-235 are kept ~3 times above equilibrium in the U-238 series;
# otherwise it would be almost indistinguishable from the Ra-226 one.
DECAY_CHAINS = {
    "Serie Th-232": {
        "Ra-224": 0.09,
        "Ac-228": 0.59,
        "Pb-212": 1.00,
        "Bi-212": 0.15,
        "Tl-208": 0.82,
    },
    "Serie U-238": {
        "Th-234": 0.35,
        "Pa-234m": 0.08,
        "U-235": 0.20,
        "Ra-226": 0.10,
        "Pb-214": 1.00,
        "Bi-214": 1.28,
        "Pb-210": 0.12,
    },
    # Uranium glass, ceramics, depleted uranium...: chemical purification removes radium and its
    # daughters. Real intensities relative to Th-234 (92.6 keV, 4.2%), with U-235 at natural abundance.
    "Uranio purificado (sin Ra)": {
        "Th-234": 1.00,
        "Pa-234m": 0.20,
        "U-235": 0.62,
    },
    "Serie Ra-226": {
        "Ra-226": 0.10,
        "Pb-214": 1.00,
        "Bi-214": 1.28,
        "Pb-210": 0.12,
    },
    "Fallout (Fisión reciente)": {
        "I-131": 1.00,
        "Te-132": 0.80,
        "I-132": 0.85,
        "Mo-99": 0.55,
        "Tc-99m": 0.70,
        "Ba-140": 0.75,
        "La-140": 0.85,
        "Xe-133": 0.50,
        "Ru-103": 0.65,
        "Ce-141": 0.55,
    },
    "Fallout (Fisión persistente)": {
        "Cs-137": 1.00,
        "Cs-134": 0.85,
        "Zr-95": 0.70,
        "Nb-95": 0.75,
        "Ru-106": 0.50,
        "Ce-144": 0.45,
        "Sb-125": 0.40,
    },
    "Activación / Material fisible": {
        "Co-60": 1.00,
        "Mn-54": 0.70,
        "Eu-152": 0.65,
        "Eu-154": 0.60,
        "U-235": 0.50,
        "Am-241": 0.65,
        "Pu-239": 0.30,
    },
}

# Daughters learned within their parent chain (not as separate classes)
CHAIN_DAUGHTERS = {
    "Ra-224", "Ac-228", "Pb-212", "Bi-212", "Tl-208",
    "Th-234", "Pa-234m", "Ra-226", "Pb-214", "Bi-214", "Pb-210",
    "Te-132", "I-132", "Mo-99", "Ba-140", "La-140", "Xe-133", "Ru-103", "Ce-141",
    "Zr-95", "Nb-95", "Ru-106", "Ce-144", "Sb-125",
    "Eu-154", "Pu-239",
}

# Daughters affected by radon gas (Rn-222) escape -> larger variation in the simulation
RADON_DAUGHTERS = {"Pb-214", "Bi-214", "Pb-210"}

# Bi/Pb K X-rays that accompany the daughters (internal conversion and fluorescence). They are part of
# the chain's signature: (energy_keV, intensity relative to the main line of weight 1.00).
# For Th-232 the Kα lines are already in isotopes.py (Pb-212), so only the Kβ is added here.
CHAIN_XRAYS = {
    "Serie Th-232": [(87.3, 0.18)],
    "Serie U-238": [(74.8, 0.17), (77.1, 0.29), (87.3, 0.13)],
    "Serie Ra-226": [(74.8, 0.17), (77.1, 0.29), (87.3, 0.13)],
}
# Uranium K self-fluorescence
CHAIN_XRAYS["Uranio purificado (sin Ra)"] = [(94.7, 0.06), (98.4, 0.10), (111.0, 0.05)]
PURIFIED_U = "Uranio purificado (sin Ra)"
# Tungsten K fluorescence: thoriated TIG electrodes are a very common Th-232 source.
W_XRAYS = [(58.8, 1.00), (67.2, 0.30)]

# Indoor air radon: only the short-lived daughters (without the 186 keV line of Ra-226).
# It is part of the background, so it has no label.
RADON = "Ambient radon"
# Hump of radiation scattered off walls and floor: (maximum in keV) and (width, sigma of ln E)
HUMP_PEAK_RANGE = (60.0, 150.0)
HUMP_WIDTH_RANGE = (0.25, 0.80)

# Exponent of the drop in photopeak efficiency with energy. The benchmark with real
# spectra (bench/) gives 1.2-2.1; it used to be sampled from 0.75-1.15.
EFF_EXP_RANGE = (1.1, 2.0)
EFF_EXP_NOMINAL = 1.6
# Resolution (FWHM at 662 keV, in %): covers the Radiacode variants and the spread between devices
FWHM_RANGE = (7.0, 10.5)

NUM_TRAIN_SAMPLES = 200_000   # new spectra per epoch (never repeated)
NUM_VAL_SAMPLES = 20_000      # fixed set, with a different seed
BATCH_SIZE = 512
EPOCHS = 80
PATIENCE = 15                 # early stopping: epochs without improving the validation F1
LEARNING_RATE = 2.0e-3
SEED = 42
VAL_SEED = 4242
CHECKPOINT = "gamma_train.ckpt"   # allows resuming if training is interrupted


def build_isotope_dict():
    raw_lines = defaultdict(list)
    for iso, energy, inten, _desc in ISOTOPE_LIBRARY:
        if iso in EXCLUDE_LABELS:
            continue
        raw_lines[iso].append((float(energy), float(inten)))

    # Classes = parent chains + standalone isotopes (U-235, Cs-137, I-131, Co-60, etc. are kept)
    standalone = [iso for iso in raw_lines.keys() if iso not in CHAIN_DAUGHTERS]
    labels = sorted(list(DECAY_CHAINS.keys()) + standalone)
    return labels, raw_lines


LABELS, RAW_ISO_LINES = build_isotope_dict()
NUM_CLASSES = len(LABELS)


# ------------------------------------------------------------------
# 2. Realistic simulation of CsI(Tl) spectra with parent chains
# ------------------------------------------------------------------
def csi_sigma_kev(energy_kev: float, fwhm_662_pct: float = 8.5) -> float:
    fwhm_662 = (fwhm_662_pct / 100.0) * 661.7
    fwhm = fwhm_662 * math.sqrt(max(energy_kev, 20.0) / 661.7)
    return fwhm / 2.35482


def photopeak_efficiency(e_gamma, eff_exp):
    """Relative photopeak efficiency (1 at 150 keV, saturated at low energy)."""
    e_gamma = torch.as_tensor(e_gamma, dtype=torch.float32)
    return torch.clamp((torch.clamp(e_gamma, min=60.0) / 150.0) ** (-eff_exp), max=1.8)


def preprocess_two_channels(counts: torch.Tensor) -> torch.Tensor:
    """
    Build the CNN input, [B, 1024] -> [B, 2, 1024] (same as _predict_cnn in gammanet/app.py):
      - Channel 0: log1p-scaled spectrum normalised to [0, 1] (overall shape).
      - Channel 1: log1p spectrum without the continuum (subtracting a 41-channel moving average),
                   normalised by its absolute maximum (highlights weak photopeaks).
    """
    x0 = torch.log1p(counts.clamp(min=0.0))
    x0 = x0 / x0.amax(dim=1, keepdim=True).clamp(min=1e-6)
    baseline = F.avg_pool1d(F.pad(x0[:, None], (20, 20), mode="replicate"), 41, stride=1)[:, 0]
    x1 = x0 - baseline
    x1 = x1 / x1.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
    return torch.stack([x0, x1], dim=1)


def nominal_response() -> dict:
    """Average response, without random sampling (used by the benchmark to compare with real data)."""
    return {
        "fwhm_pct": 8.5, "eff_exp": EFF_EXP_NOMINAL, "compton": 0.32, "compton_pow": 0.85,
        "backscatter": 0.45, "scatter": 0.13, "scatter_tau": 170.0, "escape": 0.5, "absorb": 0.4,
    }


def render_lines(ax: torch.Tensor, e: torch.Tensor, amp0: torch.Tensor, resp: dict) -> torch.Tensor:
    """
    Noise-free response to each gamma line, [N, 1024]: photopeak, Compton continuum with its edge
    smoothed by the resolution, backscatter, multiple scattering and escape peaks.
    Inputs: `ax` [N, 1024] energy axis; `e`, `amp0` and each value of `resp`, [N, 1].
    `amp0` is the emitted height (before applying the photopeak efficiency).
    """
    def sigma(x):
        return resp["fwhm_pct"] / 100.0 * 661.7 / 2.35482 * torch.sqrt(x.clamp(min=20.0) / 661.7)

    def gauss(mu, s):
        return torch.exp(-0.5 * ((ax - mu) / s) ** 2)

    def soft_step(edge, s):
        return 0.5 * torch.erfc((ax - edge) / (math.sqrt(2.0) * s))

    amp0 = amp0 * torch.exp(-resp["absorb"] * (60.0 / e) ** 2.5)
    amp = amp0 * photopeak_efficiency(e, resp["eff_exp"])
    out = amp * gauss(e, sigma(e))

    # Compton continuum: almost flat, with a gentle rise towards the edge
    edge = e * (1.0 - 1.0 / (1.0 + 2.0 * e / 511.0))
    c_amp = amp * resp["compton"] * (e / 661.7) ** resp["compton_pow"] * (e >= 80.0)
    out += c_amp * (0.70 + 0.30 * (ax / edge).clamp(0.0, 1.0) ** 2) * soft_step(edge, 1.3 * sigma(edge))

    # Backscatter: E' = E / (1 + 2E/511)
    e_bs = e - edge
    out += c_amp * resp["backscatter"] * (e >= 150.0) * gauss(e_bs, 1.6 * sigma(e_bs))

    # Multiple scattering: photons lose energy before reaching the crystal and are detected with high
    # efficiency at low energy, so this scales with the emission and not with the photopeak.
    s_amp = amp0 * resp["scatter"] * (e >= 120.0)
    out += s_amp * torch.exp(-ax.clamp(min=0.0) / resp["scatter_tau"]) * soft_step(0.9 * e, sigma(e))

    # Single and double escape from pair production
    pair = amp * resp["escape"] * ((e - 1300.0) / 1300.0).clamp(0.0, 1.0)
    out += 0.5 * pair * gauss(e - 511.0, sigma(e - 511.0))
    out += pair * gauss(e - 1022.0, sigma(e - 1022.0))
    return out


def label_lines(label: str):
    """
    Lines of a class: list of (energy, height, group, depends_on_radon, type).
    Lines in the same group (same daughter) share the intensity variation.
    """
    if label == "Pb fluorescence":
        return [(74.9, 1.0, 0, False, "gamma"), (84.9, 0.45, 0, False, "gamma")]
    if label == RADON:
        rows = [(e, w * i, 0, False, "gamma") for d, w in (("Pb-214", 1.00), ("Bi-214", 1.28)) for e, i in RAW_ISO_LINES[d]]
        return rows + [(e, i, 0, False, "x") for e, i in CHAIN_XRAYS["Serie Ra-226"]]
    if label not in DECAY_CHAINS:
        return [(e, i, 0, False, "gamma") for e, i in RAW_ISO_LINES[label]]
    has_radon = label in ("Serie U-238", "Serie Ra-226")
    rows = []
    for g, (daughter, weight) in enumerate(DECAY_CHAINS[label].items()):
        for e, i in RAW_ISO_LINES.get(daughter, []):
            rows.append((e, weight * i, g, has_radon and daughter in RADON_DAUGHTERS, "gamma"))
    g_x = len(DECAY_CHAINS[label])
    rows += [(e, i, g_x, has_radon, "x") for e, i in CHAIN_XRAYS.get(label, [])]
    if label == "Serie Th-232":
        rows += [(e, i, g_x + 1, False, "w") for e, i in W_XRAYS]
    return rows


def simulate_nominal(label: str, e_axis: np.ndarray) -> np.ndarray:
    """Average spectrum of a class, without noise, background or random sampling (for the benchmark)."""
    rows = [r for r in label_lines(label) if r[4] != "w"]
    e = torch.tensor([r[0] for r in rows])[:, None]
    amp = torch.tensor([r[1] for r in rows])[:, None]
    ax = torch.as_tensor(np.asarray(e_axis), dtype=torch.float32)[None, :]
    return render_lines(ax, e, amp, nominal_response()).sum(dim=0).numpy()


class SpectrumSimulator:
    """Generates batches of labelled synthetic spectra directly on `device`."""

    def __init__(self, device, seed: int):
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.grid = torch.linspace(E_MIN, E_MAX, NUM_CHANNELS, device=device)
        names = LABELS + ["Pb fluorescence", RADON]
        self.idx = {name: i for i, name in enumerate(names)}
        tables = [label_lines(name) for name in names]
        n_max = max(len(t) for t in tables)
        self.n_groups = 1 + max(r[2] for t in tables for r in t)

        def table(fn, fill, dtype):
            rows = [[fn(r) for r in t] + [fill] * (n_max - len(t)) for t in tables]
            return torch.tensor(rows, dtype=dtype, device=device)

        self.t_e = table(lambda r: r[0], 0.0, torch.float32)
        self.t_amp = table(lambda r: r[1], 0.0, torch.float32)
        self.t_group = table(lambda r: r[2], 0, torch.long)
        self.t_radon = table(lambda r: r[3], False, torch.bool)
        self.t_x = table(lambda r: r[4] == "x", False, torch.bool)
        self.t_w = table(lambda r: r[4] == "w", False, torch.bool)
        self.t_valid = table(lambda r: True, False, torch.bool)
        # Classes emitting above 250 keV: the only ones that can produce a hump at 60-150 keV
        self.is_hard = ((self.t_e > 250.0) & (self.t_amp > 0.1 * self.t_amp.amax(1, keepdim=True))).any(1)
        self.is_chain = torch.tensor([name in DECAY_CHAINS for name in names], device=device)

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * self._rand(n)

    def _logu(self, n, lo, hi):
        return torch.exp(self._u(n, math.log(lo), math.log(hi)))

    def _hump(self, n, e_axis):
        """Multiple Compton scattering in the surroundings: n broad humps of area 1, log-normal in energy."""
        peak = self._logu(n, *HUMP_PEAK_RANGE)[:, None]
        width = self._logu(n, *HUMP_WIDTH_RANGE)[:, None]
        hump = torch.exp(-0.5 * (torch.log(e_axis.clamp(min=1.0) / peak) / width) ** 2)
        return hump / hump.sum(1, keepdim=True)

    def _components(self, spec, comp, e_axis, resp):
        """Unit-area spectrum of each component: comp[i] (class) as seen in spectrum spec[i]."""
        n = len(comp)
        # Secular equilibrium with variation (±30%) and possible radon escape
        jitter = torch.where(self.is_chain[comp][:, None], 0.70 + 0.60 * self._rand(n, self.n_groups), 1.0)
        radon = torch.where(self._rand(n) < 0.35, self._u(n, 0.30, 1.15), self._u(n, 0.80, 1.15))
        x_rays = self._u(n, 0.6, 2.0)
        tungsten = self._u(n, 0.1, 1.2) * (self._rand(n) < 0.35)

        amp = self.t_amp[comp] * jitter.gather(1, self.t_group[comp])
        amp = torch.where(self.t_radon[comp], amp * radon[:, None], amp)
        amp = torch.where(self.t_x[comp], amp * x_rays[:, None], amp)
        amp = torch.where(self.t_w[comp], amp * tungsten[:, None], amp)

        i_comp, i_line = torch.nonzero(self.t_valid[comp] & (amp > 0), as_tuple=True)
        i_spec = spec[i_comp]
        lines = render_lines(
            e_axis[i_spec], self.t_e[comp][i_comp, i_line][:, None], amp[i_comp, i_line][:, None],
            {k: v[i_spec][:, None] for k, v in resp.items()},
        )
        out = torch.zeros(n, NUM_CHANNELS, device=self.device).index_add_(0, i_comp, lines)
        out = out / out.sum(dim=1, keepdim=True).clamp(min=1e-12)
        # Purified uranium: bremsstrahlung continuum from Pa-234m betas (2.27 MeV) in the sample itself
        brems = torch.exp(-e_axis[spec].clamp(min=0.0) / self._u(n, 100.0, 350.0)[:, None])
        k = self._logu(n, 0.2, 2.0) * (comp == self.idx[PURIFIED_U])
        out = out + k[:, None] * brems / brems.sum(dim=1, keepdim=True)
        return out / out.sum(dim=1, keepdim=True).clamp(min=1e-12)

    @torch.no_grad()
    def counts(self, n: int):
        """Return (counts [n, 1024], labels [n, classes], expected total counts [n])."""
        u, logu, rand = self._u, self._logu, self._rand
        # Calibration error: offset, gain and non-linearity (zero at both ends of the scale)
        e_axis = self.grid[None, :] * u(n, 0.982, 1.018)[:, None] + u(n, -12.0, 12.0)[:, None]
        pos = self.grid[None, :] / E_MAX
        e_axis = e_axis + u(n, -15.0, 15.0)[:, None] * 4.0 * pos * (1.0 - pos)
        e_axis = e_axis + u(n, -12.0, 12.0)[:, None] * torch.sin(2.0 * math.pi * pos)

        # Response of detector + surroundings, shared by the whole spectrum
        resp = {
            "fwhm_pct": u(n, *FWHM_RANGE),
            "eff_exp": u(n, *EFF_EXP_RANGE),
            # Height of the Compton continuum relative to the photopeak at 662 keV, and how it grows with energy
            "compton": logu(n, 0.15, 0.70),
            "compton_pow": u(n, 0.6, 1.1),
            "backscatter": u(n, 0.1, 0.8),
            "scatter": logu(n, 0.03, 0.60),
            "scatter_tau": u(n, 80.0, 260.0),
            "escape": u(n, 0.1, 0.9),
            # Low-energy absorption (encapsulation, self-absorption)
            "absorb": u(n, 0.0, 1.2),
        }

        # Measurement length: expected total counts. Mostly 1e3-1e6; some reach 2e7 to cover
        # measurements of many hours (the log1p scale depends on the total counts).
        total = 10.0 ** torch.where(rand(n) < 0.88, u(n, 3.0, 6.0), u(n, 6.0, 7.3))

        # Sources: 0 (22%), 1 (38%), 2 (28%) or 3 (12%) different classes (before the boost below)
        n_iso = torch.bucketize(rand(n), torch.tensor([0.22, 0.60, 0.88], device=self.device))
        keys = rand(n, NUM_CLASSES)
        # In minerals and soils, thorium and uranium/radium usually occur together: in 20% of the spectra
        # the first two sources are Th-232 and one of the uranium series (if there are at least two)
        natural = (rand(n) < 0.20).float()
        radium = (rand(n) < 0.5).float()
        keys[:, self.idx["Serie Th-232"]] += 2.0 * natural
        keys[:, self.idx["Serie Ra-226"]] += 2.0 * natural * radium
        keys[:, self.idx["Serie U-238"]] += 2.0 * natural * (1.0 - radium)
        n_iso = torch.where((natural > 0) & (n_iso == 1), 2, n_iso)
        # Purified uranium together with radium is the same as a mineral: never combined in one spectrum
        top = keys.argsort(dim=1, descending=True)[:, :3]
        has_ra = ((top == self.idx["Serie Ra-226"]) | (top == self.idx["Serie U-238"])).any(dim=1)
        keys[:, self.idx[PURIFIED_U]] -= 10.0 * has_ra
        chosen = keys.argsort(dim=1, descending=True)[:, :3]
        present = torch.arange(3, device=self.device)[None, :] < n_iso[:, None]
        y = torch.zeros(n, NUM_CLASSES, device=self.device).scatter_(1, chosen, present.float())

        # Split of counts: the background weighs between 3% and 150% of an intense source
        bg_w = logu(n, 0.03, 1.5)
        src_w = torch.exp(math.log(0.15) * rand(n, 3)) * present
        norm = bg_w + src_w.sum(dim=1)
        # A source below the detection limit cannot be labelled as present
        min_counts = (5.0 * total.sqrt()).clamp(min=150.0)
        src_counts = torch.maximum((total / norm)[:, None] * src_w, min_counts[:, None]) * present

        # Environmental background (unlabelled): continuum + K-40 + some U/Th + lead fluorescence
        # from shielding (so it is not confused with Am-241 / Cd-109)
        e_pos = e_axis.clamp(min=0.0)
        soft = torch.exp(-e_pos / u(n, 120.0, 450.0)[:, None])
        hard = torch.exp(-e_pos / u(n, 800.0, 2500.0)[:, None])
        bg = soft / soft.sum(1, keepdim=True) + u(n, 0.0, 0.10)[:, None] * hard / hard.sum(1, keepdim=True)
        hump = logu(n, 0.1, 3.0) * (rand(n) < 0.8)
        bg = bg + hump[:, None] * self._hump(n, e_axis)
        # Radon: almost always weak, but it can be clearly visible in 35% of the spectra
        radon = torch.where(rand(n) < 0.35, logu(n, 0.10, 0.60), u(n, 0.0, 0.10))
        bg_names = ["K-40", "Serie Ra-226", "Serie Th-232", "Pb fluorescence", RADON]
        bg_parts = torch.stack([u(n, 0.02, 0.15), u(n, 0.0, 0.15), u(n, 0.0, 0.15),
                                u(n, 0.01, 0.20) * (rand(n) < 0.5), radon], dim=1)
        self.last_bg = {"hump": hump, "radon": radon}   # for the benchmark diagnostics

        all_spec = torch.arange(n, device=self.device)
        s_spec, s_slot = torch.nonzero(present, as_tuple=True)
        b_spec = all_spec.repeat_interleave(len(bg_names))
        b_comp = torch.tensor([self.idx[k] for k in bg_names], device=self.device).repeat(n)
        shapes = self._components(
            torch.cat([s_spec, b_spec]), torch.cat([chosen[s_spec, s_slot], b_comp]), e_axis, resp)
        src_shapes, bg_shapes = shapes[:len(s_spec)], shapes[len(s_spec):]

        bg = bg.index_add(0, b_spec, bg_shapes * bg_parts.reshape(-1, 1))
        clean = (total * bg_w / norm)[:, None] * bg / bg.sum(1, keepdim=True)
        # Radiation from the source itself also scatters in the surroundings (in half of the cases)
        m = len(s_spec)
        src_hump = logu(m, 0.05, 1.0) * (rand(m) < 0.5) * self.is_hard[chosen[s_spec, s_slot]]
        src_shapes = src_shapes + src_hump[:, None] * self._hump(m, e_axis[s_spec])
        clean = clean.index_add(0, s_spec, src_shapes * src_counts[s_spec, s_slot][:, None])

        # Low-energy electronic threshold and the end of the device's scale (~2.8 MeV)
        clean = clean * torch.sigmoid((e_axis - u(n, 8.0, 40.0)[:, None]) / u(n, 2.0, 6.0)[:, None])
        e_end = torch.where(rand(n) < 0.7, u(n, 2700.0, 2950.0), torch.full_like(total, 1e9))
        clean = clean * (self.grid[None, :] <= e_end[:, None])

        return torch.poisson(clean, generator=self.gen), y, total

    def batch(self, n: int):
        counts, y, _ = self.counts(n)
        return preprocess_two_channels(counts), y


# ------------------------------------------------------------------
# 3. Lightweight 1D CNN architecture
# ------------------------------------------------------------------
class GammaCNN1D(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=11, padding=5),
            nn.BatchNorm1d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(24, 48, kernel_size=9, padding=4),
            nn.BatchNorm1d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(48, 96, kernel_size=7, padding=3),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(96, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(16),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ------------------------------------------------------------------
# 4. GPU-optimised training and .pt export
# ------------------------------------------------------------------
@torch.no_grad()
def predict(model, xs: torch.Tensor, batch: int = 2048) -> torch.Tensor:
    return torch.cat([torch.sigmoid(model(x.float())) for x in xs.split(batch)])


def f1_metrics(probs: torch.Tensor, y: torch.Tensor):
    """Micro precision, recall and F1 with a 0.5 threshold (the app's)."""
    pred = probs >= 0.5
    tp = float((pred & (y > 0.5)).sum())
    precision = tp / max(float(pred.sum()), 1.0)
    recall = tp / max(float((y > 0.5).sum()), 1.0)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-6)


def report_validation(probs: torch.Tensor, y: torch.Tensor, total: torch.Tensor):
    """Synthetic metrics by total counts and by class."""
    print("\nSynthetic validation by total counts:")
    for lo, hi in ((1e3, 1e4), (1e4, 1e5), (1e5, 1e6), (1e6, 1e8)):
        m = (total >= lo) & (total < hi)
        p, r, f1 = f1_metrics(probs[m], y[m])
        print(f"  {lo:.0e}-{hi:.0e}: n={int(m.sum())} Prec {p:.3f} Rec {r:.3f} F1 {f1:.3f}")
    print("Synthetic validation by class:")
    for i, label in enumerate(LABELS):
        p, r, f1 = f1_metrics(probs[:, i], y[:, i])
        print(f"  {label:32s} Prec {p:.3f} Rec {r:.3f} F1 {f1:.3f}")


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16
    steps = NUM_TRAIN_SAMPLES // BATCH_SIZE

    print(
        f"Training on: {device} | Spectra/epoch: {steps * BATCH_SIZE} | Val: {NUM_VAL_SAMPLES} | "
        f"Batch: {BATCH_SIZE} | Epochs: {EPOCHS} (patience {PATIENCE})"
    )
    print(f"Classes ({NUM_CLASSES}): {LABELS}")

    val_sim = SpectrumSimulator(device, VAL_SEED)
    chunks = [val_sim.counts(min(BATCH_SIZE, NUM_VAL_SAMPLES - i)) for i in range(0, NUM_VAL_SAMPLES, BATCH_SIZE)]
    val_x = torch.cat([preprocess_two_channels(c[0]) for c in chunks])
    val_y = torch.cat([c[1] for c in chunks])
    val_total = torch.cat([c[2] for c in chunks])
    del chunks

    sim = SpectrumSimulator(device, SEED)
    model = GammaCNN1D(NUM_CLASSES).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1, best_epoch, best_state = -1.0, 0, None
    first_epoch = 1
    if os.path.exists(CHECKPOINT):
        ck = torch.load(CHECKPOINT, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        sim.gen.set_state(ck["sim_rng"].cpu())
        best_f1, best_epoch, best_state = ck["best_f1"], ck["best_epoch"], ck["best_state"]
        first_epoch = ck["epoch"] + 1
        print(f"Resuming from {CHECKPOINT} (epoch {first_epoch})")
    t_start = time.perf_counter()

    for epoch in range(first_epoch, EPOCHS + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for _ in range(steps):
            x_batch, y_batch = sim.batch(BATCH_SIZE)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
                loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
        scheduler.step()

        model.eval()
        probs = predict(model, val_x)
        val_loss = float(F.binary_cross_entropy(probs, val_y))
        precision, recall, f1 = f1_metrics(probs, val_y)

        marker = ""
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = copy.deepcopy(model.state_dict())
            marker = " *"
        print(
            f"Epoch {epoch:02d}/{EPOCHS} ({time.perf_counter() - t_ep:.1f}s) | "
            f"Train Loss: {float(loss_sum) / steps:.4f} | Val Loss: {val_loss:.4f} | "
            f"Prec: {precision:.3f} | Rec: {recall:.3f} | F1: {f1:.3f}{marker}",
            flush=True,
        )
        torch.save({
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "sim_rng": sim.gen.get_state(),
            "best_f1": best_f1, "best_epoch": best_epoch, "best_state": best_state,
        }, CHECKPOINT + ".tmp")
        os.replace(CHECKPOINT + ".tmp", CHECKPOINT)
        if epoch - best_epoch >= PATIENCE:
            print(f"Early stopping: {PATIENCE} epochs without improvement")
            break

    total_time = time.perf_counter() - t_start
    print(f"Training finished in {total_time:.1f}s | Best F1: {best_f1:.3f} (epoch {best_epoch})")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    report_validation(predict(model, val_x), val_y, val_total)

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(LABELS, f, ensure_ascii=False, indent=2)

    model.cpu()
    torch.save(model.state_dict(), os.path.join(REPO, "training", "gamma_cnn.pt"))
    export(model.state_dict(), MODEL_PATH)
    if os.path.exists(CHECKPOINT):
        os.remove(CHECKPOINT)
    print("Saved: gamma_cnn.pt, gamma_cnn.npz and gamma_labels.json")


if __name__ == "__main__":
    train()
