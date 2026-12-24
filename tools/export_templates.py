"""
Write gammanet/model/templates.npz, the shapes that gammanet/spectrum_fit.py fits, from the training simulator.
Run it again if the simulator or the classes change. Real spectra are not used.

    python tools/export_templates.py
"""
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "training")]
from gammanet.background import fwhm_kev  # noqa: E402
from gammanet.paths import TEMPLATES_PATH  # noqa: E402
from gammanet.spectrum_fit import CONTINUUM, to_bins  # noqa: E402
from train_cnn_gpu_chains_3 import E_MAX, LABELS, SpectrumSimulator  # noqa: E402

VARIANTS = 80               # detectors and surroundings simulated for each class
SEED = 7
FIRST_KEV, LAST_KEV = 45.0, 2750.0
BIN_WIDTH = 0.35            # of the width of a peak at that energy


def bin_edges():
    edges = [FIRST_KEV]
    while edges[-1] < LAST_KEV:
        edges.append(edges[-1] + max(6.0, BIN_WIDTH * float(fwhm_kev(edges[-1]))))
    return np.array(edges)


def main():
    sim = SpectrumSimulator("cpu", SEED)
    n, u, logu = VARIANTS, sim._u, sim._logu
    pos = sim.grid[None, :] / E_MAX
    # Narrower than in the training, because the background was measured with the same detector and calibration
    e_axis = sim.grid[None, :] * u(n, 0.988, 1.012)[:, None] + u(n, -5.0, 5.0)[:, None]
    e_axis = e_axis + u(n, -15.0, 15.0)[:, None] * 4.0 * pos * (1.0 - pos)
    resp = {
        "fwhm_pct": u(n, 7.5, 9.5), "eff_exp": u(n, 1.3, 2.0), "compton": logu(n, 0.15, 0.70),
        "compton_pow": u(n, 0.6, 1.1), "backscatter": u(n, 0.1, 0.8), "scatter": logu(n, 0.03, 0.60),
        "scatter_tau": u(n, 80.0, 260.0), "escape": u(n, 0.1, 0.9), "absorb": u(n, 0.0, 1.2),
    }
    shapes = []
    for k in range(len(LABELS)):
        shape = sim._components(torch.arange(n), torch.full((n,), k), e_axis, resp)
        hump = logu(n, 0.05, 1.0) * (sim._rand(n) < 0.5) * sim.is_hard[k]
        shapes.append(shape + hump[:, None] * sim._hump(n, e_axis))
    # Shapes without lines. Scattered radiation and bremsstrahlung:
    e = e_axis.clamp(min=0.0)
    slope = torch.exp(-e / logu(n, 40.0, 600.0)[:, None])
    slope = slope / slope.sum(1, keepdim=True)
    shapes.append(slope + (logu(n, 0.1, 3.0) * (sim._rand(n) < 0.5))[:, None] * sim._hump(n, e_axis))
    # and betas that enter the detector, from almost flat to concentrated at low energy, plus that bremsstrahlung
    beta = (1.0 - e / logu(n, 500.0, 3000.0)[:, None]).clamp(min=0.0) ** u(n, 1.0, 4.0)[:, None]
    shapes.append(beta / beta.sum(1, keepdim=True) + logu(n, 0.05, 3.0)[:, None] * slope)

    edges, grid = bin_edges(), sim.grid.numpy()
    binned = np.array([[to_bins(grid, variant, edges) for variant in shape.numpy()] for shape in shapes])
    binned /= binned.max(axis=2, keepdims=True)
    np.savez_compressed(TEMPLATES_PATH, edges=edges, labels=np.array(LABELS + [CONTINUUM, CONTINUUM]), templates=binned.astype(np.float16))
    print(f"{TEMPLATES_PATH}: {binned.shape}, {os.path.getsize(TEMPLATES_PATH) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
