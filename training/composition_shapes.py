"""
Write gammanet/model/shapes.npz: what each source leaves in each crystal, for the composition of a spectrum.

    python training/composition_shapes.py

The simulator makes many scenes of each class: materials, thicknesses, shields, surroundings. Only the ones that cannot
be made by adding up the others are kept. The shapes are before the resolution and the calibration of the device, which
gammanet/composition.py applies. Real spectra are not used.
"""
import os
import sys

import numpy as np
import torch
from scipy.optimize import nnls

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gammanet.paths import SHAPES_PATH  # noqa: E402
from simulator import DETECTORS, LABELS, UNKNOWN, Simulator  # noqa: E402

SCENES = 160      # simulated for each class
KEPT = 14         # at most, of them
ENOUGH = 0.01     # relative error with which the kept ones make up the others


def choose(shapes, smeared):
    """Greedy: each time, the scene that the chosen ones explain worst."""
    weight = 1.0 / np.sqrt(smeared.mean(0) + 1e-3 * smeared.mean())
    rows = smeared * weight
    chosen = [int(np.argmin(((rows - rows.mean(0)) ** 2).sum(1)))]
    while len(chosen) < KEPT:
        error = np.array([nnls(rows[chosen].T, row)[1] / np.linalg.norm(row) for row in rows])
        if error.max() < ENOUGH:
            break
        chosen.append(int(error.argmax()))
    return shapes[chosen]


def main():
    torch.manual_seed(11)
    simulator = Simulator("cpu", 11, scenes=20, backgrounds=1)
    smearing = simulator.smearing[10 * 3 + 1].numpy()   # 8.4% at 662 keV
    out = {"edges": simulator.edges.numpy().astype(np.float32)}
    names, crystals, parts = [], [], []
    for detector in range(DETECTORS):
        for label in LABELS:
            if label == UNKNOWN:
                continue
            index = torch.full((SCENES,), simulator.index[label])
            shapes = simulator._compose(torch.full((SCENES,), detector), index).numpy()
            kept = choose(shapes, shapes @ smearing)
            names += [label] * len(kept)
            crystals += [detector] * len(kept)
            parts.append(kept)
            print(detector, label, len(kept), flush=True)
    shapes = np.concatenate(parts)
    scale = shapes.max(1, keepdims=True)
    out |= {"label": np.array(names), "crystal": np.array(crystals, np.uint8), "shapes": (shapes / scale).astype(np.float16)}
    np.savez_compressed(SHAPES_PATH, **out)
    print(SHAPES_PATH, shapes.shape, os.path.getsize(SHAPES_PATH), "bytes")


if __name__ == "__main__":
    main()
