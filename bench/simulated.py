"""
Sensitivity of a network with simulated spectra of one source: how often it names the source and something else.

    python bench/simulated.py network.npz [--minutes 10] [--detector 0]

The spectra come from the simulator of the training, with other scenes. Needs PyTorch.
"""
import argparse
import os
import sys

import numpy as np
import torch

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [BENCH_DIR, os.path.dirname(BENCH_DIR), os.path.join(os.path.dirname(BENCH_DIR), "training")]
from network import Features, GammaNetwork  # noqa: E402
from simulator import LABELS, RA226, U238, Simulator  # noqa: E402

EXCESS = (0.03, 0.1, 0.3, 1.0, 3.0, 30.0)


class Predictor:
    """Probabilities [n, classes] of a Batch."""

    def __init__(self, path, device):
        self.model, self.features, self.device = GammaNetwork.load(path).to(device), Features().to(device), device
        self.labels = self.model.labels

    @torch.no_grad()
    def __call__(self, b):
        return torch.sigmoid(self.model(*self.features(b.energies, b.counts, b.background, b.factor))[0]).cpu().numpy()


def table(predict, simulator, minutes, detector=0, n=128, excess=EXCESS):
    """{(class, with background): [(named, something else named) for each excess]}. The class "" is just background."""
    out = {}
    column = {label: i for i, label in enumerate(predict.labels)}
    for label in ["", *LABELS]:
        same = {label} | ({RA226} if label == U238 else set())
        others = [i for name, i in column.items() if name not in same]
        for background in (False, True):
            cells = []
            for x in (excess if label else (0.0,)):
                p = predict(simulator.batch(n, detector, label, x, 60.0 * minutes, background))
                named = float((p[:, column[label]] >= 0.5).mean()) if label in column else float("nan")
                cells.append((named, float((p[:, others] >= 0.5).any(1).mean())))
            out[label, background] = cells
    return out


def show(result, excess=EXCESS):
    print(f"{'named / something else, %':34s}" + "".join(f"{f'+{x:.0%}':>12s}" for x in excess))
    for (label, background), cells in result.items():
        text = "".join(f"{'%3.0f /%3.0f' % (100 * a, 100 * b):>12s}" for a, b in cells)
        print(f"{(label or 'only background')[:28] + (' +bg' if background else ''):34s}{text}")
    for background in (False, True):
        rows = np.array([cells for (label, b), cells in result.items() if label and b == background])
        print(f"{'mean' + (' +bg' if background else ''):34s}" + "".join(
            f"{'%3.0f /%3.0f' % (100 * np.nanmean(rows[:, i, 0]), 100 * rows[:, i, 1].mean()):>12s}" for i in range(rows.shape[1])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("network")
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--detector", type=int, default=0, help="0: Radiacode 110; 1: 101, 102 and 103; 2: 103G")
    p.add_argument("--spectra", type=int, default=128, help="of each class and excess")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    simulator = Simulator(device, 4242, scenes=8, backgrounds=48)
    show(table(Predictor(args.network, device), simulator, args.minutes, args.detector, args.spectra))


if __name__ == "__main__":
    main()
