"""
Sensitivity of a network with simulated spectra of one source: how often it names the source and something else.

    python bench/simulated.py network.npz [--minutes 10] [--detector 1] [--limits]

The spectra come from the simulator of the training, with other scenes. --limits uses mixtures at random, as in the
training, to choose the probability from which a class is named. Needs PyTorch.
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


def limits(predict, simulator, detector=None, n=65536, batch=2048):
    """What is right and wrong for each limit of the probability, and whether the probabilities mean what they say."""
    p, y, known, counts, excess = [], [], [], [], []
    for _ in range(n // batch):
        simulator.refresh(scenes=8)
        b = simulator.batch(batch, detector)
        p.append(predict(b))
        y.append(b.labels.cpu().numpy() > 0)
        known.append(b.factor.cpu().numpy() > 0)
        counts.append(b.counts.sum(1).cpu().numpy())
        excess.append(b.excess.cpu().numpy())
    p, y, known, counts, excess = (np.concatenate(a) for a in (p, y, known, counts, excess))
    empty, clear = ~y.any(1), excess * np.sqrt(counts / (1 + excess)) > 20   # the sources add more than 20 sigmas
    print("\nRight: names that are right. Found: sources that are named; clear: of those that add more than 20 sigmas.\n"
          "Wrong: spectra where something that is not there is named; the last three, when there is only background.")
    print("".join(f"{name:>10s}" for name in ("limit", "right", "found", "clear", "wrong", "no source", "known bg", "unknown bg")))
    for limit in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98):
        seen = p >= limit
        wrong, hit = (seen & ~y).any(1), seen & y
        print(f"{limit:10.2f}" + "".join(f"{100 * value:9.2f}%" for value in (
            hit.sum() / max(seen.sum(), 1), hit.sum() / y.sum(), hit[clear].sum() / y[clear].sum(), wrong.mean(),
            wrong[empty].mean(), wrong[empty & known].mean(), wrong[empty & ~known].mean())))
    steps = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0001])
    print("\nprobability given -> how often it is there")
    for lo, hi in zip(steps[:-1], steps[1:]):
        there = y[(p >= lo) & (p < hi)]
        print(f"{lo:.2f} to {min(hi, 1):.2f}: {there.mean() if len(there) else 0:.3f}  ({len(there):,d})")
    print("\nmost frequent mistakes from 0.5: named -> what there is")
    pairs = {}
    for row, k in zip(*np.nonzero((p >= 0.5) & ~y)):
        truth = " + ".join(np.array(predict.labels)[y[row]]) or "only background"
        pairs[predict.labels[k], truth] = pairs.get((predict.labels[k], truth), 0) + 1
    for (named, truth), times in sorted(pairs.items(), key=lambda i: -i[1])[:25]:
        print(f"  {times:5d}  {named} -> {truth}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("network")
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--detector", type=int, help="0: Radiacode 110; 1: 101, 102 and 103; 2: 103G. By default, 0, and with --limits all of them")
    p.add_argument("--spectra", type=int, default=128, help="of each class and excess")
    p.add_argument("--limits", action="store_true")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    simulator, predict = Simulator(device, 4242, scenes=8, backgrounds=48), Predictor(args.network, device)
    if args.limits:
        limits(predict, simulator, args.detector)
    else:
        show(table(predict, simulator, args.minutes, args.detector or 0, args.spectra))


if __name__ == "__main__":
    main()
