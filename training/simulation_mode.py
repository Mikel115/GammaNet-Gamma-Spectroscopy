"""
Write gammanet/model/simulation.npz, the spectrum of the simulation mode of the app: Cs-137 and a potassium salt near a
Radiacode 110, over a natural background, in counts per second in each channel.

    python training/simulation_mode.py
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gammanet.paths import SIMULATION_PATH  # noqa: E402
from simulator import CHANNELS, Simulator  # noqa: E402

SOURCES = {"Cs-137": 400.0, "K-40": 350.0}   # counts per second; the background gives another 500
BACKGROUND = 500.0


def main():
    simulator = Simulator("cpu", 1, scenes=8, backgrounds=16)
    channel = torch.arange(CHANNELS + 1, dtype=torch.float32)[None] - 0.5
    energies = -6.0 + 2.42 * channel + 3.5e-4 * channel ** 2   # what a real device gives, more or less

    def seen(spectra):
        """Mean of some scenes, as the device sees it."""
        spectrum = (spectra / spectra.sum(1, keepdim=True)).mean(0, keepdim=True)
        resolution = torch.tensor([10 * 3 + 1])   # 8.4% at 662 keV
        return simulator._channels(spectrum, resolution, energies, torch.tensor([18.0]), torch.tensor([3.0]))[0].numpy()

    parts = simulator.bg_pool[0, :, 0] * torch.tensor([400.0, 40.0, 35.0, 0.0, 0.0])[None, :, None]
    background = seen(parts.sum(1))
    out = {"energies": ((energies[0, 1:] + energies[0, :-1]) / 2).numpy(), "background": BACKGROUND * background / background.sum()}
    for name, rate in SOURCES.items():
        labels = torch.full((64,), simulator.index[name])
        shape = seen(simulator._compose(torch.zeros(64, dtype=torch.long), labels, simulator._kinds(labels)))
        out[name] = rate * shape / shape.sum()
    np.savez_compressed(SIMULATION_PATH, **{k: v.astype(np.float32) for k, v in out.items()})
    print(SIMULATION_PATH, os.path.getsize(SIMULATION_PATH), "bytes")


if __name__ == "__main__":
    main()
