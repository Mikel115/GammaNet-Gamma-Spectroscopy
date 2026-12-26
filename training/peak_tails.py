"""
Write gammanet/model/tails.npz: what each gamma line leaves in each crystal besides its peak, for the refined peaks.

    python training/peak_tails.py

It comes from the Geant4 response of the crystals (training/physics.npz), with the photons arriving half from any
direction and half from the front. The tails are before the resolution of the device, which gammanet/sharpen.py applies,
and per count of the peak. Real spectra are not used.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gammanet.paths import TAILS_PATH  # noqa: E402

GROUP = 2   # bins of the simulation in each one of the file


def main():
    with np.load(os.path.join(HERE, "physics.npz")) as data:
        edges, response = data["edges"], data["detectors"].astype(float).mean(1)
    bins = len(edges) - 1
    peak = np.diagonal(response, axis1=1, axis2=2)
    tails = response.copy()
    tails[:, np.arange(bins), np.arange(bins)] = 0.0
    shape = (len(tails), bins // GROUP, GROUP)
    # Several energies together, and the sum of the counts in several bins
    tails = tails.reshape(shape + (bins,)).mean(2).reshape(shape[:2] + shape[1:]).sum(3)
    peak = peak.reshape(shape).mean(2)
    # The last energies lack part of their peak: they would not fit in the axis
    ratio = tails / np.maximum(peak, 1e-9)[:, :, None]
    np.savez_compressed(TAILS_PATH, edges=edges[::GROUP].astype(np.float32), tails=ratio.astype(np.float16),
                        efficiency=peak.astype(np.float32))
    print(TAILS_PATH, ratio.shape, os.path.getsize(TAILS_PATH), "bytes")
    for energy in (100, 662, 1461, 2614):
        i = np.searchsorted(edges[::GROUP], energy) - 1
        print(energy, "keV, counts out of the peak for each one in it:", ratio[:, i].sum(1).round(2))


if __name__ == "__main__":
    main()
