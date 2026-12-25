"""
Write gammanet/model/ratios.npz: two groups of nuclides of the same element or series, each one apart, in the same samples.

    python training/ratio_shapes.py

Both groups of a scene go through the same sample, shield and surroundings, so their ratio in a spectrum is that of
their activities (gammanet/ratios.py). It takes seconds, on the CPU.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from gammanet.paths import RATIOS_PATH  # noqa: E402
from simulator import DETECTORS, KINDS, Simulator  # noqa: E402

SCENES = 60
# Per Bq of the first nuclide of each group, and how likely each kind of sample is
GROUPS = {
    "thorium": ({"Ac-228": 1}, {"Th-228": 1, "Ra-224": 1, "Pb-212": 1, "Bi-212": 1, "Tl-208": 0.3594},
                {"w": 3, "glass": 2, "rock": 3, "soil": 1, "point": 3, "ore": 0.7}),
    "uranium": ({"U-238": 1, "Th-234": 1, "U-234": 1}, {"U-235": 1, "Th-231": 1},
                {"glass": 5, "point": 3, "glaze": 4, "uo2": 3, "ore": 1, "rock": 1}),
}


def main():
    torch.manual_seed(5)
    simulator = Simulator("cpu", 5, scenes=1, backgrounds=1)
    out = {"edges": simulator.edges.numpy().astype(np.float32)}
    for name, (first, second, kinds) in GROUPS.items():
        for detector in range(DETECTORS):
            rows = []
            for kind, weight in kinds.items():
                scenes = simulator._source_scenes(detector, KINDS.index(kind), max(4, round(SCENES * weight / sum(kinds.values()))))
                rows.append(torch.stack([sum(a * scenes[:, simulator.nuclides[n]] for n, a in group.items()) for group in (first, second)], 1))
            rows = torch.cat(rows).numpy()   # scene, group, bin
            out[f"{name}_{detector}"] = (rows / rows.max((1, 2), keepdims=True)).astype(np.float16)
    np.savez_compressed(RATIOS_PATH, **out)
    print(RATIOS_PATH, os.path.getsize(RATIOS_PATH), "bytes")


if __name__ == "__main__":
    main()
