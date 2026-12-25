"""
Write gammanet/model/shields.npz: photons of each source and how much of their dose gets through each material.

    training/physics/build/shield <material> 200000 7 training/physics/out/shield_<material>.json   (for each of MATERIALS;
    80000 photons are enough, and 30000 for AIR, which takes longer)
    python training/shield_tables.py

The first ones are the runs of Geant4 (training/physics/shield.cc); the photons of each decay are those of physics.npz.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gammanet.paths import SHIELDS_PATH  # noqa: E402

MATERIALS = {"Lead": "Pb", "Tungsten": "W", "Steel": "Fe", "Copper": "Cu", "Aluminium": "Al", "Concrete": "CONCRETE",
             "Glass": "GLASS_PLATE", "Acrylic": "PLEXIGLASS", "Water": "WATER", "Air": "AIR"}
FIRST_KEV = 20.0     # the capsule of any source stops the ones below
DEPTHS = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10])   # mean free paths
URANIUM_235 = 0.046  # activity of U-235 for each Bq of U-238 in nature
ACTINIUM = ("U-235", "Th-231", "Pa-231", "Th-227", "Ra-223", "Rn-219", "Pb-211", "Bi-211")
RADIUM = {"Ra-226": 1, "Pb-214": 1, "Bi-214": 1, "Pb-210": 1, "Bi-210": 1}
SERIES = {   # activity of each member for each Bq of the first
    "Serie Ra-226": RADIUM,
    "Serie U-238": {"U-238": 1, "Th-234": 1, "U-234": 1, "Th-230": 1, **RADIUM, **dict.fromkeys(ACTINIUM, URANIUM_235), "Tl-207": URANIUM_235},
    "Serie Th-232": {"Ac-228": 1, "Th-228": 1, "Ra-224": 1, "Pb-212": 1, "Bi-212": 1, "Tl-208": 0.3594},
    "Uranio purificado (sin Ra)": {"U-238": 1, "Th-234": 1, "U-234": 1, "U-235": URANIUM_235, "Th-231": URANIUM_235},
    "Ru-106": {"Ru-106": 1, "Rh-106": 1}, "Ce-144": {"Ce-144": 1, "Pr-144": 1},
}
SINGLE = ("Cs-137", "Co-60", "Am-241", "Ba-133", "Na-22", "Co-57", "Eu-152", "Eu-154", "Ir-192", "Se-75", "Cd-109", "Mn-54", "Zn-65",
          "Cs-134", "I-131", "I-132", "Te-132", "Ba-140", "La-140", "Zr-95", "Nb-95", "Ru-103", "Ce-141", "Sb-125", "Xe-133",
          "Tc-99m", "Mo-99", "I-123", "In-111", "Ga-67", "Tl-201", "Lu-177", "Sm-153", "F-18", "K-40", "Lu-176", "Be-7",
          "Ra-226", "Pb-214", "Bi-214", "Pb-210", "Ac-228", "Pb-212", "Bi-212", "Tl-208", "U-235", "Pu-239")


def smooth(points):
    """ln B at DEPTHS. Deep down few photons get through, so a smooth curve goes through the points, each with its error."""
    x, b, error = np.array(points, float).T
    use = (b > 1) & (error < 0.5 * (b - 1))
    x, extra, relative = x[use], np.log(b[use] - 1), np.hypot(error[use] / (b[use] - 1), 0.003)
    terms = lambda v: np.array([np.ones_like(v), np.log(v), v, v ** 1.5]).T[:, :max(2, min(4, len(x) - 1))]
    fit = np.linalg.lstsq(terms(x) / relative[:, None], extra / relative, rcond=None)[0]
    off = np.abs(terms(x) @ fit - extra) / relative
    return np.concatenate([[0.0], np.log1p(np.exp(terms(DEPTHS[1:]) @ fit))]), off.max()


def main():
    physics = np.load(os.path.join(HERE, "physics.npz"))
    edges, nuclides = physics["edges"], list(physics["nuclides"])
    energies = (edges[1:] + edges[:-1]) / 2
    emitted = physics["photons"][:, 0]    # with the bremsstrahlung of the electrons in something light
    sources = {**{name: {name: 1} for name in SINGLE}, **SERIES}
    photons = np.array([sum(share * emitted[nuclides.index(name)] for name, share in parts.items()) for parts in sources.values()])
    keep = energies >= FIRST_KEV
    density, attenuation, buildup = [], [], []
    for material in MATERIALS.values():
        with open(os.path.join(HERE, "physics", "out", f"shield_{material}.json")) as f:
            run = json.load(f)
        density.append(run["density"])
        mu = np.array(run["mu"]).T
        attenuation.append(np.exp(np.interp(np.log(energies[keep]), np.log(mu[0]), np.log(mu[1]))))
        runs = sorted(run["runs"], key=lambda r: r["energy"])
        curves, off = zip(*(smooth(r["buildup"]) for r in runs))
        at = np.log([r["energy"] for r in runs])
        buildup.append([np.interp(np.log(energies[keep]), at, column) for column in np.array(curves).T])
        print(material, "worst point:", round(max(off), 1), "errors from its curve")
    np.savez_compressed(
        SHIELDS_PATH, energies=energies[keep].astype(np.float32), sources=np.array(list(sources)), photons=photons[:, keep].astype(np.float32),
        materials=np.array(list(MATERIALS)), density=np.array(density, np.float32), attenuation=np.array(attenuation, np.float32),
        depths=DEPTHS.astype(np.float32), buildup=np.array(buildup, np.float32))
    print(SHIELDS_PATH, os.path.getsize(SHIELDS_PATH), "bytes")


if __name__ == "__main__":
    main()
