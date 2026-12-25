"""
Join the output of the Geant4 runs (jobs.py) in training/physics.npz, the only file that the simulator needs.

    python training/physics/tables.py [folder with the .bin files]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jobs  # noqa: E402

BINS, E_MIN, E_MAX = 512, 12.0, 3100.0                # as in gnmc.cc
FIELD_CM2 = np.pi * 2.0 ** 2                          # area of the beam of the mode "det"
ELECTRON_BINS, ELECTRON_KEV = 120, 30.0
MATRICES = ("water", "glass", "fe", "pb")
DETECTORS = (("csi", 14), ("csi", 10), ("gagg", 10))  # Radiacode 110; 101, 102 and 103; 103G
WINDOWS = (1.0, 1.6, 2.4)


def edges():
    return np.linspace(E_MIN ** 0.5, E_MAX ** 0.5, BINS + 1) ** 2


def operator(path):
    """(probability of leaving without interacting, distribution of the rest) for each input bin."""
    raw = np.fromfile(path, "f4")
    return raw[:BINS], raw[BINS:].reshape(BINS, BINS)


def to_bins(fine, width):
    """Histogram with bins of `width` keV on the common axis. What falls outside is lost."""
    cumulative = np.concatenate([[0.0], np.cumsum(fine.astype(float))])
    return np.diff(np.interp(edges(), np.arange(len(fine) + 1) * width, cumulative))


def lines_to_bins(fine, width):
    """The same for narrow lines: each one goes whole to the bin of its energy."""
    k = np.searchsorted(edges(), (np.arange(len(fine)) + 0.5) * width, side="right") - 1
    ok = (k >= 0) & (k < BINS)
    return np.bincount(k[ok], fine[ok], BINS)


def main(folder):
    data = {"edges": edges()}
    detectors = []
    for name, side in DETECTORS:
        for way in ("iso", "front"):
            parts = [operator(os.path.join(folder, f"det_{name}{side}_{way}_{p}.bin")) for p in range(4)]
            full = np.mean([p[0] for p in parts], axis=0)
            # The efficiency of the peak changes slowly with the energy: smoothing takes the noise off
            kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
            high = np.arange(BINS) > 60   # below, the K edges and the escape are real steps
            smooth = np.convolve(np.pad(full, 6, mode="edge"), kernel / kernel.sum(), mode="valid")
            full = np.where(high, smooth, full)
            detectors.append((np.diag(full) + np.mean([p[1] for p in parts], axis=0)) * FIELD_CM2)
    data["detectors"] = np.array(detectors).reshape(len(DETECTORS), 2, BINS, BINS).astype(np.float32)

    names, photons, direct, scattered = [], [], [], []
    for job, args in jobs.jobs():
        if args[0] in ("sphere", "shell", "albedo"):
            u, s = operator(os.path.join(folder, job + ".bin"))
            names.append(job)
            photons.append(args[-1])
            direct.append(u)
            scattered.append(np.round(s * args[-1]).astype(np.uint16))   # counts: integers take much less space
    data["operators"], data["operator_photons"] = np.array(names), np.array(photons)
    data["direct"], data["scattered"] = np.array(direct, dtype=np.float32), np.array(scattered)

    photons, electrons = [], []
    for name in jobs.NUCLIDES:
        rows = []
        for matrix in MATRICES:
            raw = np.fromfile(os.path.join(folder, f"decay_{name}_{matrix}.bin"), "f4")
            gamma, xray, brems, electron = raw[:16000], raw[16000:32000], raw[32000:48000], raw[48000:]
            rows.append(lines_to_bins(gamma + xray, 0.25) + to_bins(brems, 0.25))
            if matrix == "glass":
                electrons.append(electron[:ELECTRON_BINS * 6].reshape(ELECTRON_BINS, 6).sum(1))  # 5 keV -> 30 keV
        photons.append(rows)
    data["nuclides"] = np.array(list(jobs.NUCLIDES))
    data["photons"] = np.array(photons, dtype=np.float32)
    data["electrons"] = np.array(electrons, dtype=np.float32)
    data["beta"] = np.array([[np.fromfile(os.path.join(folder, f"beta_{w}_{side}.bin"), "f4").reshape(ELECTRON_BINS, BINS)
                              for w in WINDOWS] for side in (14, 10)], dtype=np.float32)

    summing = []
    for side in (14, 10):
        for name in jobs.SUMMING:
            together, alone = np.fromfile(os.path.join(folder, f"close_{name}_{side}.bin"), "f4").reshape(2, BINS)
            summing.append((together - alone) / alone.sum())
    data["summing_nuclides"] = np.array(jobs.SUMMING)
    data["summing"] = np.array(summing, dtype=np.float32).reshape(2, len(jobs.SUMMING), BINS)

    # X-rays that an electron makes before it stops in a heavy sample, for each energy of the electron
    data["heavy"] = np.array(jobs.HEAVY)
    data["x_rays"] = np.array([np.fromfile(os.path.join(folder, f"xray_{m}.bin"), "f4").reshape(ELECTRON_BINS, BINS) for m in jobs.HEAVY])

    # Photons that come back from a wall: material, with the source on it or far, and seen from beside it or from far
    walls = [[np.fromfile(os.path.join(folder, f"wall_{m}_{t}_{way}.bin"), "f4").reshape(2, BINS, BINS) for way in ("iso", "normal")] for m, t in jobs.WALLS]
    data["walls"] = np.array([f"{m}_{t}" for m, t in jobs.WALLS])
    data["reflected"] = np.round(np.array(walls) * jobs.WALL_PHOTONS).clip(0, 65535).astype(np.uint16)
    data["wall_photons"] = np.array(jobs.WALL_PHOTONS)

    # Photons of the showers of cosmic rays, in the first of the two halves of the file
    showers = np.array([np.fromfile(os.path.join(folder, f"shower_{energy}.bin"), "f4")[:BINS] for energy in jobs.SHOWERS])
    data["showers"] = (showers / showers.sum(1, keepdims=True)).astype(np.float32)

    path = os.path.join(os.path.dirname(HERE), "physics.npz")
    np.savez_compressed(path, **data)
    for k, v in data.items():
        print(k, v.shape, v.dtype)
    print(path, round(os.path.getsize(path) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out"))
