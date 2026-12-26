"""
Check of the refined peaks (gammanet/sharpen.py) with simulated spectra, for which the true lines are known.

    python bench/refined_peaks.py [spectra of each kind]

1. Scenes of every source of gammanet/model/shapes.npz, each with its own resolution: how many lines are false, and how
   many true ones are found. With the resolution measured, and with the usual one of the model.
2. Pairs of lines at several distances: how often both are found, and how often a single one is taken for two.
3. The errors that are given: how far the lines are from the truth, in times their error.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gammanet.composition import Shapes  # noqa: E402
from gammanet.network import edges_of  # noqa: E402
from gammanet.paths import SHAPES_PATH, TAILS_PATH  # noqa: E402
from gammanet.resolution import MIN_ERROR, USUAL, USUAL_ERROR  # noqa: E402
from gammanet.sharpen import Resolution, Tails, sharpen  # noqa: E402

SHAPES, TAILS = Shapes(SHAPES_PATH), Tails(TAILS_PATH)
ENERGIES = 5.8 + 2.3735 * np.arange(1020) + 3.4e-4 * np.arange(1020) ** 2
COUNTS = (3e3, 3e4, 3e5, 3e6)
MEASURED_ERROR = 0.02
LINES_FROM = 60.0      # keV: below, what there is depends on the threshold of each detector


def blur(resolution):
    sigma = resolution.fwhm(SHAPES.centres) / 2.35482
    return np.diff(ndtr((edges_of(ENERGIES)[None] - SHAPES.centres[:, None]) / sigma[:, None]), axis=1)


def detector(rng, crystal, measured):
    """(true resolution, the one that the app would use)."""
    true = Resolution(USUAL[crystal] * np.exp(rng.normal(0, USUAL_ERROR)), rng.normal(0, 0.04))
    if not measured:
        return true, Resolution(USUAL[crystal], 0.0, USUAL_ERROR)
    return true, Resolution(true.percent * np.exp(rng.normal(0, MEASURED_ERROR)), true.slope + rng.normal(0, 0.02), max(MEASURED_ERROR, MIN_ERROR), 0.02)


def scene(job):
    label, measured, total, seed = job
    rng = np.random.default_rng([seed, sum(map(ord, label)), int(total)])
    crystal = seed % 3
    row = SHAPES.shapes[rng.choice(np.flatnonzero((SHAPES.names == label) & (SHAPES.crystals == crystal)))]
    true, used = detector(rng, crystal, measured)
    seen = row @ blur(true)
    scale = total / seen[ENERGIES > 50].sum()
    found = sharpen(TAILS, ENERGIES, rng.poisson(seen * scale).astype(float), used, crystal)
    sharp = np.maximum(row - median_filter(row, 11), 0.0) * scale     # the lines, before the blur of the detector
    lines = [line for line in (found.lines if found else []) if line.energy > LINES_FROM]
    false = 0
    for line in lines:
        near = np.abs(SHAPES.centres - line.energy) < 0.5 * line.fwhm
        false += sharp[near].sum() < 0.3 * line.area
    # Those that should be seen: alone, and 8 times above the noise of what there is under them
    clear = seen_ones = 0
    for i in np.flatnonzero((sharp > 0) & (SHAPES.centres > LINES_FROM)):
        energy, width = SHAPES.centres[i], float(true.fwhm(SHAPES.centres[i]))
        if sharp[np.abs(SHAPES.centres - energy) < 1.5 * width].sum() > 1.15 * sharp[max(i - 1, 0):i + 2].sum() or sharp[i] < sharp[max(i - 1, 0):i + 2].max():
            continue
        under = (seen * scale)[np.abs(ENERGIES - energy) < 0.6 * width].sum()
        if sharp[i] > 8 * np.sqrt(under) and sharp[i] > 0.15 * under:
            clear += 1
            seen_ones += any(abs(line.energy - energy) < 0.4 * width for line in lines)
    return measured, total, len(lines), false, clear, seen_ones


def pair(job):
    """Two lines over the continuum of a real-like scene without lines of its own nearby: the Compton of K-40."""
    distance, ratio, area, measured, seed = job
    rng = np.random.default_rng([seed, int(100 * distance), int(area), 7])
    crystal = seed % 3
    row = SHAPES.shapes[rng.choice(np.flatnonzero((SHAPES.names == "K-40") & (SHAPES.crystals == crystal)))]
    true, used = detector(rng, crystal, measured)
    matrix = blur(true)
    middle = rng.uniform(500, 1000)
    width = float(true.fwhm(middle))
    places = [middle] if distance == 0 else [middle - distance * width / 2, middle + distance * width / 2]
    areas = [area] if distance == 0 else [area, area * ratio]
    under = row @ matrix
    under *= 1.5 * area / under[np.abs(ENERGIES - middle) < 0.6 * width].sum()     # signal to noise as in a thorium source
    sigma = true.fwhm(np.array(places)) / 2.35482
    z = (edges_of(ENERGIES)[:, None] - places) / sigma
    seen = under + np.diff(ndtr(z), axis=0) @ areas
    for place, a in zip(places, areas):       # and what they leave out of the peak
        i = int(np.argmin(np.abs(TAILS.centres - place)))
        s = true.fwhm(TAILS.centres) / 2.35482
        seen = seen + a * TAILS.tails[crystal][i] @ np.diff(ndtr((edges_of(ENERGIES)[None] - TAILS.centres[:, None]) / s[:, None]), axis=1)
    found = sharpen(TAILS, ENERGIES, rng.poisson(seen).astype(float), used, crystal)
    lines = [line for line in found.lines if abs(line.energy - middle) < 1.2 * width]
    good = len(lines) == len(places) and all(abs(line.energy - p) < 0.35 * width for line, p in zip(lines, places))
    pulls = [((line.energy - p) / line.energy_error, (line.area - a) / line.area_error) for line, p, a in zip(lines, places, areas)] if good else []
    return distance, area, measured, good, len(lines) > len(places), pulls


def main(n):
    labels = sorted(set(SHAPES.names.tolist()))
    jobs = [(label, measured, total, seed) for label in labels for measured in (True, False) for total in COUNTS for seed in range(n)]
    pairs = [(d, 0.6, a, m, s) for d in (0.0, 0.6, 0.75, 0.9, 1.05, 1.2) for a in (300, 3000, 30000) for m in (True, False) for s in range(6 * n)]
    with Pool(max(1, (os.cpu_count() or 4) - 4)) as pool:
        scenes = np.array(pool.map(scene, jobs, chunksize=16), float)
        results = pool.map(pair, pairs, chunksize=16)
    print("| Resolution | Counts | Lines per spectrum | False lines per spectrum | Spectra with a false one | Clear lines found |\n|---|---|---|---|---|---|")
    for measured in (1, 0):
        for total in COUNTS:
            r = scenes[(scenes[:, 0] == measured) & (scenes[:, 1] == total)]
            print(f"| {'measured' if measured else 'usual'} | {total:.0e} | {r[:, 2].mean():.2f} | {r[:, 3].mean():.3f} | "
                  f"{100 * (r[:, 3] > 0).mean():.0f}% | {int(r[:, 5].sum())} of {int(r[:, 4].sum())} |")
    print("\n| Resolution | Counts of the first | " + " | ".join(f"{d} widths" if d else "one line, right" for d in (0.0, 0.6, 0.75, 0.9, 1.05, 1.2))
          + " | one taken for two |\n" + "|---" * 9 + "|")
    for measured in (True, False):
        for area in (300, 3000, 30000):
            r = [x for x in results if x[1] == area and x[2] == measured]
            share = [100 * np.mean([x[3] for x in r if x[0] == d]) for d in (0.0, 0.6, 0.75, 0.9, 1.05, 1.2)]
            print(f"| {'measured' if measured else 'usual'} | {area} | " + " | ".join(f"{s:.0f}%" for s in share)
                  + f" | {100 * np.mean([x[4] for x in r if x[0] == 0]):.0f}% |")
    for area in (300, 3000, 30000):
        pulls = np.array([p for x in results if x[1] == area for p in x[5]])
        print("\n%d counts. Within one error of the truth (68%% is right): energy %.0f%%, counts %.0f%%; within two (95%%): %.0f%%, %.0f%%" % (
            area, *(100 * (np.abs(pulls) < 1).mean(0)), *(100 * (np.abs(pulls) < 2).mean(0))))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
