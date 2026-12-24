"""
Compare the networks with real spectra: hits and false names for each spectrum and number of counts.

    python bench/networks.py [network.npz ...]     without files, the network of the app

A source counts as found from a probability of 50%, as in the app. "Wrong" is any class from 50% that is not in the
sample; potassium and the natural series can also be in the room, so they are only wrong if there is a background to
compare with. The spectra are thinned at random to have fewer counts.
"""
import argparse
import os
import sys

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [BENCH_DIR, os.path.dirname(BENCH_DIR)]
import public_spectra  # noqa: E402

from gammanet.network import Network  # noqa: E402
from gammanet.spectra import read_spectra  # noqa: E402

RA, U = public_spectra.RA, public_spectra.U
NATURAL = {"K-40", "Serie Th-232", RA, U}
COUNTS = (1000, 3000, 10000, 30000, 100000)


def own_cases():
    """Our own spectra, which are not in the repository: (name, spectrum, truths, acceptable, background)."""
    folder = os.path.join(BENCH_DIR, "data")
    files = {"Thorium rod": ("Thorium-232.xml", ("Serie Th-232",)), "Radium": ("Radium-226.xml", ({RA, U},)),
             "Uranium glass": ("Uranio.xml", (public_spectra.PURIFIED,)), "Background": ("Fondo.xml", ())}
    background = os.path.join(folder, "Fondo.xml")
    if not os.path.exists(background):
        return []
    read = lambda name: read_spectra(os.path.join(folder, name))[0]
    b, out = read("Fondo.xml"), []
    for name, (file, truth) in files.items():
        if os.path.exists(os.path.join(folder, file)):
            s = read(file)
            out.append((name, (s.energies, s.counts, s.live_time_s), truth, (),
                        None if file == "Fondo.xml" else (b.energies, b.counts, b.live_time_s)))
    return out


def cases():
    out = own_cases()
    for c in public_spectra.CASES:
        if os.path.exists(os.path.join(public_spectra.FOLDER, c.path)):
            out.append((c.name, public_spectra.load(c.path), c.truth, c.acceptable, public_spectra.background_of(c)))
    return out


def score(probabilities, truth, acceptable, compared):
    """(right, wrong classes) of one answer."""
    truth = [t if isinstance(t, set) else {t} for t in truth]
    seen = {label for label, p in probabilities.items() if p >= 0.5}
    allowed = set().union(*truth, acceptable, () if compared else NATURAL)
    return all(seen & t for t in truth), sorted(seen - allowed)


def table(predict, repetitions=20, seed=0, counts=COUNTS):
    """rows: (name, compared, {counts: (fraction right, fraction wrong)}, wrong classes)."""
    rows = []
    for name, (energies, spectrum, seconds), truth, acceptable, background in cases():
        for compared in ((False, True) if background is not None else (False,)):
            rng, cells, mistakes = np.random.default_rng(seed), {}, {}
            for total in counts:
                share = min(1.0, total / spectrum.sum())
                if share == 1.0 and total != counts[-1] and spectrum.sum() < total:
                    continue
                right = wrong = 0
                for _ in range(repetitions):
                    sample = rng.binomial(spectrum.astype(np.int64), share)
                    b, factor = (background[1], seconds * share / background[2]) if compared else (None, 0.0)
                    hit, names = score(predict(energies, sample, b, factor), truth, acceptable, compared)
                    right += hit
                    wrong += bool(names)
                    for n in names:
                        mistakes[n] = mistakes.get(n, 0) + 1
                cells[total] = (right / repetitions, wrong / repetitions)
            rows.append((name, compared, cells, mistakes))
    return rows


def show(title, rows):
    print(f"\n{title}\n{'':24s}" + "".join(f"{n:>14,d}" for n in COUNTS) + "   (right/wrong, %)")
    for name, compared, cells, mistakes in rows:
        line = "".join(f"{'%3.0f /%3.0f' % (100 * cells[n][0], 100 * cells[n][1]) if n in cells else '':>14s}" for n in COUNTS)
        print(f"{name + (' +bg' if compared else ''):24s}{line}   " + ", ".join(f"{k} {v}" for k, v in sorted(mistakes.items(), key=lambda i: -i[1])[:3]))
    cells = [c for row in rows for c in row[2].values()]
    print(f"{'mean':24s}right {100 * np.mean([c[0] for c in cells]):.1f}%  wrong {100 * np.mean([c[1] for c in cells]):.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("networks", nargs="*")
    p.add_argument("--repetitions", type=int, default=20)
    args = p.parse_args()
    for path in args.networks:
        network = Network(path)
        show(path, table(lambda *a: dict(zip(network.labels, network(*a)[0])), args.repetitions))


if __name__ == "__main__":
    main()
