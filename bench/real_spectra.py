"""
Real spectra: what the app says of each one, whole and with fewer counts.

    python bench/real_spectra.py                          the app; writes bench/results/real_spectra.md
    python bench/real_spectra.py network.npz ... [--unseen] [--limit 0.5] [--weak] [--detail]     only networks

"Wrong" is any class that is named and is not in the sample; potassium and the natural series can also be in the room, so
they are only wrong if there is a background to compare with. The spectra are thinned at random to have fewer counts.
With networks, a source counts as found from the probability in --limit, and the last lines compare several limits.
--unseen uses the spectra that were kept apart until the network was finished (see public_spectra.py), --weak adds
mixtures of our own spectra with their background, as in weak_sources.py, and --detail, what is said of each spectrum.
"""
import argparse
import functools
import multiprocessing
import os
import sys

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [BENCH_DIR, os.path.dirname(BENCH_DIR)]
import public_spectra  # noqa: E402

from gammanet.network import Network  # noqa: E402
from gammanet.spectra import read_spectra  # noqa: E402

RA, U, BETA, NATURAL = public_spectra.RA, public_spectra.U, public_spectra.BETA, public_spectra.NATURAL
COUNTS = (1000, 3000, 10000, 30000, 100000)
LIMITS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)


def own_cases():
    """Our own spectra, which are not in the repository: (name, spectrum, truths, acceptable, background)."""
    folder = os.path.join(BENCH_DIR, "data")
    files = {"Thorium rod": ("Thorium-232.xml", ("Serie Th-232",)), "Radium": ("Radium-226.xml", ({RA, U},)),
             "Uranium glass": ("Uranio.xml", (public_spectra.PURIFIED,)), "Background": ("Fondo.xml", ()),
             "Uranium glass, 2": ("GammaNet_2026-12-22_13-39-34.xml", (public_spectra.PURIFIED,)),
             "Sr-90": ("GammaNet_2026-12-22_14-51-44.xml", (BETA,)),
             "Sr-90, 1 cm of plastic": ("GammaNet_2026-12-22_15-22-34.xml", (BETA,))}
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


def cases(unseen=False):
    out = [] if unseen else own_cases()
    for c in public_spectra.UNSEEN if unseen else public_spectra.CASES + public_spectra.SECOND:
        if os.path.exists(os.path.join(public_spectra.FOLDER, c.path)):
            out.append((c.name, public_spectra.load(c.path), c.truth, c.acceptable, public_spectra.background_of(c)))
    return out


def score(probabilities, truth, acceptable, compared, limit=0.5):
    """(right, wrong classes) of one answer."""
    truth = [t if isinstance(t, set) else {t} for t in truth]
    seen = {label for label, p in probabilities.items() if p >= limit}
    allowed = set().union(*truth, acceptable, () if compared else NATURAL)
    return all(seen & t for t in truth), sorted(seen - allowed)


def measure_case(case, predict, repetitions=20, seed=0, counts=COUNTS):
    """(name, compared, truth, acceptable, {counts: [probabilities of each thinned spectrum]}), without and with the background."""
    name, (energies, spectrum, seconds), truth, acceptable, background = case
    out = []
    for compared in ((False, True) if background is not None else (False,)):
        rng, answers = np.random.default_rng(seed), {}
        for total in counts:
            share = min(1.0, total / spectrum.sum())
            if share == 1.0 and total != counts[-1] and spectrum.sum() < total:
                continue
            b, factor = (background[1], seconds * share / background[2]) if compared else (None, 0.0)
            answers[total] = [predict(energies, rng.binomial(spectrum.astype(np.int64), share), b, factor) for _ in range(repetitions)]
        out.append((name, compared, truth, acceptable, answers))
    return out


def measure(predict, repetitions=20, seed=0, counts=COUNTS, unseen=False):
    return [row for case in cases(unseen) for row in measure_case(case, predict, repetitions, seed, counts)]


def rate(answers, truth, acceptable, compared, limit):
    """(fraction right, fraction wrong, {wrong class: times})."""
    scores = [score(p, truth, acceptable, compared, limit) for p in answers]
    names = [n for _, wrong in scores for n in wrong]
    return np.mean([hit for hit, _ in scores]), np.mean([bool(wrong) for _, wrong in scores]), {n: names.count(n) for n in names}


def add(total, some):
    for name, times in some.items():
        total[name] = total.get(name, 0) + times


def mean(measured, limit):
    cells = [rate(a, truth, acceptable, compared, limit)[:2] for _, compared, truth, acceptable, answers in measured for a in answers.values()]
    right, wrong = np.mean(cells, axis=0)
    return f"right {100 * right:5.1f}%  wrong {100 * wrong:5.1f}%"


def show(title, measured, limit):
    print(f"\n{title}\n{'':26s}" + "".join(f"{n:>14,d}" for n in COUNTS) + "   (right/wrong, %)")
    for name, compared, truth, acceptable, answers in measured:
        line, mistakes = "", {}
        for n in COUNTS:
            if n in answers:
                right, wrong, names = rate(answers[n], truth, acceptable, compared, limit)
                add(mistakes, names)
                line += f"{'%3.0f /%3.0f' % (100 * right, 100 * wrong):>14s}"
            else:
                line += " " * 14
        print(f"{name + (' +bg' if compared else ''):26s}{line}   " + ", ".join(f"{k} {v}" for k, v in sorted(mistakes.items(), key=lambda i: -i[1])[:3]))
    for x in LIMITS:
        print(f"from {x:.0%}: {mean(measured, x)}")


def weak(predict, limit, repetitions=40, minutes=(10, 60), excess=(0.05, 0.10, 0.25, 0.50, 1.00)):
    """Sources that add little to the background, which the user has measured: right/wrong for each excess."""
    import weak_sources as W   # it needs the whole app
    print(f"\n{'weak, right/wrong %':34s}" + "".join(f"{f'+{x:.0%}':>12s}" for x in excess) + "   wrong classes")
    measured = []
    for files, truth in W.ANSWERS.items():
        for time in minutes:
            line, mistakes, answers = "", {}, {}
            for x in (excess if files else (0.0,)):
                samples = [W.measure(files, x, time, np.random.default_rng(i)) for i in range(repetitions)]
                answers[x] = [predict(W.ENERGIES, sample, scaled / factor, factor) for sample, scaled, factor in samples]
                right, wrong, names = rate(answers[x], truth, (), True, limit)
                add(mistakes, names)
                line += f"{'%3.0f /%3.0f' % (100 * right, 100 * wrong):>12s}"
            name = " + ".join(f[:-4] for f in files) or "Background alone"
            measured.append((name, True, truth, (), answers))
            print(f"{f'{name}, {time} min':34s}{line}   " + ", ".join(f"{k} {v}" for k, v in mistakes.items()))
    for x in LIMITS:
        print(f"from {x:.0%}: {mean(measured, x)}")


def detail(network, unseen=False, least=0.05):
    """Every class with some probability in the whole spectra, and its share of the counts."""
    print()
    for name, (energies, counts, seconds), _, _, background in cases(unseen):
        for compared in ((False, True) if background is not None else (False,)):
            p, share = network(energies, counts, *((background[1], seconds / background[2]) if compared else (None, 0.0)))
            text = ", ".join(f"{network.labels[i]} {p[i]:.2f} ({share[i]:.0%})" for i in np.argsort(-p) if p[i] >= least)
            print(f"{name + (' +bg' if compared else ''):26s}{text or '-'}")


def app_says(energies, counts, background=None, factor=0.0):
    """{class: 1.0} of those that the verdict of the app names."""
    import common as C   # it needs the whole app
    return dict.fromkeys(C.named(C.verdict(energies, counts, background, factor)), 1.0)


def report(measured, unseen):
    """Markdown of what the app says of one of the two sets."""
    lines = ["| Spectrum | Counts | The app says | With the background |", "|---|---|---|---|"]
    for name, (energies, counts, seconds), _, _, background in cases(unseen):
        said = [app_says(energies, counts)]
        if background is not None:
            said.append(app_says(energies, counts, background[1], seconds / background[2]))
        said = [", ".join(sorted(x)) or "nothing" for x in said] + ["–"]
        lines.append(f"| {name} | {counts.sum():,.0f} | {said[0]} | {said[1]} |")
    lines += ["", "With fewer counts: percentage of the times that the source is named / that something that is not there is named.", "",
              "| Spectrum | " + " | ".join(f"{n:,d}" for n in COUNTS) + " | Wrong names |", "|---" * (len(COUNTS) + 2) + "|"]
    means = {n: [] for n in COUNTS}
    for name, compared, truth, acceptable, answers in measured:
        values, mistakes = [], {}
        for n in COUNTS:
            if n in answers:
                right, wrong, names = rate(answers[n], truth, acceptable, compared, 0.5)
                means[n].append((right, wrong))
                add(mistakes, names)
            values.append(f"{100 * right:.0f} / {100 * wrong:.0f}" if n in answers else "")
        names = ", ".join(sorted(mistakes, key=lambda k: -mistakes[k])[:3])
        lines.append(f"| {name + (', with background' if compared else '')} | " + " | ".join(values) + f" | {names} |")
    lines.append("| **Mean** | " + " | ".join("**{:.0f} / {:.0f}**".format(*100 * np.mean(means[n], axis=0)) for n in COUNTS) + " | |")
    return "\n".join(lines) + "\n"


def write_report(repetitions):
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")   # for the processes, which are new ones
    text = ["# Real spectra", "", "Generated by `bench/real_spectra.py`. None of them has been used to train the network. Class names are in Spanish, as in "
            "the training.", ""]
    for unseen, title, explanation in (
            (True, "Not looked at until the network was finished", "Published by other people, measured with the Radiacode 101, 102, 103 and 110: "
             "see `UNSEEN` in `bench/public_spectra.py`."),
            (False, "Compared with the simulator", "Ours, which are not in the repository because the files contain the serial number of the device, and "
             "others that have been published: see `CASES` and `SECOND` in `bench/public_spectra.py`. Nothing was fitted to them, but they showed "
             "which effects were missing in the simulator, so these figures are better than those of the first group.")):
        with multiprocessing.get_context("spawn").Pool() as pool:
            rows = pool.map(functools.partial(measure_case, predict=app_says, repetitions=repetitions), cases(unseen), chunksize=1)
        measured = [row for case in rows for row in case]
        show(title, measured, 0.5)
        text += [f"## {title}", "", explanation, "", report(measured, unseen)]
    with open(os.path.join(BENCH_DIR, "results", "real_spectra.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(text))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("networks", nargs="*")
    p.add_argument("--unseen", action="store_true")
    p.add_argument("--repetitions", type=int, default=20)
    p.add_argument("--limit", type=float, default=0.5)
    p.add_argument("--weak", action="store_true")
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    if not args.networks:
        return write_report(args.repetitions)
    for path in args.networks:
        network = Network(path)
        predict = lambda *a: dict(zip(network.labels, network(*a)[0]))
        show(path, measure(predict, args.repetitions, unseen=args.unseen), args.limit)
        if args.weak:
            weak(predict, args.limit)
        if args.detail:
            detail(network, args.unseen)


if __name__ == "__main__":
    main()
