"""
Benchmark with real Radiacode spectra.

Usage:
    python bench/run_bench.py            # writes bench/results/report.md and plots

Needs the spectra in bench/data/ (see bench/README.md) and:
    pip install -r requirements.txt torch matplotlib
"""
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from gammanet import background as B  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = os.path.join(C.BENCH_DIR, "results")
ARTIFACT_LABELS = {"Pb X-ray", "Aniq. e+e-"}
# The real environmental background contains K-40: it does not count as a false positive.
ALWAYS_OK = {"K-40"}
CNN_THR, RULES_THR = 0.5, 50
THIN_LEVELS = [300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000]
N_REPS = 40
SEED = 1234


def fmt_time(s):
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


# ------------------------------------------------------------------
# Evaluation of one spectrum
# ------------------------------------------------------------------
CHAINS = ("Serie Th-232", "Serie Ra-226")


def evaluate(energies, counts, truths, acceptable):
    """truths: set of classes that must appear; acceptable: not penalised."""
    others = [ch for ch in CHAINS if ch not in truths]
    ok_set = set(truths) | set(acceptable) | ALWAYS_OK

    probs = C.cnn_probs(energies, counts)
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    cnn_top1 = ranked[0][0]
    cnn_detect = all(probs.get(t, 0.0) >= 0.5 for t in truths)
    cnn_fp = sum(1 for k, p in probs.items() if p >= 0.5 and k not in ok_set)

    cand, _ = C.rules_predict(energies, counts)
    chain_scores = C.rules_chain_scores(cand)
    chain_scores = {k: v for k, v in chain_scores.items() if k not in ARTIFACT_LABELS}
    rules_top1 = max(chain_scores, key=chain_scores.get) if chain_scores else "-"
    rules_detect = all(chain_scores.get(t, 0.0) >= 50 for t in truths)
    rules_fp = sum(1 for k, v in chain_scores.items() if v >= 50 and k not in ok_set)

    return {
        "cnn_other": any(probs.get(o, 0.0) >= 0.5 for o in others),
        "rules_other": any(chain_scores.get(o, 0.0) >= 50 for o in others),
        "cnn_top1_ok": cnn_top1 in set(truths) | set(acceptable),
        "cnn_detect": cnn_detect,
        "cnn_fp": cnn_fp,
        "rules_top1_ok": rules_top1 in set(truths) | set(acceptable),
        "rules_detect": rules_detect,
        "rules_fp": rules_fp,
        "cnn_ranked": ranked[:5],
        "rules_ranked": sorted(chain_scores.items(), key=lambda kv: -kv[1])[:5],
    }


# ------------------------------------------------------------------
# Peak fitting (for FWHM, areas and calibration)
# ------------------------------------------------------------------
def _g_lin(x, a, mu, s, m, b):
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2) + m * (x - mu) + b


def fit_peak(energies, counts, e0, fwhm_pct=8.5):
    sigma0 = (fwhm_pct / 100) * 661.7 * math.sqrt(e0 / 661.7) / 2.3548
    mask = (energies > e0 - 2.2 * sigma0) & (energies < e0 + 2.2 * sigma0)
    x, y = energies[mask], counts[mask]
    if len(x) < 6:
        return None
    b0 = 0.5 * (y[0] + y[-1])
    try:
        popt, _ = curve_fit(
            _g_lin, x, y,
            p0=[max(y.max() - b0, 1.0), e0, sigma0, 0.0, b0],
            bounds=([0, e0 - sigma0, 0.3 * sigma0, -np.inf, -np.inf],
                    [np.inf, e0 + sigma0, 2.5 * sigma0, np.inf, np.inf]),
            maxfev=5000,
        )
    except Exception:
        return None
    a, mu, s = popt[:3]
    return {"mu": float(mu), "sigma": float(s), "area": float(a * s * math.sqrt(2 * math.pi)),
            "fwhm_pct": float(2.3548 * s / mu * 100)}


# ------------------------------------------------------------------
# Training simulator (noise-free, nominal parameters)
# ------------------------------------------------------------------
def simulate_chain(chain, e_axis):
    import train_cnn_gpu_chains_3 as T
    return T.simulate_nominal(chain, e_axis)


# ------------------------------------------------------------------
# False positives with a real background (no sample)
# ------------------------------------------------------------------
BG_REPS = 200


def background_hits(energies, counts):
    """Classes above the threshold in a background: (CNN, rules), without the rules' artefacts."""
    probs = C.cnn_probs(energies, counts)
    cnn = {k for k, p in probs.items() if p >= 0.5}
    cand, _ = C.rules_predict(energies, counts)
    rules = {k for k, v in C.rules_chain_scores(cand).items() if v >= 50 and k not in ARTIFACT_LABELS}
    return cnn, rules, probs


def background_section(w, name, e, c, t, rng):
    rate = c.sum() / t
    cnn, rules, probs = background_hits(e, c)
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:5]
    w(f"## 6. False positives with a real background ({name})\n")
    w(f"Environmental background without a sample: {fmt_time(t)}, {c.sum():,.0f} counts, {rate:.1f} cps. It is not used for training and the simulator has not been fitted to its shape. "
      "**FP** = any class above 50% that is neither K-40 nor a natural series (Th-232, Ra-226, U-238). "
      "The natural series are counted separately, because real traces may be present.\n")
    w("**This is not a fully independent test:** the round 2 failures with this background led to adding the scattered-radiation hump "
      "and indoor radon to the simulator (with generic ranges). Another background, from a different place, is needed to confirm the result.\n")
    w("Full spectrum, CNN: " + ", ".join(f"{k} {p * 100:.1f}%" for k, p in top) + ". "
      f"Above the threshold: CNN {', '.join(sorted(cnn)) or 'none'}; rules {', '.join(sorted(rules)) or 'none'}.\n")
    w(f"Subsampling, {BG_REPS} repetitions per level:\n")
    w("| Counts | ≈ Time | CNN FP | CNN natural series | CNN K-40 | CNN none | CNN FP classes | Rules FP | Rules natural series |")
    w("|---|---|---|---|---|---|---|---|---|")
    for n in [n for n in THIN_LEVELS if n < c.sum()]:
        hits = [background_hits(e, C.thin(c, n, rng))[:2] for _ in range(BG_REPS)]

        def freq(fn):
            return float(np.mean([bool(fn(h)) for h in hits]))

        tally = {}
        for h in hits:
            for k in h[0] - ALWAYS_OK - C.NATURAL_TRACES:
                tally[k] = tally.get(k, 0) + 1
        classes = ", ".join(f"{k} {v / BG_REPS:.1%}" for k, v in sorted(tally.items(), key=lambda kv: -kv[1])[:4]) or "–"
        w(f"| {n:,} | {fmt_time(n / rate)} | {freq(lambda h: h[0] - ALWAYS_OK - C.NATURAL_TRACES):.1%} | "
          f"{freq(lambda h: h[0] & C.NATURAL_TRACES):.1%} | {freq(lambda h: h[0] & ALWAYS_OK):.1%} | {freq(lambda h: not h[0]):.1%} | {classes} | "
          f"{freq(lambda h: h[1] - ALWAYS_OK - C.NATURAL_TRACES):.1%} | {freq(lambda h: h[1] & C.NATURAL_TRACES):.1%} |")
    w("")


# ------------------------------------------------------------------
# Purified uranium (real uranium glass)
# ------------------------------------------------------------------
PURIFIED_U = "Uranio purificado (sin Ra)"
# The rules have no "purified uranium" class: the correct answer is Th-234, Pa-234m and U-235
URANIUM_NUCLIDES = {"Th-234", "Pa-234m", "U-235"}


def uranium_hits(energies, counts):
    """(CNN classes, rules isotopes) above the threshold."""
    probs = C.cnn_probs(energies, counts)
    cand, _ = C.rules_predict(energies, counts)
    rules = {c["isotope"] for c in cand if c["confidence"] >= 50} - ARTIFACT_LABELS
    return {k for k, p in probs.items() if p >= 0.5}, rules


def uranium_section(w, name, e, c, t, background, rng):
    e_bg, c_bg, t_bg = background[:3]
    assert np.allclose(e, e_bg), "The sample and the background must share the same calibration"
    bg = c_bg * t / t_bg
    rate = c.sum() / t
    w(f"## 7. Purified uranium: real uranium glass ({name})\n")
    w(f"{fmt_time(t)}, {c.sum():,.0f} counts, {rate:.1f} cps, measured in the same place as the background. The CNN learned this class "
      "from simulation only. **Net** = background subtracted, scaled by time. The rules have no class for it, so their correct answer is "
      "Th-234, Pa-234m or U-235. Here the noise of the subtracted background is not counted in the rules; section 8 shows the app's behaviour. One sample and one detector; the rules were adjusted after seeing this spectrum, so for them it is not an independent test.\n")
    w("| Input | CNN (top-3) | Rules (top-5) |")
    w("|---|---|---|")
    for label, v in (("Raw", c), ("Net", np.clip(c - bg, 0, None))):
        top = sorted(C.cnn_probs(e, v).items(), key=lambda kv: -kv[1])[:3]
        cand, _ = C.rules_predict(e, v)
        cnn_s = ", ".join(f"{k} {p * 100:.0f}%" for k, p in top)
        rul_s = ", ".join(f"{x['isotope']} {x['confidence']:.0f}" for x in cand[:5])
        w(f"| {label} | {cnn_s} | {rul_s} |")
    w(f"\nSubsampling, {BG_REPS} repetitions per level. **FP** = any other class above the threshold (K-40 does not count); "
      "**sees radium** = Serie Ra-226 or Serie U-238 for the CNN, Ra-226 for the rules.\n")
    w("| Counts | ≈ Time | Input | CNN detects | CNN FP | CNN sees radium | Rules detects | Rules FP | Rules sees radium |")
    w("|---|---|---|---|---|---|---|---|---|")
    for n in [n for n in THIN_LEVELS if n < c.sum()]:
        samples = [C.thin(c, n, rng) for _ in range(BG_REPS)]
        for label, sub in (("raw", 0.0), ("net", bg * n / c.sum())):
            hits = [uranium_hits(e, np.clip(s - sub, 0, None)) for s in samples]

            def freq(fn):
                return f"{np.mean([bool(fn(*h)) for h in hits]):.1%}"

            w(f"| {n:,} | {fmt_time(n / rate)} | {label} | {freq(lambda a, r: PURIFIED_U in a)} | "
              f"{freq(lambda a, r: a - ALWAYS_OK - {PURIFIED_U})} | {freq(lambda a, r: a & {'Serie Ra-226', 'Serie U-238'})} | "
              f"{freq(lambda a, r: r & URANIUM_NUCLIDES)} | {freq(lambda a, r: r - ALWAYS_OK - URANIUM_NUCLIDES)} | {freq(lambda a, r: 'Ra-226' in r)} |")
    w("")


OWN_BG_REPS = 100
# Correct answers per spectrum: CNN classes and nuclides of the rules
OWN_BG_TRUTH = {
    "Thorium-232.xml": ({"Serie Th-232"}, {"Ra-224", "Ac-228", "Pb-212", "Bi-212", "Tl-208"}),
    "Radium-226.xml": ({"Serie Ra-226", "Serie U-238"}, {"Ra-226", "Pb-214", "Bi-214", "Pb-210"}),
    "Uranio.xml": ({PURIFIED_U}, URANIUM_NUCLIDES),
    "Fondo.xml": (set(), set()),
}


def own_background_section(w, spectra, background):
    """What the app does with the user's background: raw for the CNN, net for the rules, and the "possible background" mark."""
    e_bg, c_bg, t_bg = background[:3]
    w("## 8. Using the user's own background\n")
    w("The app gives the **raw** spectrum to the CNN and the **net** one (background scaled by time) to the rules. *Net, old* ignores the "
      "noise of the subtracted background; *net, new* counts it. **Marked** = CNN detections of a natural class (Th-232, Ra-226, U-238, K-40) "
      "shown as \"possible background\" because their peaks do not clearly exceed it. The background sample and its reference are two "
      f"independent halves of the same measurement. {OWN_BG_REPS} repetitions per level; FP excludes K-40.\n")
    w("| Spectrum | Counts | ≈ Time | CNN FP raw | CNN FP net | Correct classes marked | Other natural classes marked | Rules detect raw / old / new | Rules FP per spectrum raw / old / new |")
    w("|---|---|---|---|---|---|---|---|---|")
    for name, (e, c, t) in spectra.items():
        assert np.allclose(e, e_bg), "The sample and the background must share the same calibration"
        rng = np.random.default_rng(SEED)
        cnn_ok, rules_ok = OWN_BG_TRUTH[name]
        source, ref, t_ref = c, c_bg, t_bg
        if name == "Fondo.xml":
            half = rng.binomial(c_bg.astype(int), 0.5).astype(float)
            source, ref = half, c_bg - half
        for n in [n for n in THIN_LEVELS if n < source.sum()]:
            t_n = t * n / source.sum()
            scale = t_n / t_ref
            bg = ref * scale
            fp, marks, rules = {"raw": [], "net": []}, [], {"raw": [], "old": [], "new": []}
            for _ in range(OWN_BG_REPS):
                s = C.thin(source, n, rng)
                net = np.clip(s - bg, 0, None)
                for mode, v in (("raw", s), ("net", net)):
                    found = {k for k, p in C.cnn_probs(e, v).items() if p >= CNN_THR}
                    fp[mode].append(bool(found - cnn_ok - ALWAYS_OK))
                    if mode == "raw":
                        marks += [(k in cnn_ok, B.may_be_background(k, e, s, bg, scale)) for k in found & set(B.NATURAL_LINES)]
                for mode, v, kw in (("raw", s, {}), ("old", net, {}), ("new", s, {"scaled_bg": bg, "bg_scale": scale})):
                    cand, _ = C.rules_predict(e, v, **kw)
                    found = {x["isotope"] for x in cand if x["confidence"] >= RULES_THR} - ALWAYS_OK - ARTIFACT_LABELS
                    rules[mode].append((bool(found & rules_ok), len(found - rules_ok)))

            def marked(correct):
                m = [flag for ok, flag in marks if ok == correct]
                return f"{sum(m)}/{len(m)}" if m else "-"

            detect = " / ".join(f"{np.mean([a for a, _ in rules[m]]):.0%}" for m in rules) if rules_ok else "-"
            w(f"| {name[:-4]} | {n:,} | {fmt_time(t_n)} | {np.mean(fp['raw']):.0%} | {np.mean(fp['net']):.0%} | {marked(True)} | {marked(False)} | "
              f"{detect} | {' / '.join(f'{np.mean([b for _, b in rules[m]]):.1f}' for m in rules)} |")
    w("")


# ------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    out = []
    w = out.append

    w("# Benchmark with real spectra\n")
    w("Generated by `bench/run_bench.py`. Methods evaluated: the CNN (`gamma_cnn.pt`) and the rules "
      "(`isotopes.score_isotopes` with the app's peak detection). Daughters reported by the rules are grouped into their chain. Class names are in Spanish, as in `gamma_labels.json`.\n")
    w("Criteria: **top-1** = the first option is the correct one; **detects** = the correct class "
      "exceeds 50% (CNN) or a confidence of 50 (rules); **FP** = mean number of other classes above that threshold "
      "(K-40 does not count: it is in the real background). For Ra-226, \"Serie U-238\" is also accepted (same daughters).\n")

    spectra, backgrounds, uranium = {}, {}, {}
    for name, meta in C.REAL_SPECTRA.items():
        e, c, t = C.load_real(name)
        e, c = C.trim_overflow(e, c)
        group = backgrounds if not meta["truth"] else uranium if meta["truth"] == PURIFIED_U else spectra
        group[name] = (e, c, t, meta)

    # 1. Full spectrum -------------------------------------------------
    w("## 1. Full spectra\n")
    w("| File | Time | Counts | CNN (top-3) | Rules (top-3) |")
    w("|---|---|---|---|---|")
    for name, (e, c, t, meta) in spectra.items():
        r = evaluate(e, c, [meta["truth"]], meta["acceptable"])
        cnn_s = ", ".join(f"{k} {p * 100:.0f}%" for k, p in r["cnn_ranked"][:3])
        rul_s = ", ".join(f"{k} {v:.0f}" for k, v in r["rules_ranked"][:3])
        w(f"| {name} | {fmt_time(t)} | {c.sum():,.0f} | {cnn_s} | {rul_s} |")
    w("")

    # 2. Subsampling ------------------------------------------------------
    w(f"## 2. Shorter measurements (Poisson subsampling, {N_REPS} repetitions per level)\n")
    curves = {}
    for name, (e, c, t, meta) in spectra.items():
        rate = c.sum() / t
        w(f"### {name} (truth: {meta['truth']}, {rate:.0f} cps)\n")
        other = [ch for ch in CHAINS if ch != meta["truth"]][0]
        w(f"The **sees {other}** column shows how often the method says that {other} is also present, although it is not in the sample.\n")
        w(f"| Counts | ≈ Time | CNN top-1 | CNN detects | CNN FP | CNN sees {other} | Rules top-1 | Rules detects | Rules FP | Rules sees {other} |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        curves[name] = []
        for n in THIN_LEVELS:
            if n > c.sum():
                continue
            rs = [evaluate(e, C.thin(c, n, rng), [meta["truth"]], meta["acceptable"]) for _ in range(N_REPS)]
            agg = {k: float(np.mean([r[k] for r in rs])) for k in
                   ("cnn_top1_ok", "cnn_detect", "cnn_fp", "cnn_other",
                    "rules_top1_ok", "rules_detect", "rules_fp", "rules_other")}
            curves[name].append((n, agg))
            w(f"| {n:,} | {fmt_time(n / rate)} | {agg['cnn_top1_ok']:.0%} | {agg['cnn_detect']:.0%} | "
              f"{agg['cnn_fp']:.1f} | {agg['cnn_other']:.0%} | {agg['rules_top1_ok']:.0%} | {agg['rules_detect']:.0%} | "
              f"{agg['rules_fp']:.1f} | {agg['rules_other']:.0%} |")
        w("")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (name, pts) in zip(axes, curves.items()):
        ns = [p[0] for p in pts]
        ax.plot(ns, [p[1]["cnn_detect"] for p in pts], "o-", label="CNN detects")
        ax.plot(ns, [p[1]["cnn_top1_ok"] for p in pts], "o--", label="CNN top-1")
        ax.plot(ns, [p[1]["rules_detect"] for p in pts], "s-", label="Rules detects")
        ax.plot(ns, [p[1]["rules_top1_ok"] for p in pts], "s--", label="Rules top-1")
        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel("Total counts")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Success rate")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "subsampling.png"), dpi=120)
    plt.close(fig)
    w("![Success rate versus counts](subsampling.png)\n")

    # 3. Real mixtures ---------------------------------------------------
    w("## 3. Th-232 + Ra-226 mixtures (sum of subsampled real spectra)\n")
    w("A success means that **both** chains exceed the threshold. Note: the rules already see Th-232 in pure Ra-226 "
      "(see section 2), so their success rate here is inflated.\n")
    w("| Total counts | Th fraction | CNN both | CNN FP | Rules both | Rules FP |")
    w("|---|---|---|---|---|---|")
    e_th, c_th = spectra["Thorium-232.xml"][:2]
    e_ra, c_ra = spectra["Radium-226.xml"][:2]
    assert np.allclose(e_th, e_ra), "Both spectra must share the same calibration"
    for total in (30000, 300000):
        for f_th in (0.2, 0.5, 0.8):
            rs = []
            for _ in range(20):
                mix = C.thin(c_th, total * f_th, rng) + C.thin(c_ra, total * (1 - f_th), rng)
                rs.append(evaluate(e_th, mix, ["Serie Th-232", "Serie Ra-226"], {"Serie U-238"}))
            w(f"| {total:,} | {f_th:.0%} | {np.mean([r['cnn_detect'] for r in rs]):.0%} | "
              f"{np.mean([r['cnn_fp'] for r in rs]):.1f} | {np.mean([r['rules_detect'] for r in rs]):.0%} | "
              f"{np.mean([r['rules_fp'] for r in rs]):.1f} |")
    w("")

    # 4. Simulator versus reality --------------------------------------
    import train_cnn_gpu_chains_3 as T
    w("## 4. Training simulator versus real spectra\n")
    w("Areas of isolated photopeaks relative to the first line. Real spectra are fitted with a Gaussian + straight line; for the simulator "
      f"(nominal parameters: FWHM 8.5%, efficiency exponent {T.EFF_EXP_NOMINAL:.2f}) the exact area is computed for the lines that fall "
      "within ±½ FWHM. If real/sim < 1 at high energy, the real detector loses efficiency faster than the training simulates. "
      "The equivalent exponent is the one that would make that line match "
      f"(training samples from {T.EFF_EXP_RANGE[0]:.2f}–{T.EFF_EXP_RANGE[1]:.2f}).\n")
    grid = np.linspace(0.0, 3000.0, 1024)
    check_lines = {
        "Thorium-232.xml": ("Serie Th-232", [238.6, 583.2, 911.2, 2614.5]),
        "Radium-226.xml": ("Serie Ra-226", [351.9, 609.3, 1120.3, 1764.5]),
    }

    def sim_area(chain, L, fwhm_pct=8.5, eff_exp=T.EFF_EXP_NOMINAL):
        tot = 0.0
        win = (fwhm_pct / 100) * 661.7 * math.sqrt(L / 661.7)
        for daughter, wgt in T.DECAY_CHAINS[chain].items():
            for le, rel in T.RAW_ISO_LINES.get(daughter, []):
                if abs(le - L) <= 0.5 * win:
                    eff = float(T.photopeak_efficiency(le, eff_exp))
                    tot += wgt * rel * eff * T.csi_sigma_kev(le, fwhm_pct) * math.sqrt(2 * math.pi)
        return tot

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    fwhm_rows, exps = [], []
    for ax, (name, (chain, lines)) in zip(axes, check_lines.items()):
        e, c = spectra[name][:2]
        real = np.interp(grid, e, c, left=0, right=0)
        sim = simulate_chain(chain, grid)
        band = (grid > 150) & (grid < 2700)
        ax.semilogy(grid, np.clip(real / real[band].sum(), 1e-7, None), label="Real (Radiacode 110)", lw=1)
        ax.semilogy(grid, np.clip(sim / sim[band].sum(), 1e-7, None), label="Simulator (nominal, no background)", lw=1)
        ax.set_xlim(0, 3000)
        ax.set_title(f"{name} vs {chain} (normalised over 150-2700 keV)")
        ax.set_xlabel("Energy (keV)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        w(f"### {name}\n")
        w("| Line (keV) | Measured centre (device cal.) | Real FWHM | Real area (rel.) | Sim area (rel.) | Real / sim | Equivalent exponent |")
        w("|---|---|---|---|---|---|---|")
        fits = {L: fit_peak(e, c, L) for L in lines}
        ref = lines[0]
        if not fits[ref]:
            w("| (the reference line could not be fitted) |||||||\n")
            continue
        for L in lines:
            fr = fits[L]
            if not fr:
                w(f"| {L} | – | – | – | – | – | – |")
                continue
            ar = fr["area"] / fits[ref]["area"]
            asim = sim_area(chain, L) / sim_area(chain, ref)
            ratio = ar / asim
            fwhm_rows.append((L, fr["fwhm_pct"]))
            if L == ref:
                exp_s = "–"
            else:
                k = T.EFF_EXP_NOMINAL - math.log(ratio) / math.log(L / ref)
                exps.append(k)
                exp_s = f"{k:.2f}"
            w(f"| {L} | {fr['mu']:.1f} ({fr['mu'] - L:+.1f}) | {fr['fwhm_pct']:.1f}% | {ar:.3f} | {asim:.3f} | {ratio:.2f} | {exp_s} |")
        w("")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "simulator_vs_real.png"), dpi=120)
    plt.close(fig)
    w("![Simulator versus real](simulator_vs_real.png)\n")
    if fwhm_rows:
        eq662 = [f * math.sqrt(L / 661.7) for L, f in fwhm_rows if 300 < L < 2000]
        w(f"- Equivalent FWHM at 662 keV (scaling with √E, lines 300–2000 keV): median **{np.median(eq662):.1f}%** "
          f"(training samples from {T.FWHM_RANGE[0]:g}–{T.FWHM_RANGE[1]:g}%).")
    if exps:
        w(f"- Equivalent efficiency exponent: median **{np.median(exps):.2f}** (range {min(exps):.2f}–{max(exps):.2f}). "
          "It also includes any error in the library intensities or in the chain weights.\n")

    # 5. Th-232 calibration -----------------------------------------------
    w("## 5. The app's Th-232 self-calibration\n")
    e_full, c_full, _ = C.load_real("Thorium-232.xml")
    try:
        cal = C.app.compute_th232_calibration(e_full, c_full)
        w(f"Polynomial of degree {cal['degree']}: a0={cal['coeffs'][0]:.4f}, a1={cal['coeffs'][1]:.6f}, a2={cal['coeffs'][2]:.3e}. "
          f"RMSE before {cal['rmse_before']:.2f} keV → after {cal['rmse_after']:.2f} keV.\n")
        w("| Line | Ref (keV) | Before | After |")
        w("|---|---|---|---|")
        for row in cal["rows"]:
            w(f"| {row['name']} | {row['ref_e']} | {row['err_before']:+.1f} | {row['err_after']:+.1f} |")
        w("")
        # Cross-validation: apply the Th calibration to the Ra spectrum
        e_ra_full, c_ra_full, _ = C.load_real("Radium-226.xml")
        ch = np.arange(len(c_ra_full), dtype=float)
        a0, a1, a2 = cal["coeffs"]
        e_new = a0 + a1 * ch + a2 * ch ** 2
        w("Cross-validation: calibration obtained with Th applied to the **Ra-226** spectrum (lines not used for calibrating):\n")
        w("| Ra line (keV) | Error with device calibration | Error with Th-232 calibration |")
        w("|---|---|---|")
        for L in (351.9, 609.3, 1120.3, 1764.5):
            f_old = fit_peak(e_ra_full, c_ra_full, L)
            f_new = fit_peak(e_new, c_ra_full, L)
            if f_old and f_new:
                w(f"| {L} | {f_old['mu'] - L:+.1f} | {f_new['mu'] - L:+.1f} |")
        w("")
    except ValueError as ex:
        w(f"Calibration failed: {ex}\n")

    # 6. Background ---------------------------------------------------------------
    for name, (e, c, t, _meta) in backgrounds.items():
        background_section(w, name, e, c, t, np.random.default_rng(SEED))

    # 7. Purified uranium ------------------------------------------------------
    for name, (e, c, t, _meta) in uranium.items():
        uranium_section(w, name, e, c, t, backgrounds["Fondo.xml"], np.random.default_rng(SEED))

    # 8. The user's own background ---------------------------------------------
    if "Fondo.xml" in backgrounds:
        own = {n: C.load_real(n) for n in OWN_BG_TRUTH if os.path.exists(os.path.join(C.DATA_DIR, n))}
        own = {n: (*C.trim_overflow(e, c), t) for n, (e, c, t) in own.items()}
        own_background_section(w, own, backgrounds["Fondo.xml"])

    w(f"_Run time: {time.time() - t0:.0f} s, seed {SEED}._\n")
    path = os.path.join(RESULTS_DIR, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))
    print(f"\nWritten: {path}")


if __name__ == "__main__":
    main()
