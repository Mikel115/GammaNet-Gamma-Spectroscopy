"""
Recalculate the energies and intensities in `gammanet/isotopes.py` from ENSDF.

Usage:
    python tools/ensdf_lines.py          # compare the table with ENSDF
    python tools/ensdf_lines.py --write  # also update isotopes.py

Downloads ENSDF decay data through the IAEA LiveChart API and stores it in
`tools/cache/` (outside Git).

Selection criterion: gammas and K X-rays from 20 to 3000 keV with at least 8% of the isotope's
reference gamma. The exceptions are in EXTRA, with their reason. Lines that cannot be resolved
(less than UNRESOLVED keV apart) are added up. X-rays are grouped into Kα (weighted mean) and Kβ.
"""
import argparse
import csv
import io
import os
import re
import sys
import time
import urllib.request

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
from gammanet.isotopes import ISOTOPE_LIBRARY  # noqa: E402

CACHE_DIR = os.path.join(REPO_DIR, "tools", "cache")
API = "https://nds.iaea.org/relnsd/v1/data?fields=decay_rads&nuclides={}&rad_types={}"
E_RANGE = (20.0, 3000.0)
MIN_INTENSITY = 0.08
UNRESOLVED = 0.6

# Isotope -> [(nuclide in ENSDF, parent level in keV)]. The second one is a daughter in equilibrium.
PARENTS = {
    "Pa-234m": [("234pa", 76.5)],
    "Tc-99m": [("99tc", 142.6836)],
    "Ru-106": [("106rh", 0.0)],
    "Ce-144": [("144ce", 0.0), ("144pr", 0.0)],
}
ARTIFACTS = {"Aniq. e+e-", "Pb X-ray"}
# Lines that meet the criterion but are left out
PU239 = "Pu-239 is identified by only three gammas (129, 375 and 414 keV); the rest are very weak or absorbed by the sample"
OMIT = {
    "Pb-214 Kα": "Bi X-rays: added by the simulator (CHAIN_XRAYS)",
    "Pb-214 Kβ": "Bi X-rays: added by the simulator (CHAIN_XRAYS)",
    "Pb-212 Kβ": "Bi X-rays: added by the simulator (CHAIN_XRAYS)",
    "Ac-228 674.8": "at the limit of the criterion (8.1%)",
    "Ru-103 Kα": "20 keV, below the device's useful threshold",
    **{f"Pu-239 {x}": PU239 for x in ("38.7", "51.6", "56.8", "98.8", "116.3", "203.6", "345.0", "Kα", "Kβ")},
}

# Lines below 8% that are kept
EXTRA = {
    ("Am-241", 26.3): "only visible gamma besides the 59.5 keV one",
    ("Cs-137", 32.1): "X-rays, visible with lightly shielded sources",
    ("Zn-65", 511.0): "annihilation, distinguishes a beta+ emitter",
    ("I-131", 80.2): "second low-energy gamma, with good efficiency",
    ("I-131", 29.7): "X-rays, visible with lightly shielded sources",
    ("I-131", 284.3): "third gamma of the isotope",
    ("Pb-212", 300.1): "second gamma of the isotope",
    ("Ru-103", 610.3): "second gamma of the isotope",
    ("Ru-106", 1050.4): "third gamma of the isotope",
}


def fetch(nuclide, kind):
    path = os.path.join(CACHE_DIR, f"{nuclide}_{kind}.csv")
    if not os.path.exists(path):
        os.makedirs(CACHE_DIR, exist_ok=True)
        req = urllib.request.Request(API.format(nuclide, kind), headers={"User-Agent": "Mozilla/5.0 (data client)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
        time.sleep(0.3)
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(io.StringIO(f.read())))


def num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def ensdf_lines(iso):
    """(gammas, X-rays): [(energy, intensity per 100 decays)] and {"Kα"/"Kβ": (energy, intensity)}."""
    element, mass = iso.split("-")
    gammas, xrays = [], {}
    for nuclide, level in PARENTS.get(iso, [((mass + element).lower(), 0.0)]):
        def rows(kind):
            for r in fetch(nuclide, kind):
                e, i = num(r.get("energy")), num(r.get("intensity"))
                if e and i and abs((num(r["p_energy"]) or 0.0) - level) < 0.5:
                    yield e, i, r.get("shell", "")
        x_rows = list(rows("x"))
        x_keys = {(e, i) for e, i, _ in x_rows}
        # The gamma download repeats the X-rays: remove them
        gammas += [(e, i) for e, i, _ in rows("g") if (e, i) not in x_keys]
        for name, shells in (("Kα", ("KA1", "KA2")), ("Kβ", ("KB",))):
            group = [(e, i) for e, i, s in x_rows if s in shells]
            if group:
                total = sum(i for _, i in group)
                e0, i0 = xrays.get(name, (0.0, 0.0))
                xrays[name] = ((e0 * i0 + sum(e * i for e, i in group)) / (i0 + total), i0 + total)
    return sorted(gammas), xrays


def total_at(gammas, energy):
    """Most intense line within 1.2 keV, adding up those that cannot be separated from it."""
    near = [g for g in gammas if abs(g[0] - energy) < 1.2]
    if not near:
        return None
    peak = max(near, key=lambda g: g[1])
    group = [g for g in gammas if abs(g[0] - peak[0]) <= UNRESOLVED]
    total = sum(i for _, i in group)
    return sum(e * i for e, i in group) / total, total


def round_intensity(x):
    return round(x, 3) if x < 0.0995 else round(x, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="update isotopes.py")
    args = ap.parse_args()

    table = {}
    for iso, e, i, desc in ISOTOPE_LIBRARY:
        table.setdefault(iso, []).append((e, i, desc))

    new, problems = {}, []
    for iso, lines in table.items():
        if iso in ARTIFACTS:
            continue
        gammas, xrays = ensdf_lines(iso)
        raw = []
        for e, i, desc in lines:
            if "Kα" in desc or "Kβ" in desc:
                found = xrays.get("Kα" if "Kα" in desc else "Kβ")
                if "Pb Kα" in desc:  # Pb-212: the two Kα lines are listed separately
                    found = total_at([(a, b) for a, b, s in _k_alpha(iso)], e)
            else:
                found = total_at(gammas, e)
            if not found:
                problems.append(f"{iso} {e}: not in ENSDF")
            raw.append((e, i, found))
        ref = max(f[1] for e, i, f in raw if f and i == 1.00)
        for e, i, f in raw:
            if f:
                rel = round_intensity(f[1] / ref)
                new[(iso, e)] = (round(f[0], 1), rel)
                if f[1] / ref < MIN_INTENSITY - 0.0005 and (iso, e) not in EXTRA:
                    problems.append(f"{iso} {e}: {f[1] / ref:.3f}, below the criterion")
        # Lines that meet the criterion and are missing
        have = [f[0] for _, _, f in raw if f]
        for e, i in gammas:
            if E_RANGE[0] <= e <= E_RANGE[1] and i / ref >= MIN_INTENSITY and min(abs(e - h) for h in have) > 1.2 \
                    and f"{iso} {e:.1f}" not in OMIT:
                problems.append(f"{iso}: missing {e:.1f} keV ({i / ref:.3f})")
        for name, (e, i) in xrays.items():
            if e >= E_RANGE[0] and i / ref >= MIN_INTENSITY and not any(name in d for _, _, d in lines) \
                    and f"{iso} {name}" not in OMIT:
                problems.append(f"{iso}: missing {name} {e:.1f} keV ({i / ref:.3f})")

    changes = 0
    for iso, lines in table.items():
        for e, i, _ in lines:
            if (iso, e) in new and new[(iso, e)] != (e, i):
                changes += 1
                print(f"{iso:8s} {e:7.1f} {i:6.3f}  ->  {new[(iso, e)][0]:7.1f} {new[(iso, e)][1]:6.3f}")
    print(f"\n{len(new)} lines checked, {changes} with changes.")
    print("\n".join(["Warnings:"] + problems) if problems else "No warnings.")

    if args.write:
        path = os.path.join(REPO_DIR, "gammanet", "isotopes.py")
        with open(path, encoding="utf-8", newline="") as f:
            src = f.read()

        def repl(m):
            key = (m[1], float(m[2]))
            if key not in new:
                return m[0]
            e, i = new[key]
            return f'("{m[1]}", {e:.1f}, {i:.3f}, ' if i < 0.0995 else f'("{m[1]}", {e:.1f}, {i:.2f}, '

        src = re.sub(r'\("([^"]+)", ([\d.]+), ([\d.]+), ', repl, src)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(src)
        print("isotopes.py updated.")


def _k_alpha(iso):
    element, mass = iso.split("-")
    return [(num(r["energy"]), num(r["intensity"]), r["shell"])
            for r in fetch((mass + element).lower(), "x") if r["shell"] in ("KA1", "KA2")]


if __name__ == "__main__":
    main()
