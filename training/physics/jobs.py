"""
The Geant4 runs that the simulator needs, about an hour with 4 processes: python jobs.py <processes>

It runs what is missing in out/. Build gnmc.cc first (Geant4 11.4 with its data): cmake -B build && cmake --build build
"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
NUCLIDES = {
    # natural
    "K-40": (19, 40), "Th-234": (90, 234), "U-235": (92, 235), "Th-231": (90, 231), "U-234": (92, 234), "Th-230": (90, 230),
    "Ra-226": (88, 226), "Pb-214": (82, 214), "Bi-214": (83, 214), "Pb-210": (82, 210), "Bi-210": (83, 210),
    "Pa-231": (91, 231), "Th-227": (90, 227), "Ra-223": (88, 223), "Rn-219": (86, 219), "Pb-211": (82, 211), "Bi-211": (83, 211), "Tl-207": (81, 207),
    "Ac-228": (89, 228), "Th-228": (90, 228), "Ra-224": (88, 224), "Pb-212": (82, 212), "Bi-212": (83, 212), "Tl-208": (81, 208),
    "Be-7": (4, 7), "Lu-176": (71, 176), "Rb-87": (37, 87), "U-238": (92, 238),
    # check and industrial sources
    "Am-241": (95, 241), "Cd-109": (48, 109), "Co-57": (27, 57), "Ba-133": (56, 133), "Cs-137": (55, 137), "Cs-134": (55, 134),
    "Co-60": (27, 60), "Na-22": (11, 22), "Eu-152": (63, 152), "Eu-154": (63, 154), "Eu-155": (63, 155), "Mn-54": (25, 54),
    "Zn-65": (30, 65), "Ir-192": (77, 192), "Se-75": (34, 75), "Y-88": (39, 88), "Bi-207": (83, 207), "Sr-85": (38, 85),
    "Ce-139": (58, 139), "Sn-113": (50, 113), "Hg-203": (80, 203), "Sb-124": (51, 124), "Sc-46": (21, 46), "Fe-59": (26, 59),
    "Co-58": (27, 58), "Cr-51": (24, 51), "Ag-110m": (47, 110, 117.59), "Ta-182": (73, 182), "W-187": (74, 187), "Au-198": (79, 198),
    "Br-82": (35, 82), "Tm-170": (69, 170), "Yb-169": (70, 169), "Gd-153": (64, 153), "Ti-44": (22, 44), "Sc-44": (21, 44),
    "Ho-166m": (67, 166, 5.969), "Np-237": (93, 237), "Pa-233": (91, 233), "Cm-243": (96, 243), "Hf-181": (72, 181),
    # fission and fissile material
    "I-131": (53, 131), "Te-132": (52, 132), "I-132": (53, 132), "I-133": (53, 133), "Mo-99": (42, 99), "Ba-140": (56, 140), "La-140": (57, 140),
    "Xe-133": (54, 133), "Ru-103": (44, 103), "Ce-141": (58, 141), "Zr-95": (40, 95), "Nb-95": (41, 95), "Ru-106": (44, 106), "Rh-106": (45, 106),
    "Ce-144": (58, 144), "Pr-144": (59, 144), "Sb-125": (51, 125), "Np-239": (93, 239), "Nd-147": (60, 147), "Cs-136": (55, 136), "Ce-143": (58, 143),
    "Pu-239": (94, 239), "Pu-238": (94, 238), "Pu-240": (94, 240), "Y-91": (39, 91),
    # medicine
    "Tc-99m": (43, 99, 142.6836), "Tl-201": (81, 201), "Sm-153": (62, 153), "I-123": (53, 123), "Ga-67": (31, 67), "In-111": (49, 111),
    "Lu-177": (71, 177), "F-18": (9, 18), "Ga-68": (31, 68), "Cu-64": (29, 64), "Zr-89": (40, 89), "I-124": (53, 124), "I-125": (53, 125),
    "Re-188": (75, 188), "Ho-166": (67, 166), "Rb-82": (37, 82),
    # beta emitters
    "Sr-90": (38, 90), "Y-90": (39, 90), "P-32": (15, 32), "Tl-204": (81, 204), "Kr-85": (36, 85), "Sr-89": (38, 89), "Pm-147": (61, 147),
}
SPHERES = [("glass", r) for r in (2, 5, 10, 25, 60)] + [("rock", r) for r in (4, 12, 35, 120)] + [("soil", r) for r in (20, 60, 180, 500)] \
    + [("water", r) for r in (8, 25, 60, 110, 160)] + [("salt", r) for r in (10, 30, 70)] + [("fe", r) for r in (2, 6, 18, 45)] \
    + [("w", r) for r in (0.6, 1.2, 2.5, 5)] + [("ore", r) for r in (1.5, 4, 10, 25)] + [("uo2", r) for r in (0.5, 2)] + [("lyso", r) for r in (3, 8)] + [("glaze", r) for r in (0.15, 0.4, 1)] \
    + [("concrete", r) for r in (50, 150, 400)]
SHELLS = [("plastic", t) for t in (1, 3, 8, 20, 50)] + [("water", t) for t in (15, 50, 110, 200)] + [("glass", t) for t in (2, 6, 20)] + [("al", t) for t in (0.5, 2, 6, 15)] \
    + [("fe", t) for t in (0.4, 1, 2.5, 6, 15, 35)] + [("cu", t) for t in (0.5, 2)] + [("pb", t) for t in (0.15, 0.5, 1.2, 3, 7, 15, 30)] + [("concrete", t) for t in (30, 100, 200)]
# Several photons at once and close sources: the energies add up in the crystal
SUMMING = ("Lu-176", "Co-60", "Na-22", "Ba-133", "Eu-152", "Eu-154", "Cs-134", "Se-75", "In-111", "Ir-192", "Y-88", "Bi-207", "Ac-228", "Bi-214", "Pb-214",
           "Tl-208", "Bi-212", "Sb-125", "Sb-124", "Ag-110m", "Ta-182", "Ti-44", "Sc-44", "Sc-46", "Ho-166m", "F-18", "Ga-68", "Zr-89", "I-124", "I-125", "Rb-82",
           "Br-82", "Hf-181", "Np-239", "U-235", "Th-231", "Cd-109", "Co-57", "I-131", "I-132", "La-140", "Ce-139", "Sn-113", "Cs-136", "Yb-169", "Gd-153",
           "W-187", "Pa-233", "Cm-243", "Lu-177", "Ga-67", "I-123", "Tl-201", "Ra-223", "Th-227", "Hg-203", "Co-58", "Fe-59", "Np-237")
ALBEDOS = ["water", "concrete", "soil", "fe", "pb"]
WALLS = [("concrete", 200), ("water", 20), ("water", 60), ("water", 200), ("soil", 400), ("fe", 1.5), ("fe", 15), ("al", 5), ("pb", 5)]   # water: also wood
WALL_PHOTONS = 6000
HEAVY = ["w", "uo2", "ore", "glaze", "lyso"]     # samples whose own X-rays can be seen
SHOWERS = {20: 40000, 100: 24000, 1000: 2400}   # energy in MeV of the photon that starts the shower: how many of them


def jobs():
    for det, side in (("csi", 14), ("csi", 10), ("gagg", 10)):
        for way in ("iso", "front"):
            for part in range(4):  # several seeds, added later
                yield f"det_{det}{side}_{way}_{part}", ["det", det, side, way, 20000]
    for name, nuc in NUCLIDES.items():
        for m in ("water", "glass", "fe", "pb"):
            yield f"decay_{name}_{m}", ["decay", m, nuc[0], nuc[1], nuc[2] if len(nuc) > 2 else 0, 300000 if m == "glass" else 120000]
    for window in (1.0, 1.6, 2.4):
        for side in (14, 10):
            yield f"beta_{window}_{side}", ["beta", window, side, 5000]
    for m, r in SPHERES:
        yield f"sphere_{m}_{r}", ["sphere", m, r, 6000]
    for m, t in SHELLS:
        yield f"shell_{m}_{t}", ["shell", m, t, 6000]
    for m in ALBEDOS:
        yield f"albedo_{m}", ["albedo", m, 5000]
    for name in SUMMING:
        nuc = NUCLIDES[name]
        for det, side in (("csi", 14), ("csi", 10)):
            yield f"close_{name}_{side}", ["close", det, side, nuc[0], nuc[1], nuc[2] if len(nuc) > 2 else 0, 500000]
    for m in HEAVY:
        yield f"xray_{m}", ["xray", m, 4000]
    for energy, n in SHOWERS.items():
        yield f"shower_{energy}", ["shower", "atmosphere", energy, n]
    for m, t in WALLS:
        for way in ("iso", "normal"):   # a source on the wall, or far from it
            yield f"wall_{m}_{t}_{way}", ["wall", m, t, way, WALL_PHOTONS]


def run(job):
    i, (name, args) = job
    path = os.path.join(OUT, name + ".bin")
    if os.path.exists(path):
        return
    code = subprocess.run(["build/gnmc", *map(str, args), str(1000 + i), path + ".tmp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    if code == 0:
        os.replace(path + ".tmp", path)
    else:
        print("FAILED", name, code, flush=True)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    todo = list(enumerate(jobs()))
    print(len(todo), "jobs")
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(run, todo))
    print("done", flush=True)
