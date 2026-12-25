"""
Simulator of Radiacode spectra for the training, on the GPU.

It starts from first principles and has not been adjusted to any real spectrum. Geant4 (training/physics) gives, in
training/physics.npz, the photons and electrons that each nuclide emits, what happens to them in many materials and
thicknesses, and how three crystals respond: CsI(Tl) of 14 mm (Radiacode 110) and 10 mm (101, 102, 103), and GAGG of
10 mm (103G). Here those pieces are combined at random into scenes: a sample of some material, perhaps behind a shield,
near a table and inside a room, measured by one of the detectors, over the natural background of that room.

Each spectrum can come with the background that the user measured before, which is not exactly the one under the sample.
"""
import math
import os
import random
from dataclasses import dataclass

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PHYSICS = os.path.join(HERE, "physics.npz")
CHANNELS = 1024
GROUP = 16                # spectra of a batch that share the detector and its resolution
DETECTORS = 3
# (mean of the resolution at 662 keV in %, spread, background in counts per second, share of the spectra)
DETECTOR_SPECS = ((8.4, 0.6, 16.0, 0.45), (9.0, 0.9, 6.5, 0.35), (7.4, 0.5, 7.5, 0.20))
# Light per keV of the peaks, relative to the one of 662 keV: `gnmc det` puts the peaks on a scale without this effect
LIGHT = {
    "csi": ((16, 1.200), (20, 1.191), (28, 1.172), (33, 1.162), (42, 1.167), (55, 1.160), (70, 1.144), (93, 1.119), (122, 1.095), (150, 1.078),
            (186, 1.062), (239, 1.046), (295, 1.035), (352, 1.026), (511, 1.010), (662, 1.0), (911, 0.989), (1332, 0.979), (1764, 0.974), (2614, 0.969)),
    "gagg": ((16, 0.760), (20, 0.789), (28, 0.831), (38, 0.865), (46, 0.883), (52, 0.870), (55, 0.868), (70, 0.880), (93, 0.902), (122, 0.924),
             (150, 0.939), (186, 0.952), (239, 0.965), (295, 0.974), (352, 0.981), (511, 0.993), (662, 1.0), (911, 1.008), (1332, 1.015), (1764, 1.018),
             (2614, 1.022)),
}
KNOWN_PEAKS = (59.5, 121.8, 238.6, 351.9, 583.2, 609.3, 661.7, 911.2, 1120.3, 1173.2, 1332.5, 1460.8, 1764.5, 2614.5)   # to calibrate with, keV

# ------------------------------------------------------------------
# Classes: the network has one output for each
# ------------------------------------------------------------------
# Names in Spanish because that is how the network stores them; the app translates them (see gammanet/i18n.py).
TH232, RA226, U238, PURIFIED = "Serie Th-232", "Serie Ra-226", "Serie U-238", "Uranio purificado (sin Ra)"
FRESH, OLD, ACTIVATION = "Fallout (Fisión reciente)", "Fallout (Fisión persistente)", "Activación / Material fisible"
POSITRON, BETA, UNKNOWN = "Emisor de positrones (F-18)", "Emisor beta puro (Sr-90)", "Emisor gamma desconocido"
ACTINIUM = {"Pa-231": 1, "Th-227": 1, "Ra-223": 1, "Rn-219": 1, "Pb-211": 1, "Bi-211": 1, "Tl-207": 1}

# Nuclides of the classes that are just one, with daughters in equilibrium
SINGLE = {
    "K-40": {"K-40": 1}, "Be-7": {"Be-7": 1}, "Lu-176": {"Lu-176": 1}, "Am-241": {"Am-241": 1}, "Cd-109": {"Cd-109": 1},
    "Co-57": {"Co-57": 1}, "Ba-133": {"Ba-133": 1}, "Cs-137": {"Cs-137": 1}, "Cs-134": {"Cs-134": 1}, "Co-60": {"Co-60": 1},
    "Na-22": {"Na-22": 1}, "Eu-152": {"Eu-152": 1}, "Mn-54": {"Mn-54": 1}, "Zn-65": {"Zn-65": 1}, "Ir-192": {"Ir-192": 1},
    "Se-75": {"Se-75": 1}, "I-131": {"I-131": 1}, "Tc-99m": {"Tc-99m": 1}, "Tl-201": {"Tl-201": 1}, "Sm-153": {"Sm-153": 1},
    "I-123": {"I-123": 1}, "Ga-67": {"Ga-67": 1}, "In-111": {"In-111": 1}, "Lu-177": {"Lu-177": 1},
}
# Not in the list of classes: the network has to say that there is something else, without naming it
STRANGERS = {
    "Y-88": {"Y-88": 1}, "Bi-207": {"Bi-207": 1}, "Sr-85": {"Sr-85": 1}, "Ce-139": {"Ce-139": 1}, "Sn-113": {"Sn-113": 1},
    "Hg-203": {"Hg-203": 1}, "Sb-124": {"Sb-124": 1}, "Sc-46": {"Sc-46": 1}, "Fe-59": {"Fe-59": 1}, "Co-58": {"Co-58": 1},
    "Cr-51": {"Cr-51": 1}, "Ag-110m": {"Ag-110m": 1}, "Ta-182": {"Ta-182": 1}, "W-187": {"W-187": 1}, "Au-198": {"Au-198": 1},
    "Br-82": {"Br-82": 1}, "Tm-170": {"Tm-170": 1}, "Yb-169": {"Yb-169": 1}, "Gd-153": {"Gd-153": 1}, "Ti-44": {"Ti-44": 1, "Sc-44": 1},
    "Ho-166m": {"Ho-166m": 1}, "Np-237": {"Np-237": 1, "Pa-233": 1}, "Cm-243": {"Cm-243": 1}, "Hf-181": {"Hf-181": 1},
    "Np-239": {"Np-239": 1}, "Eu-154": {"Eu-154": 1}, "Eu-155": {"Eu-155": 1}, "I-125": {"I-125": 1}, "Re-188": {"Re-188": 1},
    "Ho-166": {"Ho-166": 1}, "Zr-89": {"Zr-89": 1}, "I-124": {"I-124": 1}, "Ra-223": {k: v for k, v in ACTINIUM.items() if k not in ("Pa-231", "Th-227")},
    "Xe-133": {"Xe-133": 1}, "Pb-210": {"Pb-210": 1, "Bi-210": 1},
}
INVENTED = 16             # nuclides with random lines, different in each scene, so that "unknown" is not just this list
INVENTED_SHARE = 0.5      # of the unknown sources
LABELS = sorted([*SINGLE, TH232, RA226, U238, PURIFIED, "U-235", FRESH, OLD, ACTIVATION, POSITRON, BETA, UNKNOWN])

# Fission products: half-life in days and cumulative yield in % (U-235, thermal neutrons). Np-239 comes from neutron
# capture in U-238, about as much as a fission product of high yield
FISSION = {
    "I-131": (8.02, 2.9), "Te-132": (3.2, 4.3), "I-132": (3.2, 4.3), "I-133": (0.87, 6.7), "Mo-99": (2.75, 6.1), "Ba-140": (12.75, 6.2),
    "La-140": (12.75, 7.1), "Xe-133": (5.25, 6.7), "Ru-103": (39.2, 3.0), "Ce-141": (32.5, 5.9), "Zr-95": (64.0, 6.5), "Nb-95": (64.0, 9.0),
    "Nd-147": (11.0, 2.25), "Ce-143": (1.38, 5.95), "Np-239": (2.36, 20.0), "Y-91": (58.5, 5.8), "Cs-136": (13.0, 0.3), "Cs-137": (11000.0, 6.2),
}
OLD_FISSION = {"Cs-137": 1.0, "Cs-134": 0.6, "Zr-95": 0.8, "Nb-95": 1.2, "Ru-106": 0.6, "Rh-106": 0.6, "Ce-144": 0.9, "Pr-144": 0.9, "Sb-125": 0.25,
               "Ru-103": 0.4, "Sr-90": 0.6, "Y-90": 0.6}
# Classes that contain others: they never go together in a spectrum
CONFLICTS = {
    U238: (RA226, PURIFIED, "U-235"), PURIFIED: (RA226, "U-235"), RA226: ("U-235",), OLD: (FRESH, "Cs-137", "Cs-134", BETA),
    FRESH: ("I-131", "Tc-99m"), ACTIVATION: ("Co-60", "Mn-54", "Eu-152", "Am-241", "U-235"),
}
ACTIVATED = ("Co-60", "Mn-54", "Eu-152", "Eu-154", "U-235", "Am-241", "Pu-239")

# ------------------------------------------------------------------
# Samples: materials and sizes in mm, and which one emits the bremsstrahlung (see MATRICES in tables.py)
# ------------------------------------------------------------------
SAMPLES = {
    "point": (None, 0), "glass": ("glass", 1), "rock": ("rock", 1), "soil": ("soil", 1), "water": ("water", 0), "salt": ("salt", 1),
    "fe": ("fe", 2), "w": ("w", 3), "ore": ("ore", 3), "uo2": ("uo2", 3), "lyso": ("lyso", 3), "glaze": ("glaze", 3),
}
KINDS = list(SAMPLES)
# How likely each kind of sample is for each class; the rest use DEFAULT_KINDS. "point" is also any thin layer, and "glaze"
# the red one of old ceramics, with lead
DEFAULT_KINDS = {"point": 6, "glass": 1, "rock": 0.5, "soil": 1, "water": 2, "fe": 1}
MEDICAL = {"point": 3, "water": 5, "glass": 0.5}
CLASS_KINDS = {
    "K-40": {"salt": 5, "water": 3, "rock": 2, "soil": 1, "point": 0.3}, "Lu-176": {"lyso": 5, "point": 1}, "Be-7": {"point": 2, "water": 2, "soil": 1},
    TH232: {"w": 3, "glass": 2, "rock": 3, "soil": 1, "point": 3, "ore": 0.7, "fe": 0.3}, RA226: {"point": 5, "glass": 2, "rock": 3, "soil": 1, "water": 0.7, "fe": 0.5},
    U238: {"ore": 4, "rock": 4, "uo2": 1, "soil": 0.7, "glass": 1}, PURIFIED: {"glass": 6, "point": 3, "glaze": 4, "uo2": 3, "ore": 1, "rock": 1},
    "U-235": {"uo2": 4, "ore": 1, "glass": 1, "point": 1}, "Co-60": {"point": 5, "fe": 3, "water": 0.5, "soil": 0.5},
    "Cs-137": {"point": 6, "glass": 1, "rock": 0.5, "soil": 2.5, "water": 3, "fe": 1},   # also in soil, mushrooms and other food
    FRESH: {"point": 3, "soil": 2, "water": 2}, OLD: {"point": 2, "soil": 4, "water": 2}, BETA: {"point": 4, "glass": 1, "water": 1, "fe": 1},
    **{k: MEDICAL for k in ("Tc-99m", "Tl-201", "Sm-153", "I-123", "Ga-67", "In-111", "Lu-177", "I-131", POSITRON)},
}
LARGE = ("rock", "soil", "water", "salt")   # samples of several centimetres, which change the background that reaches the detector
DENSITY = {"glass": 2.5, "rock": 2.6, "soil": 1.6, "water": 1.0, "salt": 1.2, "fe": 7.9, "w": 19.3, "ore": 4.0, "uo2": 8.0, "lyso": 7.1, "glaze": 4.0}   # g/cm3
ELECTRON_KEV = 30.0       # width of the bins of the electrons

NET_BINS, NET_MIN, NET_MAX = 512, 15.0, 2850.0   # axis of the network, in sqrt(E): see gammanet/network.py


@dataclass
class Batch:
    counts: torch.Tensor        # [n, 1024], the channels of the device
    energies: torch.Tensor      # [n, 1025], their edges according to the device
    background: torch.Tensor    # [n, 1024], raw counts of the background that the user has loaded
    factor: torch.Tensor        # [n], time of the sample / time of the background; 0 without background
    labels: torch.Tensor        # [n, classes]
    share: torch.Tensor         # [n, classes], fraction of the counts that each class gives
    detector: torch.Tensor      # [n]
    excess: torch.Tensor        # [n], counts of the sources over those of the background


class Simulator:
    def __init__(self, device, seed: int, scenes: int = 40, backgrounds: int = 192, path: str = PHYSICS):
        self.device = torch.device(device)
        self.gen, self.random = torch.Generator(device=self.device).manual_seed(seed), random.Random(seed)
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)
        self.edges = t(data["edges"])
        self.centres = (self.edges[1:] + self.edges[:-1]) / 2
        self.bins = len(self.centres)
        self.response = t(data["detectors"])                     # detector, (any direction, front), input, output
        self.peaks = torch.diagonal(self.response, dim1=2, dim2=3)   # photons that leave all their energy
        self.direct = t(data["direct"])
        self.scattered = t(data["scattered"]) / t(data["operator_photons"])[:, None, None]
        self.op = {name: i for i, name in enumerate(data["operators"])}
        self.nuclides = {name: i for i, name in enumerate(data["nuclides"])}
        for i in range(INVENTED):
            self.nuclides[f"invented {i}"] = len(self.nuclides)
        self.photons = t(data["photons"]).transpose(0, 1)        # matrix, nuclide, bin
        self.electrons, self.beta, self.showers = t(data["electrons"]), t(data["beta"]), t(data["showers"])
        nothing = torch.zeros(INVENTED, self.electrons.shape[1], device=self.device)
        self.electrons = torch.cat([self.electrons, nothing])
        self.summing = torch.zeros(2, len(self.nuclides), self.bins, device=self.device)   # photons that arrive together
        for i, name in enumerate(data["summing_nuclides"]):
            self.summing[:, self.nuclides[name]] = t(data["summing"][:, i])
        # Photons that come back from a wall: [wall, source (on it, far), detector (beside it, far), input, output]
        self.walls = {str(name): i for i, name in enumerate(data["walls"])}
        self.reflected = t(data["reflected"]) / float(data["wall_photons"])
        self.x_rays = {name: self.electrons @ x for name, x in zip(data["heavy"], t(data["x_rays"]))}   # of the sample, by its electrons
        self.sizes = {}
        for name in self.op:
            kind, _, rest = name.partition("_")
            material, _, size = rest.rpartition("_") if kind != "albedo" else (rest, "", "")
            if size:
                self.sizes.setdefault((kind, material), []).append(float(size))
        self.sizes = {k: sorted(v) for k, v in self.sizes.items()}
        self.names = {(k, m, s): f"{k}_{m}_{s:g}" for (k, m), v in self.sizes.items() for s in v}
        self.labels = LABELS
        self.index = {label: i for i, label in enumerate(LABELS)}
        self.conflicts = torch.eye(len(LABELS), dtype=torch.bool, device=self.device)
        for label, others in CONFLICTS.items():
            for other in others:
                i, j = self.index[label], self.index[other]
                self.conflicts[i, j] = self.conflicts[j, i] = True
        self._recipes()
        self._resolutions()
        self._calibrations(seed)
        self.scenes_per_kind, self.n_backgrounds = scenes, backgrounds
        shape = (DETECTORS, len(KINDS), scenes, len(self.nuclides), self.bins)
        self.pool = torch.zeros(shape, device=self.device)
        self.bg_pool = torch.zeros((DETECTORS, backgrounds, 2, 5, self.bins), device=self.device)
        self.bg_shielded = torch.zeros((DETECTORS, backgrounds), dtype=torch.bool, device=self.device)
        self.refresh(all_of_them=True)

    # --- Random numbers ---
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * self._rand(*(n if isinstance(n, tuple) else (n,)))

    def _logu(self, n, lo, hi):
        return torch.exp(self._u(n, math.log(lo), math.log(hi)))

    def _choice(self, n, weights):
        w = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        return torch.multinomial(w, n, replacement=True, generator=self.gen)

    # ------------------------------------------------------------------
    # Scenes: from the decays to the energy left in the crystal
    # ------------------------------------------------------------------
    def _operator(self, kind, material, n, smallest=0.0):
        """`n` random sizes of a kind of operator, between the ones that were computed: (direct, scattered, size)."""
        sizes = [size for size in self.sizes[(kind, material)] if size >= smallest]
        idx = torch.tensor([self.op[self.names[(kind, material, s)]] for s in sizes], device=self.device)
        if len(sizes) == 1:
            i = idx[torch.zeros(n, dtype=torch.long, device=self.device)]
            return self.direct[i], self.scattered[i], torch.full((n,), sizes[0], device=self.device)
        x = self._rand(n) * (len(sizes) - 1)
        lo = x.floor().long().clamp(max=len(sizes) - 2)
        w = (x - lo)[:, None]
        a, b = idx[lo], idx[lo + 1]
        direct = torch.exp((1 - w) * torch.log(self.direct[a] + 1e-7) + w * torch.log(self.direct[b] + 1e-7))
        size = torch.tensor(sizes, device=self.device)
        size = size[lo] ** (1 - w[:, 0]) * size[lo + 1] ** w[:, 0]
        return direct, (1 - w[..., None]) * self.scattered[a] + w[..., None] * self.scattered[b], size

    @staticmethod
    def _apply(spectra, operator, share=None):
        """spectra [scene, row, bin] through (direct [scene, bin], scattered [scene, bin, bin], ...)."""
        direct, scattered = operator[:2]
        out = torch.bmm(spectra, scattered)
        return spectra * direct[:, None] + (out if share is None else out * share[:, None, None])

    WALLS = {"concrete_200": 3, "water_20": 3, "water_60": 1.5, "water_200": 1.5, "soil_400": 1, "fe_1.5": 1.5, "fe_15": 0.7, "al_5": 0.7, "pb_5": 0.4}

    def _reflection(self, n):
        """Photons that come back from what is behind, as a fraction of those that arrive straight: [n, input, output]."""
        wall = torch.tensor([self.walls[name] for name in self.WALLS], device=self.device)[self._choice(n, list(self.WALLS.values()))]
        source, detector = (self._rand(n) < 0.5).long(), (self._rand(n) < 0.65).long()   # 1 is far
        return self.reflected[wall, source, detector]

    def _window(self, n):
        """What is in front of the crystal besides the case: attenuation of each energy."""
        def layer(material, unit, thickness):
            mu = -torch.log(self.direct[self.op[f"shell_{material}_{unit:g}"]] + 1e-7) / unit
            return thickness[:, None] * mu[None]
        plastic = self._u(n, 0.0, 3.0)
        al = self._u(n, 0.0, 0.8) * (self._rand(n) < 0.4)
        cu = self._u(n, 0.0, 0.12) * (self._rand(n) < 0.25)   # through the board
        return torch.exp(-layer("plastic", 1, plastic) - layer("al", 0.5, al) - layer("cu", 0.5, cu))

    def _detect(self, spectra, detector, front):
        """Energy left in the crystal: `front` is the share of photons that come from the front."""
        response, peaks, share = self.response[detector], self.peaks[detector], torch.stack([1 - front, front], 1)
        out = torch.bmm(spectra, response[:, 0]) * share[:, :1, None] + torch.bmm(spectra, response[:, 1]) * share[:, 1:, None]
        # A real crystal does not collect all the light equally: the peaks may be a little larger or smaller than in Geant4
        error = torch.linspace(-1.0, 1.0, self.bins, device=self.device) * 0.05 * self._randn(len(spectra), 1)
        error = torch.exp(error + 0.08 * self._randn(len(spectra), 1)) - 1
        return out + spectra * ((peaks * share[..., None]).sum(1) * error)[:, None]

    SHIELDS = {("plastic",): 3.0, ("glass",): 1.0, ("al",): 1.5, ("fe",): 2.0, ("pb",): 1.5, ("water",): 1.0, ("concrete",): 0.4, ("cu",): 0.4}

    OWN_X_RAYS = {"w": (57.0, 69.6), "glaze": (72.0, 88.0), "lyso": (52.0, 64.0), "ore": (93.5, 116.0), "uo2": (93.5, 116.0)}   # keV

    def _invented(self, n: int):
        """Photons of nuclides that do not exist, with one to six lines: [n, INVENTED, bin]."""
        lines = 6
        x = self._u((n, INVENTED, lines), math.sqrt(35.0), math.sqrt(2000.0))
        x0, x1 = math.sqrt(float(self.edges[0])), math.sqrt(float(self.edges[-1]))
        k = ((x - x0) / (x1 - x0) * self.bins).long()
        number = torch.randint(1, lines + 1, (n, INVENTED, 1), generator=self.gen, device=self.device)
        strength = torch.exp(1.2 * self._randn(n, INVENTED, lines)) * (torch.arange(lines, device=self.device) < number)
        return torch.zeros(n, INVENTED, self.bins, device=self.device).scatter_add_(2, k, strength)

    @torch.no_grad()
    def _source_scenes(self, detector: int, kind: int, n: int):
        """Energy left by each nuclide, per decay: [n, nuclide, bin]."""
        material, matrix = SAMPLES[KINDS[kind]]
        spectra = torch.cat([self.photons[matrix][None].expand(n, -1, -1), self._invented(n)], 1)
        if material in self.x_rays:
            spectra = spectra + self.x_rays[material][None] * self._logu(n, 0.7, 2.0)[:, None, None]
        if material:
            sphere = self._operator("sphere", material, n)
            spectra = self._apply(spectra, sphere)
        if material in self.OWN_X_RAYS:   # they only come out of the surface, so they depend on the shape of the sample
            low, high = self.OWN_X_RAYS[material]
            lines = (self.centres > low) & (self.centres < high)
            spectra = torch.where(lines, spectra * self._logu(n, 0.7, 2.2)[:, None, None], spectra)
        shielded = self._rand(n) < 0.42
        if shielded.any():
            i = torch.nonzero(shielded).ravel()
            which = self._choice(len(i), list(self.SHIELDS.values()))
            for k, (name,) in enumerate(self.SHIELDS):
                j = i[which == k]
                if len(j):
                    spectra = spectra.clone() if not material else spectra
                    spectra[j] = self._apply(spectra[j], self._operator("shell", name, len(j)), self._u(len(j), 0.3, 1.0))
        # Table, hand, floor and walls: photons that come back
        near = torch.tensor([self.op[f"albedo_{m}"] for m in ("water", "concrete", "soil", "fe", "pb")], device=self.device)
        albedo = self.scattered[near[self._choice(n, [4, 3, 1, 1, 0.3])]]
        back = torch.bmm(spectra, albedo) * self._logu(n, 0.02, 0.5)[:, None, None]
        back = back + torch.bmm(back, albedo) * self._u(n, 0.0, 0.8)[:, None, None]
        # What is just behind the source, and just behind the detector. When they are not together, only the photons that
        # turn back reach it, all of them with almost the same energy: a hump that can be as high as a peak
        for how_often in (0.7, 0.6):
            wall = self._reflection(n) * self._logu(n, 0.05, 1.0)[:, None, None] * (self._rand(n) < how_often)[:, None, None]
            back = back + torch.bmm(spectra, wall)
        det = torch.full((n,), detector, device=self.device)
        window = self._window(n)[:, None]
        direct = self._detect(spectra * window, det, self._u(n, 0.3, 1.0))
        if KINDS[kind] in ("point", "glass", "lyso", "glaze"):   # against the detector, photons of the same decay add up
            close = self._rand(n) * (self._rand(n) < 0.6) * ~shielded
            summed = self.summing[0 if detector == 0 else 1][None] * direct.sum(2, keepdim=True)
            direct = (direct + close[:, None, None] * summed).clamp(min=0.0)
        out = direct + self._detect(back * window, det, torch.zeros(n, device=self.device))
        # Electrons that come out of a bare sample and go through the case: more than photons if a wide one touches it
        near = self._logu(n, 0.06, 3.0) * (~shielded & (self._rand(n) < 0.85))
        spectrum = self.electrons[None].expand(n, -1, -1)
        if material:   # only those of the outer layer come out, and most of them slower than they were
            energy = torch.arange(1, self.electrons.shape[1] + 1, device=self.device, dtype=torch.float32)
            mev = (energy - 0.5) * ELECTRON_KEV / 1000.0
            reach = 0.412 * mev ** (1.265 - 0.0954 * torch.log(mev))   # g/cm2, Katz and Penfold
            out_of = 1.0 / (1.0 + 4.0 * sphere[2][:, None] / 10.0 * DENSITY[material] / (3.0 * reach))
            leaving = spectrum * out_of[:, None]
            slowed = torch.flip(torch.cumsum(torch.flip(leaving * (1 - out_of[:, None]) / energy, [2]), 2), [2])
            spectrum = leaving * out_of[:, None] + slowed
        # A bag, a glaze or a thicker case take a little more energy from them, up to 0.6 MeV
        lost = (self._u(n, 0.0, 600.0 / ELECTRON_KEV) * (self._rand(n) < 0.6)).long()[:, None, None]
        after = torch.arange(spectrum.shape[2], device=self.device) + lost
        spectrum = torch.nn.functional.pad(spectrum, (0, 1)).gather(2, after.clamp(max=spectrum.shape[2]).expand_as(spectrum))
        beta = self.beta[0 if detector == 0 else 1][self._choice(n, [1, 1, 1])]
        distance = 1.2 + 0.26 + 0.16 + (0.7 if detector == 0 else 0.5)   # cm, as in the mode "beta" of gnmc.cc
        out = out + torch.bmm(spectrum, beta) * (near * 0.5 * 4 * math.pi * distance ** 2)[:, None, None]
        return out

    def _background_scenes(self, detector: int, n: int):
        """Energy left by K-40, the uranium series, the thorium series, the radon of the air and cosmic rays, without and with
        a large sample beside the detector: [n, 2, 5, bin]. Also whether the detector is inside a shield."""
        nuc = self.nuclides
        glass = self.photons[1]
        rows = torch.zeros(n, 5, self.bins, device=self.device)
        rows[:, 0] = glass[nuc["K-40"]]
        loss = self._u(n, 0.6, 1.0)[:, None]
        radium = glass[nuc["Pb-214"]] + glass[nuc["Bi-214"]] + glass[nuc["Pb-210"]] + glass[nuc["Bi-210"]]
        uranium = glass[nuc["Th-234"]] + glass[nuc["U-234"]] + glass[nuc["Ra-226"]] + 0.046 * (glass[nuc["U-235"]] + glass[nuc["Th-231"]])
        rows[:, 1] = uranium[None] + loss * radium[None]
        thorium = sum(glass[nuc[k]] for k in ("Ac-228", "Th-228", "Ra-224", "Pb-212", "Bi-212")) + 0.3594 * glass[nuc["Tl-208"]]
        rows[:, 2] = thorium[None]
        # Photons of the showers of cosmic rays, as they are deep in the atmosphere, with the annihilation of positrons
        e, width = self.centres[None], (self.edges[1:] - self.edges[:-1])[None]
        mix = self._rand(n, len(self.showers))
        shower = (mix / mix.sum(1, keepdim=True)) @ self.showers * (e / 511.0) ** self._u(n, -0.3, 0.3)[:, None]
        shower[:, int((self.edges < 511.0).sum()) - 1] *= self._logu(n, 0.7, 2.0)
        out = torch.zeros_like(rows)
        walls = self._choice(n, [5, 2, 2])
        for k, (name, thinnest) in enumerate((("concrete", 100.0), ("rock", 30.0), ("soil", 150.0))):
            j = torch.nonzero(walls == k).ravel()
            if len(j):
                out[j] = self._apply(rows[j], self._operator("sphere", name, len(j), thinnest))
        out[:, 4] = shower
        air = 0.6 * (self.photons[0][nuc["Pb-214"]] + self.photons[0][nuc["Bi-214"]])
        out[:, 3] = air
        albedo_ids = torch.tensor([self.op[f"albedo_{m}"] for m in ("concrete", "soil", "water")], device=self.device)
        albedo = self.scattered[albedo_ids[self._choice(n, [5, 2, 1.5])]]
        closed = torch.where(self._rand(n) < 0.75, self._u(n, 0.6, 1.0), self._u(n, 0.05, 0.6))[:, None, None]   # room or open air
        wave = out.clone()
        wave[:, 3] = air / 0.6
        for _ in range(6):   # from wall to wall
            wave = torch.bmm(wave, albedo) * closed
            out = out + wave
        # Furniture, people, wood, plaster, partitions: matter that hardly emits, between the walls and the detector
        for material, how_often in (("water", 0.75), ("concrete", 0.35)):
            j = torch.nonzero(self._rand(n) < how_often).ravel()
            if len(j):
                out[j] = self._apply(out[j], self._operator("shell", material, len(j)), self._u(len(j), 0.7, 1.0))
        sample = self._choice(n, [5, 3, 1])
        shielded = self._rand(n) < 0.08   # inside a lead box
        if shielded.any():
            j = torch.nonzero(shielded).ravel()
            out[j] = self._apply(out[j], self._operator("shell", "pb", len(j), 5.0))
        det = torch.full((n,), detector, device=self.device)
        front, window = torch.zeros(n, device=self.device), self._window(n)[:, None]
        deposit = self._detect(out * window, det, front)
        # With a sample of a few centimetres beside the detector, part of the photons go through it, and some of those that
        # would not arrive turn back in it. In light materials most of them survive with less energy
        through, back = torch.zeros_like(out), torch.zeros_like(out)
        for k, (material, wall) in enumerate((("water", "water_60"), ("concrete", "soil_400"), ("fe", "fe_15"))):
            j = torch.nonzero(sample == k).ravel()
            if len(j):
                through[j] = self._apply(out[j], self._operator("shell", material, len(j)))
                back[j] = out[j] @ self.reflected[self.walls[wall], 0, 0]
        with_sample = 0.5 * out + 0.5 * through + back * self._u(n, 0.1, 0.3)[:, None, None]
        with_sample = self._detect(with_sample * window, det, front)
        # Of the showers, also charged particles and photons of more energy, that leave a wide continuum
        particles = torch.exp(-e / self._logu(n, 800.0, 6000.0)[:, None]) * width
        share = self._logu(n, 0.01, 0.5)[:, None]
        particles, photons = share * particles / particles.sum(1, keepdim=True), deposit[:, 4].sum(1, keepdim=True)
        for spectrum in (deposit, with_sample):
            spectrum[:, 4] = (1 - share) * spectrum[:, 4] / photons + particles
        return torch.stack([deposit, with_sample], 1), shielded

    def refresh(self, all_of_them=False, scenes=6):
        """Replace some scenes with new ones, so that the training never runs out of them."""
        if all_of_them:
            for d in range(DETECTORS):
                for k in range(len(KINDS)):
                    for i in range(0, self.scenes_per_kind, 20):
                        m = min(20, self.scenes_per_kind - i)
                        self.pool[d, k, i:i + m] = self._source_scenes(d, k, m)
                for i in range(0, self.n_backgrounds, 32):
                    m = min(32, self.n_backgrounds - i)
                    self.bg_pool[d, i:i + m], self.bg_shielded[d, i:i + m] = self._background_scenes(d, m)
            return
        self._new_recipes(self.random.randrange(len(LABELS)))
        d, k = self.random.randrange(DETECTORS), self.random.randrange(len(KINDS))
        i = torch.randperm(self.scenes_per_kind, generator=self.gen, device=self.device)[:scenes]
        self.pool[d, k, i] = self._source_scenes(d, k, len(i))
        i = torch.randperm(self.n_backgrounds, generator=self.gen, device=self.device)[:scenes]
        self.bg_pool[d, i], self.bg_shielded[d, i] = self._background_scenes(d, len(i))

    # ------------------------------------------------------------------
    # Recipes: proportions of the nuclides of each class
    # ------------------------------------------------------------------
    WIDTH = 24       # largest number of nuclides in a class
    RECIPES = 128    # of each class, renewed continuously

    def _recipes(self):
        self.simple = {k: self._row(v) for k, v in SINGLE.items()}
        self.strangers = [self._row(v) for v in STRANGERS.values()]
        self.kind_weights = torch.zeros(len(LABELS), len(KINDS), device=self.device)
        for label in LABELS:
            for kind, w in CLASS_KINDS.get(label, DEFAULT_KINDS).items():
                self.kind_weights[self.index[label], KINDS.index(kind)] = w
        shape = (len(LABELS), self.RECIPES, self.WIDTH)
        self.recipe_ids = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.recipe_weights = torch.zeros(shape, device=self.device)
        self.by_counts = torch.zeros(len(LABELS), dtype=torch.bool, device=self.device)
        for label in range(len(LABELS)):
            self._new_recipes(label)

    def _new_recipes(self, label: int):
        self.recipe_ids[label], self.recipe_weights[label], self.by_counts[label] = self._mixture(LABELS[label], self.RECIPES)

    def _row(self, activities):
        ids = torch.zeros(self.WIDTH, dtype=torch.long, device=self.device)
        weights = torch.zeros(self.WIDTH, device=self.device)
        for i, (name, w) in enumerate(activities.items()):
            ids[i], weights[i] = self.nuclides[name], w
        return ids, weights

    def _mixture(self, label: str, n: int):
        """(nuclides [n, WIDTH], activities [n, WIDTH], whether they are shares of counts) of `n` samples of a class."""
        dev = self.device
        if label in self.simple:
            ids, w = self.simple[label]
            return ids.expand(n, -1), w.expand(n, -1), False
        names, columns = [], []

        def add(name, activity):
            names.append(name)
            columns.append(activity if torch.is_tensor(activity) else torch.full((n,), float(activity), device=dev))

        counts = False
        if label == TH232:
            thoron = self._u(n, 0.7, 1.0)
            # Purified thorium (rods, mantles) loses its Ra-228, which takes years to grow back
            actinium = torch.where(self._rand(n) < 0.6, self._u(n, 0.9, 1.1), self._u(n, 0.0, 1.3))
            only_air = self._rand(n) < 0.06   # daughters of the thoron of the air, on a filter
            add("Ac-228", torch.where(only_air, 0.0, actinium))
            for name in ("Th-228", "Ra-224"):
                add(name, torch.where(only_air, 0.0, 1.0))
            for name, f in (("Pb-212", 1.0), ("Bi-212", 1.0), ("Tl-208", 0.3594)):
                add(name, f * thoron)
        elif label in (RA226, U238, PURIFIED, "U-235"):
            radon = torch.where(self._rand(n) < 0.3, self._u(n, 0.2, 1.0), self._u(n, 0.8, 1.0))
            old = self._u(n, 0.0, 1.0)
            if label != RA226:
                enriched = {U238: 0.046, PURIFIED: None, "U-235": 1.0}[label]
                if enriched is None:   # natural or depleted
                    enriched = torch.where(self._rand(n) < 0.7, self._u(n, 0.043, 0.05), self._u(n, 0.01, 0.046))
                u238 = torch.where(self._rand(n) < 0.5, self._u(n, 0.0, 0.6), self._u(n, 0.0, 0.03)) if label == "U-235" else 1.0
                add("U-238", u238), add("Th-234", u238)
                add("U-235", enriched), add("Th-231", enriched)
                add("U-234", 20.0 if label == "U-235" else 1.0)
            if label in (RA226, U238):
                ratio = torch.exp(0.25 * self._randn(n)) if label == U238 else torch.ones(n, device=dev)
                only_air = (self._rand(n) < 0.12) & (label == RA226)   # daughters of the radon of the air: rain, filters
                add("Ra-226", torch.where(only_air, 0.0, ratio))
                add("Pb-214", ratio * radon)
                add("Bi-214", ratio * radon * torch.where(only_air, self._u(n, 0.5, 1.7), 1.0))
                lead = ratio * (radon * self._u(n, 0.7, 1.0) if label == U238 else torch.where(only_air, 0.0, old))
                add("Pb-210", lead), add("Bi-210", lead)
                if label == U238:
                    add("Th-230", 1.0)
                    for name in ACTINIUM:
                        add(name, 0.046 * ratio)
        elif label == FRESH:
            days = self._logu(n, 1.0, 60.0)
            for name, (half_life, fission_yield) in FISSION.items():
                spread = torch.exp(0.9 * self._randn(n))
                add(name, spread * fission_yield / half_life * torch.exp(-math.log(2) * days / half_life))
            names_index = {name: i for i, name in enumerate(names)}
            columns[names_index["I-132"]] = columns[names_index["Te-132"]] * self._u(n, 0.8, 1.6)
            columns[names_index["La-140"]] = columns[names_index["Ba-140"]] * self._u(n, 0.5, 1.15)
        elif label == OLD:
            for name, w in OLD_FISSION.items():
                add(name, w * torch.exp(1.0 * self._randn(n)))
            names_index = {name: i for i, name in enumerate(names)}
            for daughter, parent in (("Rh-106", "Ru-106"), ("Pr-144", "Ce-144"), ("Y-90", "Sr-90")):
                columns[names_index[daughter]] = columns[names_index[parent]]
        elif label == ACTIVATION:
            counts = True
            for name in ACTIVATED:
                add(name, torch.exp(0.9 * self._randn(n)) * (self._rand(n) < 0.85))
        elif label == POSITRON:
            which = self._choice(n, [6, 2, 2, 1])
            for i, name in enumerate(("F-18", "Ga-68", "Cu-64", "Rb-82")):
                add(name, (which == i).float())
        elif label == BETA:
            which = self._choice(n, [6, 1.5, 1.5, 1, 1])
            for i, parts in enumerate((("Sr-90", "Y-90"), ("P-32",), ("Tl-204",), ("Sr-89",), ("Bi-210",))):
                for name in parts:
                    add(name, (which == i).float())
        elif label == UNKNOWN:
            which = torch.randint(len(self.strangers), (n,), generator=self.gen, device=dev)
            made_up = self._rand(n) < INVENTED_SHARE
            slot = torch.randint(INVENTED, (n,), generator=self.gen, device=dev) + self.nuclides["invented 0"]
            ids = torch.where(made_up[:, None], slot[:, None], torch.stack([row[0] for row in self.strangers])[which])
            one = torch.nn.functional.one_hot(torch.zeros_like(slot), self.WIDTH).float()
            w = torch.where(made_up[:, None], one, torch.stack([row[1] for row in self.strangers])[which])
            return ids, w, False
        ids = torch.zeros(self.WIDTH, dtype=torch.long, device=dev)
        ids[:len(names)] = torch.tensor([self.nuclides[k] for k in names], device=dev)
        w = torch.zeros(n, self.WIDTH, device=dev)
        w[:, :len(names)] = torch.stack(columns, 1)
        return ids.expand(n, -1), w, counts

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------
    def _resolutions(self):
        """Smearing matrices for a grid of resolutions at 662 keV and of its constant part (light yield of the crystal)."""
        self.fwhm_grid = torch.arange(6.4, 14.01, 0.2)
        self.constant_grid = torch.tensor([0.0, 3.0, 5.0])
        c, e = self.centres.cpu().double(), self.edges.cpu().double()
        out = []
        for fwhm in self.fwhm_grid:
            for constant in self.constant_grid:
                k2 = float(fwhm) ** 2 - float(constant) ** 2
                relative = torch.sqrt(float(constant) ** 2 + k2 * 661.7 / c) / 100.0
                sigma = relative * c / 2.35482
                cdf = 0.5 * (1 + torch.erf((e[None] - c[:, None]) / (sigma[:, None] * math.sqrt(2))))
                out.append((cdf[:, 1:] - cdf[:, :-1]).float())
        self.smearing = torch.stack(out).to(self.device)   # combination, true bin, seen bin

    def _calibrations(self, seed, count=512, step=2.0):
        """
        What has to be added to the energies that a device shows to have the true ones: [crystal, device, energy].

        The calibration of a device is a polynomial of second degree that goes through a few known peaks. The light of the
        crystal is not proportional to the energy, so it is some keV wrong between them, and more beyond the last one.
        """
        rng = np.random.default_rng(seed)
        shown, true = np.arange(0.0, 3400.0, step), np.linspace(8.0, 3800.0, 4000)
        waves, out = np.arange(4, 21), np.empty((len(LIGHT), count, len(shown)), np.float32)
        for table, curve in zip(out, LIGHT.values()):
            energy, light = np.array(curve).T
            for row in table:
                peaks = np.zeros(1)
                while len(peaks) < 3 or peaks[0] > 250 or peaks[-1] < 1300:
                    peaks = np.sort(rng.choice(KNOWN_PEAKS, rng.integers(3, 7), replace=False))
                strength = rng.uniform(0.0, 1.2)
                pulse = lambda e: e / 1000 * (1 + strength * (np.interp(np.log(e), np.log(energy), light) - 1))
                polynomial = np.polyfit(pulse(peaks), peaks * (1 + 0.002 * rng.standard_normal(len(peaks))), 2)
                row[:] = np.interp(shown, np.maximum.accumulate(np.polyval(polynomial, pulse(true))), true) - shown
                # The electronics are not perfectly linear either: a few tenths of a percent, up and down
                phase, size = 2 * math.pi * rng.random(len(waves)), rng.standard_normal(len(waves)) / np.sqrt(waves)
                row += rng.uniform(0.0, 0.005) * shown * (size @ np.sin(math.pi * waves[:, None] * np.sqrt(shown / shown[-1]) + phase[:, None]))
        self.calibrations, self.calibration_step = torch.tensor(out, device=self.device), step

    # ------------------------------------------------------------------
    # Spectra
    # ------------------------------------------------------------------
    def _kinds(self, labels):
        """A kind of sample for each class of `labels`, of any shape."""
        return torch.multinomial(self.kind_weights[labels.ravel()], 1, generator=self.gen).view(labels.shape)

    def _compose(self, detector, labels, kinds=None):
        """Shape of one source for each row: `labels`, `detector` and perhaps `kinds` [m] -> [m, bin], normalised to 1."""
        m = len(labels)
        kinds = self._kinds(labels) if kinds is None else kinds
        scene, recipe = (torch.randint(size, (m,), generator=self.gen, device=self.device) for size in (self.scenes_per_kind, self.RECIPES))
        ids, w = self.recipe_ids[labels, recipe], self.recipe_weights[labels, recipe]
        spectra = self.pool[detector[:, None], kinds[:, None], scene[:, None], ids]   # [m, WIDTH, bin]
        w = torch.where(self.by_counts[labels, None], w / spectra.sum(2).clamp(min=1e-12), w)
        out = torch.bmm(w[:, None], spectra)[:, 0]
        return out / out.sum(1, keepdim=True).clamp(min=1e-20)

    def _channels(self, spectra, resolution, true_edges, threshold, slope):
        """Expected counts in the channels of the device: spectra [n, bin] -> [n, 1024]. One `resolution` for each GROUP rows."""
        n = len(spectra)
        smeared = torch.bmm(spectra.view(len(resolution), -1, self.bins), self.smearing[resolution]).view(n, -1)
        cdf = torch.cat([torch.zeros(n, 1, device=self.device), torch.cumsum(smeared, 1)], 1)
        x = (torch.sqrt(true_edges.clamp(min=float(self.edges[0]), max=float(self.edges[-1]))) - math.sqrt(float(self.edges[0])))
        x = x / (math.sqrt(float(self.edges[-1])) - math.sqrt(float(self.edges[0]))) * self.bins
        lo = x.floor().long().clamp(0, self.bins - 1)
        a, b = cdf.gather(1, lo), cdf.gather(1, lo + 1)
        value = a + (b - a) * (x - lo)
        counts = (value[:, 1:] - value[:, :-1]).clamp(min=0.0)
        middle = (true_edges[:, 1:] + true_edges[:, :-1]) / 2
        return counts * torch.sigmoid((middle - threshold[:, None]) / slope[:, None])

    def _distortion(self, n, broad, narrow):
        """
        Smooth random factors around 1, for each energy: [n, bin]. The narrow changes are the smaller the narrower they
        are, down to the width of a peak; in some spectra there are almost none and in others twice as many.
        """
        x = torch.log(self.centres / self.centres[0]) / torch.log(self.centres[-1] / self.centres[0])
        k = torch.arange(1, 41, device=self.device)
        narrow = narrow * 2.0 * self._rand(n, 1) * (6.0 / k) ** 1.5
        size = torch.where(k <= 6, broad / k ** 0.5, narrow)
        return torch.exp((self._randn(n, len(k)) * size) @ torch.cos(math.pi * k[:, None] * x))

    def _pile_up(self, expected, share, offset):
        """Pulses that arrive almost together count as one, with the sum of both or part of it."""
        n, size = expected.shape
        channel = torch.arange(1, size + 1, device=self.device, dtype=torch.float32)
        partial = torch.flip(torch.cumsum(torch.flip(expected / channel, [1]), 1), [1])
        other = (0.5 * expected + 0.5 * partial) / expected.sum(1, keepdim=True).clamp(min=1e-9)
        both = torch.fft.irfft(torch.fft.rfft(expected, 2 * size) * torch.fft.rfft(other, 2 * size), 2 * size).clamp(min=0.0)
        shift = torch.arange(size, device=self.device)[None] - offset.round().long()[:, None]
        both = both.gather(1, shift.clamp(0, 2 * size - 1))
        share = share.clamp(max=0.05)[:, None]
        return expected * (1 - 2 * share) + share * both

    @torch.no_grad()
    def batch(self, n: int, detector=None, label=None, excess=None, seconds=None, background=None) -> Batch:
        """
        `n` spectra, a multiple of GROUP. The rest is random unless it is given, to test the network: the model of the
        detector, the only class that there is ("" for none), the counts that it adds as a fraction of the background,
        the time, and whether the user has measured the background.
        """
        u, logu, rand, randn, dev = self._u, self._logu, self._rand, self._randn, self.device
        assert n % GROUP == 0
        groups = n // GROUP   # with the same model of detector and the same resolution, to smear them together
        det = self._choice(groups, [s[3] for s in DETECTOR_SPECS]) if detector is None else torch.full((groups,), detector, device=dev)
        specs = torch.tensor([s[:3] for s in DETECTOR_SPECS], device=dev)[det]
        fwhm = specs[:, 0] + specs[:, 1] * randn(groups).clamp(-2.5, 2.5)
        first_model = (det == 1) & (rand(groups) < 0.2)   # Radiacode 101: there is no published figure, and it may be worse
        fwhm = torch.where(first_model, 11.5 + 1.2 * randn(groups).clamp(-2.0, 2.0), fwhm).clamp(6.4, 14.0)
        resolution = ((fwhm - 6.4) / 0.2).round().long().clamp(0, len(self.fwhm_grid) - 1) * len(self.constant_grid)
        resolution = resolution + self._choice(groups, [1, 1, 1])
        det, specs = det.repeat_interleave(GROUP), specs.repeat_interleave(GROUP, 0)

        # Background: activities of the walls in Bq/kg, relative to K-40, and the radon and cosmic rays as a share of the total
        which, elsewhere = torch.randint(self.n_backgrounds, (2, n), generator=self.gen, device=dev)
        shielded = self.bg_shielded[det, which]
        parts, with_sample = self.bg_pool[det, which].unbind(1)   # [n, 5, bin]
        activity = torch.stack([400 * torch.exp(0.6 * randn(n)), 40 * torch.exp(0.6 * randn(n)), 35 * torch.exp(0.6 * randn(n))], 1)
        total_walls = (parts[:, :3].sum(2) * activity).sum(1)
        cosmic = logu(n, 0.003, 0.15) * torch.where(shielded, logu(n, 4.0, 40.0), 1.0)
        cosmic = torch.where(rand(n) < 0.05, logu(n, 0.2, 200.0), cosmic)   # on a mountain or in a plane
        extra = torch.stack([logu(n, 0.003, 0.4), cosmic], 1) * total_walls[:, None]
        scale = torch.cat([activity, extra / parts[:, 3:].sum(2)], 1)
        scale = scale / (parts.sum(2) * scale).sum(1, keepdim=True)
        parts, with_sample = parts * scale[..., None], with_sample * scale[..., None]
        # The same background when the user measured it: another day on the same table, elsewhere in the house, or in another one
        where = self._choice(n, [0.55, 0.3, 0.15])
        place = torch.tensor([[0.03, 0.025], [0.07, 0.08], [0.25, 0.25]], device=dev)[where]
        change = torch.exp(place[:, :1] * randn(n, 5))
        change[:, 3] = change[:, 3] * torch.exp(0.5 * randn(n))
        # What surrounds the detector is not the same either, which changes above all the small energies
        there = self.bg_pool[det, elsewhere, 0]
        there = there / there.sum(2, keepdim=True).clamp(min=1e-20) * parts.sum(2, keepdim=True)
        surroundings = torch.tensor([0.0, 0.25, 1.0], device=dev)[where] * rand(n) ** 0.5 * ~(shielded | self.bg_shielded[det, elsewhere])
        before = torch.lerp(parts, there, surroundings[:, None, None])
        before = (before * change[..., None]).sum(1) * torch.exp(place[:, 1] * randn(n))[:, None]
        # The sample also hides a little of it
        hidden = u(n, 0.0, 0.15) * (rand(n) < 0.5)
        now = parts.sum(1) * torch.exp(-hidden[:, None] * (300.0 / self.centres[None]).clamp(max=6.0) ** 0.5)

        rate = specs[:, 2] * torch.exp(0.5 * randn(n)) * torch.where(shielded, u(n, 0.05, 0.4), 1.0)
        day, weeks = 86400.0, 1.5e6
        if seconds is None:
            seconds = torch.where(rand(n) < 0.92, logu(n, 30.0, day), logu(n, day, weeks))
        else:
            seconds = torch.full((n,), float(seconds), device=dev)
        own = rate * seconds
        n_sources = self._choice(n, [0.20, 0.47, 0.23, 0.10])
        slots = 3
        # Drawn without repeating, each class as often as _prior says (Gumbel's trick)
        order = torch.log(self._prior())[None] - torch.log(-torch.log(rand(n, len(LABELS)).clamp(1e-9, 1 - 1e-7)))
        first, never = 1000.0, -1000.0
        natural = rand(n) < 0.035   # thorium and uranium or radium often go together
        order[:, self.index[TH232]] += first * natural
        radium = rand(n) < 0.5
        order[:, self.index[RA226]] += first * (natural & radium)
        order[:, self.index[U238]] += first * (natural & ~radium)
        rock = natural & (rand(n) < 0.4)   # and in many rocks and ceramics, with potassium
        order[:, self.index["K-40"]] += first * rock
        n_sources = torch.where(natural, torch.where(rock, 3, n_sources.clamp(min=2)), n_sources)
        # Beside another source, a beta emitter only adds a continuum that could be anything else
        order[:, self.index[BETA]] -= math.log(6.0) * (n_sources > 1)
        chosen = []
        for _ in range(slots):
            chosen.append(order.argmax(1))
            order = torch.where(self.conflicts[chosen[-1]], never, order)
        chosen = torch.stack(chosen, 1)
        if label is not None:
            n_sources = torch.full_like(n_sources, 1 if label else 0)
            chosen[:, 0] = self.index[label] if label else 0
        present = torch.arange(slots, device=dev)[None] < n_sources[:, None]
        kinds = self._kinds(chosen)
        large = torch.isin(kinds, torch.tensor([KINDS.index(k) for k in LARGE], device=dev)) & present
        likely = torch.where(large.any(1), 0.7, torch.where(n_sources > 0, 0.1, 0.25))   # without a source, something that is not active
        now = torch.lerp(now, with_sample.sum(1), (rand(n) * (rand(n) < likely))[:, None])
        # How much each source adds to the background: from what can hardly be seen to a thousand times more
        faintest = 1.5 / torch.sqrt(own)
        strength = faintest * torch.exp(rand(n) * (math.log(300.0) - torch.log(faintest)))
        strength = strength if excess is None else torch.full_like(strength, float(excess))
        # The others are like the first one, or up to twenty times weaker
        strength = strength.clamp(max=300.0)[:, None] * torch.exp(-3.0 * rand(n, slots) ** 2 * (torch.arange(slots, device=dev) > 0))
        source_counts = strength * own[:, None] * present
        limit = 4.0e7
        scale = (limit / (source_counts.sum(1) + own)).clamp(max=1.0)   # the measurement would have been shorter
        own, source_counts = own * scale, source_counts * scale[:, None]

        # What the simulation may have wrong: smooth changes of the efficiency, the same in the sample and in its background,
        # and others of each source, so that nothing is named because of a difference of a few percent in the continuum
        device = self._distortion(n, 0.08, 0.012)
        total = (now * device).sum(1, keepdim=True)
        clean, before = now * device / total * own[:, None], before * device / total
        row, slot = torch.nonzero(present, as_tuple=True)
        labels = torch.zeros(n, len(LABELS), device=dev)
        share = torch.zeros(n, len(LABELS), device=dev)
        if len(row):
            classes = chosen[row, slot]
            shapes = self._compose(det[row], classes, kinds[row, slot]) * self._distortion(len(row), 0.10, 0.035) * device[row]
            shapes = shapes / shapes.sum(1, keepdim=True).clamp(min=1e-20)
            clean = clean.index_add(0, row, shapes * source_counts[row, slot][:, None])
            labels[row, classes] = 1.0
            share[row, classes] = source_counts[row, slot] / (own + source_counts.sum(1))[row]
        # Radium and its daughters are also in the whole series of uranium
        labels[:, self.index[RA226]] = torch.maximum(labels[:, self.index[RA226]], labels[:, self.index[U238]])
        share[:, self.index[RA226]] = torch.maximum(share[:, self.index[RA226]], share[:, self.index[U238]])

        # Channels of the device, and how far its calibration is from the truth
        channel = torch.arange(CHANNELS + 1, device=dev, dtype=torch.float32)[None] - 0.5
        a0, a1, a2 = u(n, -20.0, 15.0), u(n, 2.25, 2.75), u(n, 0.5e-4, 5e-4)
        nominal = a0[:, None] + a1[:, None] * channel + a2[:, None] * channel ** 2
        x = (nominal / 3000.0).clamp(0.0, 1.05)
        size = (0.45 * torch.exp(0.7 * randn(n))).clamp(max=2.0)   # most devices are fine, a few are far off
        r = [size[:, None] * randn(n)[:, None] for _ in range(4)]
        true = nominal * (1 + 0.018 * r[0]) + 3.0 * r[1] + 8.0 * r[2] * 4 * x * (1 - x) + 6.0 * r[3] * torch.sin(2 * math.pi * x)
        table = self.calibrations[(det == 2).long(), torch.randint(self.calibrations.shape[1], (n,), generator=self.gen, device=dev)]
        place = (nominal / self.calibration_step).clamp(0.0, table.shape[1] - 1.001)
        before_it = place.long()
        true = true + torch.lerp(table.gather(1, before_it), table.gather(1, before_it + 1), place - before_it)
        for error, reach in ((3.0, 90.0), (5.0, 25.0)):   # the smallest pulses are measured worse
            true = true + error * randn(n).clamp(-2.5, 2.5)[:, None] * torch.exp(-nominal.clamp(min=0.0) / reach)
        threshold, slope = torch.where(rand(n) < 0.8, u(n, 10.0, 28.0), u(n, 28.0, 45.0)), u(n, 1.5, 5.0)
        expected = self._channels(clean, resolution, true, threshold, slope)
        expected = self._pile_up(expected, (own + source_counts.sum(1)) / (seconds * scale) * logu(n, 1e-6, 2e-5), a0 / a1)
        # Small pulses near the threshold: electronic noise, and the light that CsI(Tl) still gives after the huge pulses of
        # the cosmic rays
        middle = (true[:, 1:] + true[:, :-1]) / 2
        noise = (middle - threshold[:, None]).clamp(0.0, 200.0) / u(n, 1.5, 12.0)[:, None]
        noise = torch.exp(-noise ** u(n, 1.0, 2.5)[:, None])   # some fall slowly and others all at once
        noise = noise * torch.sigmoid((middle - threshold[:, None]) / slope[:, None])
        noise = noise * (rand(n) < torch.where(cosmic > 0.2, 0.8, 0.3))[:, None] * logu(n, 1e-3, 0.1)[:, None] * rate[:, None]   # counts per second in a channel
        expected = expected + noise * (seconds * scale)[:, None]
        counts = torch.poisson(expected, generator=self.gen)

        has = rand(n) < (0.62 if background is None else float(background))
        reference_seconds = torch.where(rand(n) < 0.92, logu(n, 600.0, day), logu(n, day, weeks))
        drift = true + nominal * (0.005 * randn(n) * torch.exp(0.6 * randn(n)))[:, None]   # another day, another temperature
        expected_bg = self._channels(before, resolution, drift, threshold, slope) * (rate * reference_seconds)[:, None]
        expected_bg = expected_bg + noise * (reference_seconds * torch.exp(0.4 * randn(n)))[:, None]
        background = torch.poisson(expected_bg, generator=self.gen) * has[:, None]
        # The first ones had 256 channels, each one as wide as four of these
        coarse = (rand(n) < torch.where(first_model.repeat_interleave(GROUP), 0.5, 0.01))[:, None]
        counts, background = (torch.where(coarse, x.view(n, -1, 4).mean(2).repeat_interleave(4, 1), x) for x in (counts, background))
        factor = seconds * scale / reference_seconds * has
        return Batch(counts, nominal, background, factor, labels, share, det, source_counts.sum(1) / own)

    def _prior(self):
        """Some classes are drawn more often: the ones that people have, and those that are harder to tell apart."""
        if not hasattr(self, "_weights"):
            w = torch.ones(len(LABELS), device=self.device)
            for label, value in ((TH232, 2.5), (RA226, 2.0), (U238, 1.6), (PURIFIED, 1.7), ("Cs-137", 1.2), ("Am-241", 1.15), ("K-40", 1.4), (BETA, 1.2),
                                 (UNKNOWN, 1.6), ("Co-60", 1.1), ("Lu-176", 1.1), (ACTIVATION, 0.9), (FRESH, 0.95), (OLD, 0.95)):
                w[self.index[label]] = value
            self._weights = w
        return self._weights
