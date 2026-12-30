"""
Second network: it looks for the peaks of a spectrum, also those that overlap. NumPy only, no Qt here.

On an axis where the peaks have always the same width, it gives for each bin whether a line is centred in it, and its
size. It was trained with invented lines, so it knows nothing about isotopes. It finds more weak peaks than the fit of
sharpen.py, but it can also give some that do not exist: the page Refined peaks shows them apart.
"""
import math
from dataclasses import dataclass

import numpy as np

from gammanet.network import edges_of

SIZE, WIDTH, FIRST, LAST = 576, 10, 50.0, 2850.0
SOFT = 3.0
# (value - 0.5) / 8 of a normal distribution
QUANTILES = np.array([-1.534120544, -0.887146559, -0.488776411, -0.157310685, 0.157310685, 0.488776411, 0.887146559, 1.534120544])
MIN_COUNTS = 300


@dataclass
class Found:
    energy: float
    chance: float          # given by the network: it is not a measured probability
    area: float            # counts, approximate
    in_background: bool = False
    maybe_one: bool = False     # with another one, a single peak: see single_peak.py


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -60, 60)))


def _slide(x, kernel, mode="constant"):
    """Each row of x with a symmetric kernel."""
    r = len(kernel) // 2
    x = np.pad(x, ((0, 0), (r, r)), mode=mode)
    return np.lib.stride_tricks.sliding_window_view(x, len(kernel), axis=1) @ kernel


def _conv(x, w, b):
    """x [n, channels, bins]"""
    n, d, size = x.shape
    if w.shape[2] == 1:
        return np.matmul(w[:, :, 0], x) + b[:, None]
    r = w.shape[2] // 2
    x = np.pad(x, ((0, 0), (0, 0), (r, r)))
    out = sum(np.matmul(w[:, :, j], x[:, :, j:j + size]) for j in range(w.shape[2]))
    return out + b[:, None]


def _grid(percent, slope):
    e = np.linspace(FIRST, 6000.0, 6000)
    step = 1 / (percent / 100 * np.sqrt(661.7 * e) * (e / 661.7) ** slope)
    u = np.concatenate([[0.0], np.cumsum((step[1:] + step[:-1]) / 2 * (e[1] - e[0]))])
    want = np.arange(SIZE + 1) / WIDTH
    i = np.clip(np.searchsorted(u, want), 1, len(e) - 1)
    return e[i - 1] + (want - u[i - 1]) / (u[i] - u[i - 1]) * (e[1] - e[0])


def _under(c):
    return np.sqrt(_slide(c, np.ones(WIDTH + 1, np.float32), "edge") + 4.0)


class PeakNetwork:
    LEAST = 0.46     # chance of a line: with it, as many false ones as the refined peaks

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.w = {k.removeprefix("net."): data[k].astype(np.float32) for k in data.files}
        # It was made for a diffusion, but it is used without noise nor time: what depends on the time is always the same
        t = np.concatenate([np.zeros(64, np.float32), np.ones(64, np.float32)])
        for name in ("time.0", "time.2"):
            t = _silu(self.w[name + ".weight"] @ t + self.w[name + ".bias"])
        self.moves = {k[:-9]: np.split((w @ t + self.w[k[:-6] + "bias"])[:, None], 2) for k, w in self.w.items() if k.endswith(".t.weight")}
        self.levels = len({k.split(".")[1] for k in self.w if k.startswith("down.")})

    def _layer(self, name, x):
        return _conv(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _norm(self, name, x):
        return x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-4) * self.w[name + ".gain"]

    def _block(self, name, x):
        scale, move = self.moves[name]
        h = self._layer(name + ".c1", _silu(self._norm(name + ".n1", x)))
        h = self._layer(name + ".c2", _silu(self._norm(name + ".n2", h) * (1 + scale) + move))
        return h + (self._layer(name + ".skip", x) if name + ".skip.weight" in self.w else x)

    def _attention(self, name, x, heads=8):
        if name + ".qkv.weight" not in self.w:
            return x
        n, d, size = x.shape
        q, k, v = np.moveaxis(self._layer(name + ".qkv", self._norm(name + ".norm", x)).reshape(n, 3, heads, d // heads, size), 1, 0)
        a = np.matmul(q.swapaxes(2, 3), k) / math.sqrt(d // heads)
        a = np.exp(a - a.max(axis=3, keepdims=True))
        a /= a.sum(axis=3, keepdims=True)
        return x + self._layer(name + ".out", np.matmul(v, a.swapaxes(2, 3)).reshape(n, d, size))

    def _smaller(self, name, x):
        """Kernel of 4, every 2 bins."""
        w, half = self.w[name + ".weight"], x.shape[2] // 2
        x = np.pad(x, ((0, 0), (0, 0), (1, 1)))
        return sum(np.matmul(w[:, :, j], x[:, :, j:j + 2 * half:2]) for j in range(4)) + self.w[name + ".bias"][:, None]

    def forward(self, x):
        h = self._layer("first", np.concatenate([np.zeros_like(x[:, :1]), x], 1))
        kept = [h]
        for i in range(self.levels):
            for j in range(2):
                h = self._attention(f"down.{i}.0.{j}.1", self._block(f"down.{i}.0.{j}.0", h))
                kept.append(h)
            if i < self.levels - 1:
                h = self._smaller(f"down.{i}.1", h)
                kept.append(h)
        h = self._block("middle.2", self._attention("middle.1", self._block("middle.0", h)))
        for i in range(self.levels):
            for j in range(3):
                h = self._attention(f"up.{i}.0.{j}.1", self._block(f"up.{i}.0.{j}.0", np.concatenate([h, kept.pop()], 1)))
            if i < self.levels - 1:
                h = self._layer(f"up.{i}.1", np.repeat(h, 2, axis=2))
        return self._layer("last.2", _silu(self._norm("last.0", h)))

    def find(self, energies, counts, resolution, crystal, least=None):
        """Lines of a spectrum as it was measured, without taking the background off. By energy."""
        least = self.LEAST if least is None else least
        if np.sum(counts) < MIN_COUNTS:
            return []
        limits = edges_of(energies)
        total = np.concatenate([[0.0], np.cumsum(np.asarray(counts, float))])
        extra = math.sqrt(max(resolution.error ** 2 - 0.02 ** 2, 0.0))       # the network already knows an error of 2%
        percent = resolution.percent * np.exp(extra * QUANTILES)
        edges = np.stack([_grid(p, resolution.slope) for p in percent])
        mask = ((edges[:, 1:] <= LAST) & (edges[:, 1:] <= limits[-1])).astype(np.float32)
        c = (np.maximum(np.diff(np.interp(edges, limits, total), axis=1), 0) * mask).astype(np.float32)
        centres = (edges[:, 1:] + edges[:, :-1]) / 2
        noise, smooth, one = _under(c), _slide(c, _bell_30(), "edge"), np.ones_like(c)
        x = np.stack([np.log1p(c) / 6, np.log(noise) / 5, np.arcsinh((c - smooth) / np.sqrt(smooth + 1)) / 2, np.clip((c - smooth) / (smooth + 1) * 3, -3, 3),
                      centres / 1500 - 1, np.log(centres / 400), mask, one * (percent[:, None] - 8.5)] + [one * (crystal == k) for k in range(3)], 1).astype(np.float32)
        y = self.forward(x)

        # Each resolution has its own bins: all go to those of the usual one
        usual = _grid(resolution.percent, resolution.slope)
        at = (usual[1:] + usual[:-1]) / 2
        mean = lambda v: np.mean([np.interp(at, e, row) for e, row in zip(centres, v)], axis=0)
        chance, size, noise = mean(mask / (1 + np.exp(-y[:, 0]))), mean(y[:, 1]), mean(noise)
        found = []
        while True:        # the bins around the most likely place are the same line, up to a chance of 1
            near = np.convolve(chance, np.ones(5), mode="same")
            q = int(near.argmax())
            if near[q] < least:
                return sorted(found, key=lambda l: l.energy)
            a, b = max(q - 2, 0), q + 3
            w = chance[a:b] / chance[a:b].sum()
            found.append(Found(float(w @ at[a:b]), float(min(near[q], 1.0)), float(SOFT * np.sinh(w @ size[a:b]) * noise[q])))
            chance[a:b] = 0

    def find_in(self, energies, counts, resolution, crystal, background=None, bg_scale=1.0):
        """`background`: already multiplied by `bg_scale`. Its lines are marked, not taken off."""
        found = self.find(energies, counts, resolution, crystal)
        if background is not None and bg_scale > 0:
            behind = self.find(energies, np.asarray(background) / bg_scale, resolution, crystal)
            for l in found:
                l.in_background = any(abs(l.energy - b.energy) < 0.3 * resolution.fwhm(l.energy) and b.area * bg_scale > 0.5 * l.area for b in behind)
        return found


def _bell_30():
    k = np.exp(-0.5 * (np.arange(-30, 31) / (0.9 * WIDTH)) ** 2)
    return (k / k.sum()).astype(np.float32)
