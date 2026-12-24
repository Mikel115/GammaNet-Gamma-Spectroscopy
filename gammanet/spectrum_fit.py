"""
Fit of the whole spectrum: the user's background plus the simulated shape of each class. No Qt here.

The network never sees the background, so with a weak sample it cannot tell what the sample adds to it. This fit can:
it explains the raw spectrum with the background alone and then asks which class explains the rest best. It is for weak
samples. With strong ones, the small differences between the simulated shapes and a real detector weigh more than the
statistics, and the network is better.
"""
from dataclasses import dataclass, field

import numpy as np

CONTINUUM = ""             # shapes without lines: scattered radiation and bremsstrahlung. It is never an isotope
MIN_GAIN = 30.0            # chi-square that a class must take off to be accepted...
MIN_LEAD = 9.0             # ...and how much more than any other class, to name it
MAX_COMPONENTS = 4
BG_SCALE_ERROR = 0.05      # the background is not exactly the same in two measurements
SHAPE_ERROR = 0.02         # relative error of the shapes, added to the statistical one
# Families of many isotopes in any proportion: with noise or betas they can imitate almost anything, so the fit alone
# never names them. The network has to see them too
FAMILIES = {"Fallout (Fisión reciente)", "Fallout (Fisión persistente)", "Activación / Material fisible"}
ALIKE = ({"Serie Ra-226", "Serie U-238"},)  # almost the same daughters: either of them can win


@dataclass
class Fit:
    excess: float                                 # counts over the background, as a fraction of it
    sure: list = field(default_factory=list)      # classes in the spectrum, the first is the most significant
    possible: list = field(default_factory=list)  # they improve the fit, but that is not enough to name them


def to_bins(energies, counts, edges):
    """Counts of a spectrum in the energy bins of the templates."""
    energies = np.asarray(energies, dtype=float)
    middle = (energies[1:] + energies[:-1]) / 2
    borders = np.concatenate([[2 * energies[0] - middle[0]], middle, [2 * energies[-1] - middle[-1]]])
    return np.diff(np.interp(edges, borders, np.concatenate([[0.0], np.cumsum(counts)])))


def alike(a, b):
    return any({a, b} <= group for group in ALIKE)


class SpectrumFit:
    """`path`: the templates written by tools/export_templates.py."""

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as data:
            self.edges = data["edges"].astype(float)
            self.labels = [str(label) for label in data["labels"]]
            self.templates = data["templates"].astype(float)  # class, variant, bin
        self.templates /= self.templates.sum(axis=2, keepdims=True)

    def __call__(self, energies, counts, scaled_bg, bg_scale) -> Fit:
        """`counts` is the raw spectrum and `scaled_bg` the background already multiplied by `bg_scale`."""
        spectrum, background = to_bins(energies, counts, self.edges), to_bins(energies, scaled_bg, self.edges)
        total, bg_total = spectrum.sum(), background.sum()
        if bg_total <= 0.0 or total <= 0.0:
            return Fit(0.0)
        fit = Fit(total / bg_total - 1.0)
        level = np.maximum(np.convolve(spectrum, np.ones(3) / 3, mode="same"), 1.0)
        weight = 1.0 / (level + background * bg_scale + (SHAPE_ERROR * level) ** 2 + 1.0)
        shapes = total * self.templates
        accepted = background[None]
        chi2 = _chi2(spectrum, weight, accepted)[0]
        found = []
        for _ in range(MAX_COMPONENTS):
            columns = np.concatenate(
                [np.broadcast_to(accepted, shapes.shape[:2] + accepted.shape), shapes[:, :, None]], axis=2)
            values, amounts = _chi2(spectrum, weight, columns)
            values = np.where((amounts[..., 1:] > 0.0).all(axis=-1), values, np.inf)
            best = values.min(axis=1)
            k = int(np.argmin(best))
            label = self.labels[k]
            if chi2 - best[k] < MIN_GAIN:
                break
            if label != CONTINUUM and label not in found:
                rivals = [best[j] for j, other in enumerate(self.labels) if j != k and not alike(label, other)]
                named = min(rivals) - best[k] > MIN_LEAD and label not in FAMILIES
                (fit.sure if named else fit.possible).append(label)
                found.append(label)
            accepted = np.concatenate([accepted, shapes[k, np.argmin(values[k])][None]])
            chi2 = best[k]
        return fit


def _chi2(y, weight, columns):
    """
    Weighted least squares with `columns` (..., component, bin): (chi-square, amount of each component).
    The first component is the background, whose amount is known: 1 with an error of BG_SCALE_ERROR.
    """
    weighted = columns * weight
    matrix = weighted @ np.swapaxes(columns, -1, -2)
    right = weighted @ y
    matrix[..., 0, 0] += 1.0 / BG_SCALE_ERROR ** 2
    right[..., 0] += 1.0 / BG_SCALE_ERROR ** 2
    n = matrix.shape[-1]
    matrix = matrix + 1e-9 * np.trace(matrix, axis1=-2, axis2=-1)[..., None, None] * np.eye(n)
    amounts = np.linalg.solve(matrix, right[..., None])[..., 0]
    residual = y - (amounts[..., None, :] @ columns)[..., 0, :]
    return (residual ** 2 * weight).sum(axis=-1) + ((amounts[..., 0] - 1.0) / BG_SCALE_ERROR) ** 2, amounts
