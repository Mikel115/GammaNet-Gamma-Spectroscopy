"""
The neural network that identifies the isotopes, run with NumPy. No Qt and no PyTorch here.

It receives the whole spectrum of the sample and, if there is one, the background that the user measured. Both go first
to an axis that is even in the square root of the energy: there every peak of a scintillator is equally wide, so the
network learns the shape of a peak once. training/network.py has the same steps in PyTorch, for the training, and
tests/test_network.py checks that both give the same.
"""
import json

import numpy as np

BINS, E_MIN, E_MAX = 512, 15.0, 2850.0   # keV
ABOVE_RANGE = 128                        # the last channels, one of each 128, gather everything above the range of the device


def _gaussian(sigma, radius):
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return (kernel / kernel.sum()).astype(np.float32)


def _peak(sigma, radius):
    """Shape of a peak over a continuum: its sum is zero, so a flat or sloping spectrum gives nothing."""
    x = np.arange(-radius, radius + 1) / sigma
    kernel = (1 - x ** 2) * np.exp(-0.5 * x ** 2)
    kernel -= kernel.mean()
    return (kernel / np.abs(kernel).sum()).astype(np.float32)


# A peak of 8.5% at 662 keV has a sigma of 4.8 bins
SMOOTH, WIDE, PEAK = _gaussian(1.5, 5), _gaussian(4.5, 14), _peak(5.0, 18)
CHANNELS, SCALARS = 8, 6


def edges_of(energies):
    """Limits of the channels, from the energies of their centres."""
    e = np.asarray(energies, dtype=np.float64)
    middle = (e[1:] + e[:-1]) / 2
    return np.concatenate([[e[0] - (middle[0] - e[0])], middle, [e[-1] + (e[-1] - middle[-1])]])


def rebin(energies, counts):
    """Counts in the bins of the network. They are shared out by the width that falls in each one; none is invented."""
    counts = np.array(counts, dtype=np.float64)
    counts[-max(1, len(counts) // ABOVE_RANGE):] = 0.0
    cumulative = np.concatenate([[0.0], np.cumsum(counts)])
    axis = np.linspace(E_MIN ** 0.5, E_MAX ** 0.5, BINS + 1) ** 2
    return np.diff(np.interp(axis, edges_of(energies), cumulative))


def _filter(x, kernel):
    return np.convolve(x, kernel, mode="same")   # the kernels are symmetrical


def _significance(net, variance, kernel):
    """How many sigmas a shape stands out, squeezed so that strong samples do not dwarf the rest."""
    return np.arcsinh(_filter(net, kernel) / np.sqrt(_filter(variance, kernel ** 2) + 1.0) / 3.0)


def network_input(energies, counts, background=None, factor=0.0):
    """
    (channels, scalars) that the network receives, of shapes (8, 512) and (6,).

    `background`: counts of the background spectrum, as measured and in the same channels; None if there is none.
    `factor`: what it has to be multiplied by to compare it with the sample, i.e. the ratio of their times.
    """
    c = rebin(energies, counts)
    has = background is not None and factor > 0
    b = rebin(energies, background) if has else np.zeros(BINS)
    f = float(factor) if has else 0.0
    net, variance = c - f * b, c + f * f * b
    level = np.log10(c.mean() + 1.0)
    smooth_net = _filter(net, SMOOTH)
    channels = np.zeros((CHANNELS, BINS))
    channels[0] = np.log10(_filter(c, SMOOTH) + 1.0) - level
    channels[1] = np.sqrt(np.maximum(_filter(c, SMOOTH), 0.0) / (c.mean() + 1e-6)) / 2.0
    channels[2] = _significance(c, c, PEAK)
    if has:
        channels[3] = np.log10(np.maximum(f * _filter(b, SMOOTH), 0.0) + 1.0) - level
        channels[4] = _significance(net, variance, WIDE)
        channels[5] = _significance(net, variance, PEAK)
        channels[6] = np.sign(smooth_net) * np.sqrt(np.abs(smooth_net) / (np.abs(smooth_net).max() + 1e-6))
        channels[7] = _significance(b, b, PEAK)
    total, under = c.sum(), f * b.sum()
    scalars = np.array([
        np.log10(total + 1.0) / 5.0,
        np.log10(b.sum() + 1.0) / 5.0,
        1.0 if has else 0.0,
        np.arcsinh(10.0 * (total - under) / (under + 1.0)) / 5.0 if has else 0.0,
        np.arcsinh((total - under) / np.sqrt(variance.sum() + 1.0) / 3.0) / 5.0 if has else 0.0,
        np.log10(f + 1e-3) / 3.0 if has else 0.0,
    ])
    return channels.astype(np.float32), scalars.astype(np.float32)


# ------------------------------------------------------------------
# Layers
# ------------------------------------------------------------------
def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _convolution(x, weight, bias, stride=1):
    """x: inputs, position. weight: outputs, inputs, size."""
    outputs, inputs, size = weight.shape
    padded = np.pad(x, ((0, 0), (size // 2, size // 2)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=1)[:, ::stride]   # inputs, position, size
    return (windows.transpose(1, 0, 2).reshape(-1, inputs * size) @ weight.reshape(outputs, -1).T + bias).T


def _norm(x, scale, shift):
    mean, variance = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + 1e-5) * scale + shift


def _softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def _attention(q, k, v, heads):
    """q: queries, width. k and v: tokens, width."""
    def split(a):
        return a.reshape(len(a), heads, -1).transpose(1, 0, 2)
    q, k, v = split(q), split(k), split(v)
    weights = _softmax(q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(q.shape[-1])))
    return (weights @ v).transpose(1, 0, 2).reshape(q.shape[1], -1)


class Network:
    """Same layers as GammaNetwork of training/network.py, with each batch normalisation merged into its convolution."""

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as data:
            self.w = {k: data[k].astype(np.float32) for k in data.files if k != "config"}
            config = json.loads(str(data["config"]))
        self.labels, self.blocks, self.layers, self.heads = (config[k] for k in ("labels", "blocks", "layers", "heads"))

    def __call__(self, energies, counts, background=None, factor=0.0):
        """(probability, share of the counts) of each class of `labels`. See network_input."""
        channels, scalars = network_input(energies, counts, background, factor)
        logits, shares = self.forward(channels, scalars)
        return tuple(1.0 / (1.0 + np.exp(-x.astype(np.float64))) for x in (logits, shares))

    def forward(self, channels, scalars):
        w = self.w
        x = np.concatenate([channels, np.repeat(scalars[:, None], channels.shape[1], axis=1)])
        x = _silu(_convolution(x, w["stem.weight"], w["stem.bias"], 2) + w["position"])
        for stage, blocks in enumerate(self.blocks):
            if stage:
                x = _silu(_convolution(x, w[f"down{stage}.weight"], w[f"down{stage}.bias"], 2))
            for i in range(blocks):
                name = f"stage{stage}.{i}"
                y = _silu(_convolution(x, w[f"{name}.a.weight"], w[f"{name}.a.bias"]))
                x = _silu(x + _convolution(y, w[f"{name}.b.weight"], w[f"{name}.b.bias"]))
        x = x.T + w["tokens"]
        for i in range(self.layers):
            name = f"layer{i}"
            y = _norm(x, w[f"{name}.norm1.weight"], w[f"{name}.norm1.bias"])
            q, k, v = np.split(y @ w[f"{name}.qkv.weight"].T + w[f"{name}.qkv.bias"], 3, axis=1)
            x = x + _attention(q, k, v, self.heads) @ w[f"{name}.out.weight"].T + w[f"{name}.out.bias"]
            y = _norm(x, w[f"{name}.norm2.weight"], w[f"{name}.norm2.bias"])
            y = _silu(y @ w[f"{name}.up.weight"].T + w[f"{name}.up.bias"])
            x = x + y @ w[f"{name}.down.weight"].T + w[f"{name}.down.bias"]
        x = _norm(x, w["norm.weight"], w["norm.bias"])
        # Each class looks at the energies that matter to it
        k, v = np.split(x @ w["keys.weight"].T + w["keys.bias"], 2, axis=1)
        found = _attention(w["queries"], k, v, self.heads)
        return ((found * w["presence"]).sum(1) + w["presence_bias"], (found * w["share"]).sum(1) + w["share_bias"])
