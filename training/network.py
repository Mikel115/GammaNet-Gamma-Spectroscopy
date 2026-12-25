"""The network of gammanet/network.py in PyTorch, with the preparation of its input for whole batches on the GPU."""
import json
import math
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gammanet import network as reference  # noqa: E402

INPUTS = reference.CHANNELS + reference.SCALARS


class Features(nn.Module):
    """network_input for batches: counts and background [n, channels], limits of the channels [n, channels + 1]."""

    def __init__(self):
        super().__init__()
        axis = np.linspace(reference.E_MIN ** 0.5, reference.E_MAX ** 0.5, reference.BINS + 1) ** 2
        self.register_buffer("axis", torch.tensor(axis, dtype=torch.float32), persistent=False)
        for name in ("SMOOTH", "WIDE", "PEAK"):
            self.register_buffer(name.lower(), torch.tensor(getattr(reference, name))[None, None], persistent=False)

    def rebin(self, edges, counts):
        n, size = counts.shape
        counts = counts.clone().double()
        counts[:, -(size // reference.ABOVE_RANGE):] = 0
        cumulative = F.pad(torch.cumsum(counts, 1), (1, 0))
        axis = self.axis.double()[None].expand(n, -1).contiguous()
        edges = edges.double()
        i = torch.searchsorted(edges.contiguous(), axis, right=True).clamp(1, size) - 1
        x0, x1 = edges.gather(1, i), edges.gather(1, i + 1)
        y0, y1 = cumulative.gather(1, i), cumulative.gather(1, i + 1)
        value = y0 + (y1 - y0) * ((axis - x0) / (x1 - x0)).clamp(0.0, 1.0)
        return (value[:, 1:] - value[:, :-1]).float()

    @staticmethod
    def _filter(x, kernel):
        return F.conv1d(x[:, None], kernel, padding=kernel.shape[-1] // 2)[:, 0]

    def _significance(self, net, variance, kernel):
        return torch.asinh(self._filter(net, kernel) / torch.sqrt(self._filter(variance, kernel ** 2) + 1.0) / 3.0)

    @torch.no_grad()
    def forward(self, edges, counts, background, factor):
        c, b = self.rebin(edges, counts), self.rebin(edges, background)
        has = (factor > 0).float()
        b, f = b * has[:, None], (factor * has)[:, None]
        net, variance = c - f * b, c + f * f * b
        mean = c.mean(1, keepdim=True)
        level = torch.log10(mean + 1.0)
        smooth, smooth_net = self._filter(c, self.smooth), self._filter(net, self.smooth)
        with_background = torch.stack([
            torch.log10((f * self._filter(b, self.smooth)).clamp(min=0.0) + 1.0) - level,
            self._significance(net, variance, self.wide),
            self._significance(net, variance, self.peak),
            torch.sign(smooth_net) * torch.sqrt(smooth_net.abs() / (smooth_net.abs().amax(1, keepdim=True) + 1e-6)),
            self._significance(b, b, self.peak),
        ], 1) * has[:, None, None]
        channels = torch.cat([torch.stack([
            torch.log10(smooth + 1.0) - level,
            torch.sqrt(smooth.clamp(min=0.0) / (mean + 1e-6)) / 2.0,
            self._significance(c, c, self.peak),
        ], 1), with_background], 1)
        total, under, f = c.sum(1), f[:, 0] * b.sum(1), f[:, 0]
        scalars = torch.stack([
            torch.log10(total + 1.0) / 5.0,
            torch.log10(b.sum(1) + 1.0) / 5.0,
            has,
            has * torch.asinh(10.0 * (total - under) / (under + 1.0)) / 5.0,
            has * torch.asinh((total - under) / torch.sqrt(variance.sum(1) + 1.0) / 3.0) / 5.0,
            has * torch.log10(f + 1e-3) / 3.0,
        ], 1)
        return channels, scalars


class Convolution(nn.Module):
    def __init__(self, inputs, outputs, size, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, size, stride, size // 2, bias=False)
        self.norm = nn.BatchNorm1d(outputs)

    def forward(self, x):
        return self.norm(self.conv(x))

    def merged(self):
        """Weight and bias of one convolution that does both steps."""
        scale = self.norm.weight / torch.sqrt(self.norm.running_var + self.norm.eps)
        return self.conv.weight * scale[:, None, None], self.norm.bias - self.norm.running_mean * scale


class Block(nn.Module):
    def __init__(self, width, size=5):
        super().__init__()
        self.a, self.b = Convolution(width, width, size), Convolution(width, width, size)

    def forward(self, x):
        return F.silu(x + self.b(F.silu(self.a(x))))


def attention(q, k, v, heads):
    split = lambda a: a.unflatten(-1, (heads, -1)).transpose(-3, -2)
    return F.scaled_dot_product_attention(split(q), split(k), split(v)).transpose(-3, -2).flatten(-2)


class Layer(nn.Module):
    def __init__(self, width, heads, growth, dropout):
        super().__init__()
        self.heads, self.dropout = heads, nn.Dropout(dropout)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, growth * width), nn.Linear(growth * width, width)
        for last in (self.out, self.down):
            nn.init.normal_(last.weight, std=0.01)
            nn.init.zeros_(last.bias)

    def forward(self, x):
        x = x + self.dropout(self.out(attention(*self.qkv(self.norm1(x)).chunk(3, -1), self.heads)))
        return x + self.dropout(self.down(F.silu(self.up(self.norm2(x)))))


class GammaNetwork(nn.Module):
    """
    Convolutions find the peaks and shorten the axis from 512 to 64 positions; the attention layers relate the ones
    that are far apart; at the end, each class has its own query, which looks where its peaks are.
    """

    def __init__(self, labels, widths=(64, 128, 224), blocks=(2, 2, 0), layers=4, heads=8, growth=2, dropout=0.0):
        super().__init__()
        self.labels, self.blocks, self.heads = list(labels), tuple(blocks), heads
        self.config = dict(widths=widths, blocks=blocks, layers=layers, heads=heads, growth=growth)
        self.stem = Convolution(INPUTS, widths[0], 9, 2)
        self.position = nn.Parameter(self._waves(widths[0], reference.BINS // 2) * 0.1)
        self.downs = nn.ModuleList(Convolution(a, b, 5, 2) for a, b in zip(widths, widths[1:]))
        self.stages = nn.ModuleList(nn.ModuleList(Block(w) for _ in range(n)) for w, n in zip(widths, blocks))
        width, tokens = widths[-1], reference.BINS // 2 ** len(widths)
        self.tokens = nn.Parameter(self._waves(width, tokens).T * 0.1)
        self.layers = nn.ModuleList(Layer(width, heads, growth, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.keys = nn.Linear(width, 2 * width)
        self.queries = nn.Parameter(torch.randn(len(self.labels), width) * 0.5)
        self.presence, self.share = (nn.Parameter(torch.randn(len(self.labels), width) * 0.02) for _ in range(2))
        self.presence_bias, self.share_bias = (nn.Parameter(torch.full((len(self.labels),), v)) for v in (-3.0, -4.0))

    @staticmethod
    def _waves(width, size):
        position = torch.arange(size)[None] / size
        k = torch.arange(width)[:, None]
        return torch.sin(math.pi * (0.5 + k // 2) * position + (k % 2) * math.pi / 2)

    def forward(self, channels, scalars):
        x = torch.cat([channels, scalars[..., None].expand(-1, -1, channels.shape[-1])], 1)
        x = F.silu(self.stem(x) + self.position)
        for i, stage in enumerate(self.stages):
            if i:
                x = F.silu(self.downs[i - 1](x))
            for block in stage:
                x = block(x)
        x = x.transpose(1, 2) + self.tokens
        for layer in self.layers:
            x = layer(x)
        k, v = self.keys(self.norm(x)).chunk(2, -1)
        found = attention(self.queries.expand(len(x), -1, -1), k, v, self.heads)
        return ((found * self.presence).sum(-1) + self.presence_bias, (found * self.share).sum(-1) + self.share_bias)

    @classmethod
    @torch.no_grad()
    def load(cls, path):
        """The network of a file written by `export`, to test it with many spectra at once."""
        with np.load(path, allow_pickle=False) as data:
            config, w = json.loads(str(data["config"])), {k: torch.tensor(data[k].astype(np.float32)) for k in data.files if k != "config"}
        stages, layers = len(config["blocks"]), config["layers"]
        widths = [w["stem.weight"].shape[0]] + [w[f"down{i}.weight"].shape[0] for i in range(1, stages)]
        growth = w["layer0.up.weight"].shape[0] // widths[-1]
        model = cls(config["labels"], widths, config["blocks"], layers, config["heads"], growth)

        def merged(part, name):
            part.conv.weight.copy_(w[f"{name}.weight"])
            part.norm.bias.copy_(w[f"{name}.bias"])
            part.norm.running_var.fill_(1.0 - part.norm.eps)   # the normalisation is already in the weights
        merged(model.stem, "stem")
        for i, down in enumerate(model.downs, 1):
            merged(down, f"down{i}")
        for i, stage in enumerate(model.stages):
            for j, block in enumerate(stage):
                merged(block.a, f"stage{i}.{j}.a")
                merged(block.b, f"stage{i}.{j}.b")
        for i, layer in enumerate(model.layers):
            for name in ("norm1", "norm2", "qkv", "out", "up", "down"):
                getattr(layer, name).weight.copy_(w[f"layer{i}.{name}.weight"])
                getattr(layer, name).bias.copy_(w[f"layer{i}.{name}.bias"])
        for name in ("norm", "keys"):
            getattr(model, name).weight.copy_(w[f"{name}.weight"])
            getattr(model, name).bias.copy_(w[f"{name}.bias"])
        for name in ("position", "tokens", "queries", "presence", "presence_bias", "share", "share_bias"):
            getattr(model, name).copy_(w[name])
        return model.eval()

    @torch.no_grad()
    def export(self, path):
        """Weights for gammanet/network.py, in half precision."""
        out = {}

        def add(name, *tensors):
            for kind, tensor in zip(("weight", "bias"), tensors):
                out[f"{name}.{kind}"] = tensor
        add("stem", *self.stem.merged())
        for i, down in enumerate(self.downs, 1):
            add(f"down{i}", *down.merged())
        for i, stage in enumerate(self.stages):
            for j, block in enumerate(stage):
                add(f"stage{i}.{j}.a", *block.a.merged())
                add(f"stage{i}.{j}.b", *block.b.merged())
        for i, layer in enumerate(self.layers):
            for name in ("norm1", "norm2", "qkv", "out", "up", "down"):
                part = getattr(layer, name)
                add(f"layer{i}.{name}", part.weight, part.bias)
        add("norm", self.norm.weight, self.norm.bias)
        add("keys", self.keys.weight, self.keys.bias)
        for name in ("position", "tokens", "queries", "presence", "presence_bias", "share", "share_bias"):
            out[name] = getattr(self, name)
        config = dict(labels=self.labels, blocks=list(self.blocks), layers=len(self.layers), heads=self.heads)
        np.savez_compressed(path, config=json.dumps(config, ensure_ascii=False),
                            **{k: v.detach().float().cpu().numpy().astype(np.float16) for k, v in out.items()})
