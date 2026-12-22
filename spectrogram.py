"""How a spectrum changes with time: samples recorded live or read from a .rcspg file. No Qt here."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sample:
    seconds: float
    counts: np.ndarray
    ended_at: float | None = None  # Unix time


@dataclass
class Spectrogram:
    energies: np.ndarray
    samples: list = field(default_factory=list)
    name: str = ""
    serial: str | None = None
    live: bool = False      # recorded from the device: `energies` has its calibration, without the custom one

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.samples)

    def edges(self) -> np.ndarray:
        """Measurement time at which each sample begins, and at which the last one ends."""
        return np.concatenate(([0.0], np.cumsum([s.seconds for s in self.samples])))

    def section(self, start: float, end: float):
        """(counts, seconds, end date) of the samples with their middle between two times; None if there are none."""
        edges = self.edges()
        middle = (edges[:-1] + edges[1:]) / 2
        chosen = [s for s, m in zip(self.samples, middle) if start <= m <= end]
        if not chosen:
            return None
        return np.sum([s.counts for s in chosen], axis=0), sum(s.seconds for s in chosen), chosen[-1].ended_at

    def image(self, energies, rows: int, bins: int, max_kev: float) -> np.ndarray:
        """
        Counts of a rows x bins grid that divides the time and the energy up to `max_kev` in equal parts. The counts of
        a sample or a channel that falls in several cells are shared among them, and the last 4 channels (overflow) are
        left out.
        """
        counts = np.array([s.counts[:-4] for s in self.samples], dtype=float)
        step = np.gradient(energies)[:-4]
        channel_edges = np.append(energies[:-4] - step / 2, energies[-5] + step[-1] / 2)
        counts = counts @ _shares(channel_edges, np.linspace(0.0, max_kev, bins + 1))
        rows = min(rows, len(self.samples))
        edges = self.edges()
        return _shares(edges, np.linspace(0.0, edges[-1], rows + 1)).T @ counts


def _shares(old_edges, new_edges) -> np.ndarray:
    """Part of each old interval (row) that falls in each new one (column)."""
    low = np.maximum(old_edges[:-1, None], new_edges[None, :-1])
    high = np.minimum(old_edges[1:, None], new_edges[None, 1:])
    return np.clip(high - low, 0.0, None) / np.maximum(np.diff(old_edges), 1e-9)[:, None]


class Recorder:
    """
    Makes the samples from the readings of the device, which are the spectrum accumulated so far. What there was before
    the first reading is left out. When there are too many samples they are joined in pairs, and the next ones are longer.
    """
    MAX_SAMPLES = 720
    FIRST_INTERVAL_S = 10.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.spectrogram = None
        self._interval = self.FIRST_INTERVAL_S
        self._last = None  # (counts, seconds) at the end of the last sample

    def add(self, energies, counts, seconds, now, serial=None) -> bool:
        """New reading; whether it has completed a sample."""
        current = self.spectrogram
        if (current is None or not np.array_equal(current.energies, energies) or seconds < self._last[1]
                or np.any(counts < self._last[0])):  # another device, or it has been cleared
            self.reset()
            self.spectrogram = Spectrogram(np.array(energies), serial=serial or None, live=True)
            self._last = (np.array(counts), seconds)
            return current is not None
        if seconds - self._last[1] < self._interval:
            return False
        current.samples.append(Sample(seconds - self._last[1], counts - self._last[0], now))
        self._last = (np.array(counts), seconds)
        if len(current.samples) >= self.MAX_SAMPLES:
            pairs = zip(current.samples[::2], current.samples[1::2])
            current.samples = [Sample(a.seconds + b.seconds, a.counts + b.counts, b.ended_at) for a, b in pairs]
            self._interval *= 2
        return True
