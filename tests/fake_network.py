"""A network that always gives the same answer, for the tests of the window."""
import numpy as np

from gammanet.verdict import BETA, UNKNOWN


class FakeNetwork:
    labels = ["Am-241", "Co-60", "Cs-137", "K-40", "Serie Th-232", BETA, UNKNOWN]

    def __init__(self, probabilities):
        self.probabilities = np.array([probabilities.get(label, 0.01) for label in self.labels])

    def __call__(self, energies, counts, background=None, factor=0.0):
        self.received = energies, counts, background, factor
        return self.probabilities, self.probabilities
