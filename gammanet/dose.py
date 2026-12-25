"""
Dose rate near a source, with or without a shield. No Qt here.

It is the ambient dose equivalent H*(10), the quantity that dose meters show, of the photons of a point source. For
each energy: photons per decay, spread over a sphere, with the attenuation of the shield and its buildup, which are the
photons that get through after they have scattered in it. Both come from a simulation with Geant4 of a ball of the
material around the source (training/physics/shield.cc). Betas and neutrons are not counted.
"""
import numpy as np

# H*(10) per fluence, pSv cm2: ICRP publication 74, table A.21
KEV = (10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 4000)
PER_FLUENCE = (0.061, 0.83, 1.05, 0.81, 0.64, 0.55, 0.51, 0.53, 0.61, 0.89, 1.20, 1.80, 2.38, 2.93, 3.44, 4.38, 5.20, 6.90, 8.60, 11.1, 13.4)
LEAST = 1e-4          # share of the dose that gets through: the simulation does not say what happens below
MAX_CM = 1e5
BACKGROUND = 0.1      # usual dose rate outdoors and at home, µSv/h
PUBLIC_LIMIT = 1000.0  # µSv in a year, on top of the natural ones, for the public (ICRP 103)


class Shields:
    def __init__(self, path):
        with np.load(path) as data:
            self.energies = data["energies"].astype(float)
            self.sources = [str(name) for name in data["sources"]]
            self.materials = [str(name) for name in data["materials"]]
            self.density = dict(zip(self.materials, data["density"].astype(float)))
            photons, self._mu, self._depths, buildup = (data[k].astype(float) for k in ("photons", "attenuation", "depths", "buildup"))
        dose = np.exp(np.interp(np.log(self.energies), np.log(KEV), np.log(PER_FLUENCE)))
        self._dose = dict(zip(self.sources, photons * dose))     # pSv cm2 per decay
        # Beyond the last depth, the logarithm of the buildup goes on with its slope
        last, before = buildup[:, -1], buildup[:, -2]
        far = 10 * self._depths[-1]
        self._depths = np.append(self._depths, far)
        slope = (last - before) / (self._depths[-2] - self._depths[-3])
        self._buildup = np.concatenate([buildup, (last + slope * (far - self._depths[-2]))[:, None]], axis=1)

    def _through(self, material, cm):
        """Share of the dose of each energy that gets through."""
        i = self.materials.index(material)
        depth = self._mu[i] * cm
        k = np.clip(np.searchsorted(self._depths, depth, side="right"), 1, len(self._depths) - 1)
        f = np.minimum((depth - self._depths[k - 1]) / (self._depths[k] - self._depths[k - 1]), 1.0)
        column = np.arange(len(depth))
        return np.exp((1 - f) * self._buildup[i][k - 1, column] + f * self._buildup[i][k, column] - depth)

    def rate(self, source, becquerels, distance_cm, material=None, cm=0.0):
        """µSv/h at `distance_cm` from the source, with the air in between."""
        dose = self._dose[source] * self._through("Air", distance_cm)
        if material is not None and cm > 0:
            dose = dose * self._through(material, cm)
        return becquerels * float(dose.sum()) * 3600e-6 / (4 * np.pi * distance_cm ** 2)

    def transmission(self, source, material, cm, distance_cm=100.0):
        return self.rate(source, 1.0, distance_cm, material, cm) / self.rate(source, 1.0, distance_cm)

    def thickness(self, source, material, share, distance_cm=100.0):
        """Centimetres that let `share` of the dose through. None if it is less than what the simulation can say."""
        if share >= 1:
            return 0.0
        if share < LEAST:
            return None
        dose = self._dose[source] * self._through("Air", distance_cm)
        least = share * float(dose.sum())

        def more(cm):
            return float((dose * self._through(material, cm)).sum()) > least

        low, high = 0.0, 0.01
        while more(high):
            low, high = high, 2 * high
            if high > MAX_CM:
                return None
        for _ in range(40):
            middle = (low + high) / 2
            if more(middle):
                low = middle
            else:
                high = middle
        return high
