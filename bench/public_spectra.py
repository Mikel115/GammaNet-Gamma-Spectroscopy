"""
Real spectra that other people have published, measured with three models of Radiacode. Only to test: nothing in the
training or in the simulator comes from them.

    python bench/public_spectra.py      downloads them to bench/data/public (they are not in this repository)

Sources, at a fixed version:
  github.com/ckuethe/radiacode-tools                (c) Chris Kuethe, MIT        RadiaCode-102 and 103
  github.com/Fisicas/radiacode-flight-spectroscopy  (c) Michael Nelson, CC BY 4.0   RadiaCode-103
  github.com/HighWay777/RadiaCode-Spectrometer      (c) VH Electronics, MIT      RadiaCode-110
  github.com/martintondel02/radiadash               (c) Martin Tondel, MIT       RadiaCode-110
"""
import json
import os
import sys
import urllib.request
from dataclasses import dataclass

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(BENCH_DIR))

from gammanet.spectra import read_spectra  # noqa: E402

FOLDER = os.path.join(BENCH_DIR, "data", "public")
REPOSITORIES = {
    "ckuethe": "ckuethe/radiacode-tools/1b8ee2ed8573bb788fc3c7f7039da6e4189efa9e/tests",
    "fisicas": "Fisicas/radiacode-flight-spectroscopy/79334b4e82065559e12ea2fe4d3ba58b908a668b",
    "highway": "HighWay777/RadiaCode-Spectrometer/9ae07e5b30015cd0f174e2eca1b1bc9b0c568d10/RadiaCode-Spectrometer/host/spectra",
    "radiadash": "martintondel02/radiadash/411e4437eef82ab84e51d80e4e5d417c32fc47fc/crates/radiadash-core/tests/fixtures",
}
TH, RA, U, PURIFIED = "Serie Th-232", "Serie Ra-226", "Serie U-238", "Uranio purificado (sin Ra)"
OLD, ACTIVATION = "Fallout (Fisión persistente)", "Activación / Material fisible"


@dataclass
class Case:
    name: str
    path: str
    truth: tuple = ()          # what has to be named; each one is a class or a set of equally right ones
    acceptable: tuple = ()     # may also appear: it is in the sample, or in the room
    background: str = ""       # another case, measured by the same device


# K-40 and traces of the natural series are in every background; without one to compare with, naming them is not a mistake
CASES = [
    Case("K-40", "ckuethe/data/K40.rcspg", ("K-40",)),
    Case("Am-241", "ckuethe/data/data_am241.xml", ("Am-241",)),
    Case("Th-232, 48 h", "ckuethe/data/data_th232_plus_background.xml", (TH,)),
    Case("Trinitite", "ckuethe/data/trinitite.xml", ({"Cs-137", OLD},), ("Am-241", "Eu-152", "Ba-133", "Co-60", ACTIVATION)),
    Case("Background, RC-102", "ckuethe/data_deadtime/bg.xml"),
    Case("Ba-133", "ckuethe/data_deadtime/Ba133_Eu152/Ba133_a.xml", ("Ba-133",), background="Background, RC-102"),
    Case("Eu-152", "ckuethe/data_deadtime/Ba133_Eu152/Eu152_b.xml", ("Eu-152",), background="Background, RC-102"),
    Case("Ba-133 + Eu-152", "ckuethe/data_deadtime/Ba133_Eu152/Ba133_a+Eu152_b.xml", ("Ba-133", "Eu-152"), background="Background, RC-102"),
    Case("Co-60", "ckuethe/data_deadtime/Co60_Cs137/Co60_a.xml", ("Co-60",), background="Background, RC-102"),
    Case("Cs-137", "ckuethe/data_deadtime/Co60_Cs137/Cs137_b.xml", ("Cs-137",), background="Background, RC-102"),
    Case("Co-60 + Cs-137", "ckuethe/data_deadtime/Co60_Cs137/Co60_a+Cs137_b.xml", ("Co-60", "Cs-137"), background="Background, RC-102"),
    Case("Am-241, RC-103", "fisicas/calibration/source_spectra/Am-241.xml", ("Am-241",)),
    Case("Ra-226, RC-103", "fisicas/calibration/source_spectra/Ra-226.xml", ({RA, U},)),
    Case("Th-232, RC-103", "fisicas/calibration/source_spectra/Th-232.xml", (TH,)),
    Case("Fiestaware, RC-103", "fisicas/calibration/source_spectra/U-238-U-235-FiestaWare.xml", (PURIFIED,)),
    Case("Flight ATL-LGA", "fisicas/data/raw/LGA_ATL-LGA.rcspg"),
    Case("Flight LGA-ATL", "fisicas/data/raw/LGA_LGA-ATL.rcspg"),
    Case("Flight MSP-ATL", "fisicas/data/raw/MSP_MSP-ATL.rcspg"),
    Case("Flight ATL-OMA", "fisicas/data/raw/OMA_ATL-OMA.rcspg"),
    Case("Background, RC-110", "highway/background.csv"),
    Case("Uranium ore, RC-110", "highway/uranium.csv", ({RA, U},), background="Background, RC-110"),
    Case("Lamp mantle, RC-110", "highway/thorium.csv", (TH,), background="Background, RC-110"),
    Case("Background, 14 days", "radiadash/rc110-spectrum.json"),
]


def load(path):
    """(energies, counts, seconds) of a downloaded file."""
    path = os.path.join(FOLDER, path)
    if path.endswith(".csv") or path.endswith(".json") or "/raw/" in path.replace("\\", "/"):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if path.endswith(".csv"):   # its own format, with the calibration in comments
            header = dict(line[2:].split(",", 1) for line in text.splitlines() if line.startswith("# ") and "," in line)
            counts = [float(line.split(",")[2]) for line in text.splitlines() if line[:1].isdigit()]
            coefficients, seconds = [float(header[f"calib_a{i}"]) for i in range(3)], float(header["duration_s"])
        elif path.endswith(".json"):
            data = json.loads(text)
            counts, coefficients, seconds = data["counts"], [data[f"a{i}"] for i in range(3)], data["duration_s"]
        else:                       # spectrogram of the iOS app
            data = json.loads(text)
            counts = np.sum([s["pulses"] + [0] * (data["channelCount"] - len(s["pulses"])) for s in data["spectrums"]], axis=0)
            coefficients, seconds = data["coefficients"], sum(s["collectTime"] for s in data["spectrums"])
        channel = np.arange(len(counts), dtype=float)
        energies = coefficients[0] + coefficients[1] * channel + coefficients[2] * channel ** 2
        return energies, np.asarray(counts, dtype=float), float(seconds)
    s = read_spectra(path)[0]
    return s.energies, s.counts, s.live_time_s


def background_of(case):
    """(energies, counts, seconds) of the background of the same device: the one saved in the file, or another case."""
    if case.background:
        return load(next(c.path for c in CASES if c.name == case.background))
    if case.path.endswith(".xml"):
        s = read_spectra(os.path.join(FOLDER, case.path))[0].background
        if s is not None:
            return s.energies, s.counts, s.live_time_s
    return None


def main():
    for case in CASES:
        repository, _, rest = case.path.partition("/")
        target = os.path.join(FOLDER, case.path)
        if not os.path.exists(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            url = f"https://raw.githubusercontent.com/{REPOSITORIES[repository]}/{rest}".replace("+", "%2B")
            with urllib.request.urlopen(url) as answer, open(target, "wb") as f:
                f.write(answer.read())
        _, counts, seconds = load(case.path)
        print(f"{case.name:22s} {counts.sum():12,.0f} counts in {seconds:8,.0f} s" + ("" if background_of(case) is None else "   with background"))


if __name__ == "__main__":
    main()
