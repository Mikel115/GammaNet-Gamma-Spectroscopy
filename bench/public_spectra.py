"""
Real spectra that other people have published, measured with four models of Radiacode. Only to test: nothing in the
training or in the simulator comes from them.

    python bench/public_spectra.py      downloads them to bench/data/public (they are not in this repository)

CASES were compared with the simulated ones while the simulator was being written, to find out which effects were
missing. SECOND were not looked at until the first network was finished; its mistakes with them showed what the simulator
of the second one needed. UNSEEN have not been looked at until the second one was finished, so they are the test that says
how it does.

Sources, at a fixed version:
  github.com/ckuethe/radiacode-tools                (c) Chris Kuethe, MIT        RadiaCode-102 and 103
  github.com/Fisicas/radiacode-flight-spectroscopy  (c) Michael Nelson, CC BY 4.0   RadiaCode-103
  github.com/HighWay777/RadiaCode-Spectrometer      (c) VH Electronics, MIT      RadiaCode-110
  github.com/martintondel02/radiadash               (c) Martin Tondel, MIT       RadiaCode-110
  github.com/juhele/opengeodata                     (c) National Radiation Protection Institute (SÚRO), Prague, CC BY-SA 4.0,
                                                    and data of Peter Bossew, dosemap.org and Mike Busyrev   RadiaCode-101
  github.com/r00tat/ffn-hydrantenmap                (c) r00tat, GPL 3.0          RadiaCode-101
  github.com/dmamontov/periodic-table               (c) Dmitrii Mamontov, MIT    RadiaCode-102, from the copy that is in
                                                    github.com/staticx57/AlphaHoundGUI
  github.com/Antonille/SpectraKit                   (c) Scott Antonille, PolyForm Noncommercial 1.0.0   RadiaCode-102
  github.com/Am6er/BecqMoni                         (c) Am6er, GPL 2.0           RadiaCode-101 and 103
  github.com/usenix17/radiacode_plot                no licence is given          RadiaCode-110
"""
import io
import json
import os
import sys
import urllib.parse
import urllib.request
import zipfile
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
    "suro": "juhele/opengeodata/535a9bdc52d5c43488c378ad8b64bbb8a49e4173/amateur_spectrometry/_SURO_data/Spectra_XML",
    "firefighters": "r00tat/ffn-hydrantenmap/32472a6c85cbf2309d5cdf1fe4c6af4c7eac9556/examples",
    "elements": "staticx57/AlphaHoundGUI/b59974816a902cb9bf694cbb79d23f169a3b460e/backend/tests/data/web_spectra/dmamontov",
    "spectrakit": "Antonille/SpectraKit/1fb3974cc1581ee2ec04e6b54a7b0ded980d7e6d/data/snapshots/20260815",
    "becqmoni": "Am6er/BecqMoni/1794cceb89bfa47d26f311fd0bb6210cf6c6e83f/tools/CORPUS/corpus/spectra",
    "plot": "usenix17/radiacode_plot/2300f4a12a2ab90d205bb62a87d4677b0b832498",
    "community": "juhele/opengeodata/535a9bdc52d5c43488c378ad8b64bbb8a49e4173/amateur_spectrometry/Community_data",
}
TH, RA, U, PURIFIED = "Serie Th-232", "Serie Ra-226", "Serie U-238", "Uranio purificado (sin Ra)"
OLD, ACTIVATION, BETA = "Fallout (Fisión persistente)", "Activación / Material fisible", "Emisor beta puro (Sr-90)"
NATURAL = ("K-40", TH, RA, U)


@dataclass
class Case:
    name: str
    path: str                  # repository/file, or repository/archive.zip/file
    truth: tuple = ()          # what has to be named; each one is a class or a set of equally right ones
    acceptable: tuple = ()     # may also appear: it is in the sample, or in the room
    background: str = ""       # another case, measured by the same device, or "-" if the one in the file is not a background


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
# Each file brings the background of the same device. The sources of SÚRO were at 10 cm
SECOND = [
    Case("Office", "suro/01_spectra_natural_background.zip/01_spectrum_background_office_20_min.xml"),
    Case("Lawn", "suro/01_spectra_natural_background.zip/23_spectrum_outside_grass_50_min.xml", acceptable=NATURAL),
    Case("Bottle of radon", "suro/02_spectra_radon_bottle.zip/11_spectrum_radon_bottle_1hour.xml", ({RA, U},)),
    Case("Potassium fertilizer", "suro/03_spectra_potassium_fertilizer.zip/03_spectrum_potassium_fertilizer.xml", ("K-40",)),
    Case("Uranium glass", "suro/04_spectra_uranium_glass.zip/04_spectrum_uranium_glass.xml", (PURIFIED,)),
    Case("Uraninite", "suro/05_spectra_uraninite-pitchblende.zip/05_spectrum_pitchblende-uraninite.xml", ({RA, U},)),
    Case("Uranium mine, building", "suro/06_spectra_Jachymov_Retizkarna.zip/17_spectrum_Jachymov_Retizkarna_loc4.xml", ({RA, U},), NATURAL),
    Case("Uranium mine, garden", "suro/06_spectra_Jachymov_Retizkarna.zip/12_spectrum_Jachymov_Berghof_summerhouse.xml", (set(NATURAL),), NATURAL),
    Case("Tritium keychain", "suro/07_spectra_tritium_keychain.zip/19_spectrum_tritium_keychain_4hours.xml"),   # its X-rays are too weak
    Case("Cs-137", "suro/08_spectra_EG_3X_source_Cs-137.zip/29_spectrum_EG_3X_source_Cs-137.xml", ("Cs-137",)),
    Case("Co-60", "suro/09_spectra_EG_3X_source_Co-60.zip/33_spectrum_EG_3X_source_Co-60.xml", ("Co-60",)),
    Case("Co-60 + Cs-137", "suro/10_spectra_EG_3X_sources_Co-60_and_Cs-137.zip/38_spectrum_EG_3X_source_Co-60_and_Cs-137.xml", ("Co-60", "Cs-137")),
    Case("Am-241", "suro/11_spectra_EG_3X_source_Am-241.zip/46_spectrum_EG_3X_source_Am-241.xml", ("Am-241",)),
    Case("Sr-90, ice detector", "suro/12_spectra_RIO-3_ice_detector_Sr-90_and_Y-90.zip/51_spectrum_RIO-3_ice_detector_Sr-90_and_Y-90.xml", (BETA,)),
    Case("Granodiorite", "suro/13_spectra_granodiorite_rock.zip/53_spectrum_granodiorite.xml", (set(NATURAL),), NATURAL),
    Case("Residue with thorium", "suro/14_spectra_thorium-rich_material.zip/61_spectrum_thorium_material.xml", (TH,), NATURAL),
    Case("Ba-133", "suro/15_spectra_EG_3_source_Ba-133.zip/67_spectrum_EG_3_source_Ba-133.xml", ("Ba-133",)),
    Case("Co-57", "suro/16_spectra_EG_3X_source_Co-57.zip/75_spectrum_EG_3X_source_Co-57.xml", ("Co-57",)),
    Case("Eu-152", "suro/17_spectra_EG_3_source_Eu-152.zip/81_spectrum_EG_3_source_Eu-152.xml", ("Eu-152",)),
    Case("I-131", "suro/18_spectra_ER_X_source_I-131.zip/85_spectrum_ER_X_source_I-131.xml", ("I-131",)),
    Case("Flight at 10,500 m", "community/Spectrum_2022-05-14_23-07-12_airplane_10500m.xml"),
    Case("Flight AER-MOW", "community/RadiaCode_data_Mike Busyrev.zip/2022-04-22 sochi msk.xml"),
    Case("Patient with Tc-99m", "community/Tc-99m_old_man_in_a_bus.xml", ("Tc-99m",)),
    Case("Potassium chloride", "community/Bossew_spectra_01_K-40.zip/K-40-1--2024-03-02 13-26-43.xml", ("K-40",)),
    Case("Sediment, Danube", "community/Bossew_spectra_02_Danube_sediment.zip/Sediment_Danube--2024-03-02 13-22-16.xml",
         ({*NATURAL, "Cs-137", OLD},), (*NATURAL, "Cs-137", OLD)),
    Case("Copper slag", "community/Bossew_spectra_03_Schlackenstein.zip/2024-02-27_Schlackenstein.xml", ({RA, U},), NATURAL),
    Case("Monazite, Brazil", "community/Bossew_spectra_04_Monazite.zip/2024-04-16_Monazite-Guarapari-Brazil.xml", (TH,), NATURAL),
    Case("Monazite, India", "community/Bossew_spectra_04_Monazite.zip/2024-04-16_Monazite-Kerala-India.xml", (TH,), NATURAL),
    Case("Monazite, Sri Lanka", "community/Bossew_spectra_04_Monazite.zip/2024-04-17_Monazite-Sri_Lanka.xml", (TH,), NATURAL),
    Case("Uranium glass, 2", "community/Bossew_spectra_05_Uranium_glass_and_uraninite.zip/2024-04-17_U-glass.xml", (PURIFIED,)),
    Case("Uraninite, 2", "community/Bossew_spectra_05_Uranium_glass_and_uraninite.zip/2024-04-17_Uraninite.xml", ({RA, U},)),
    Case("Caldasite", "community/Bossew_spectra_06_Brazil-Pocos_de_Caldas.zip/2024-04-17_Caldasite.xml", ({RA, U},), NATURAL),
    Case("Morro do Ferro", "community/Bossew_spectra_06_Brazil-Pocos_de_Caldas.zip/2024-04-17_Morro_do_Ferro.xml", (TH,), NATURAL),   # ore of thorium
    Case("Cs-137, 2", "community/Dosemap.org_spectra_01_Cs-137_OSGI_source.zip/Dosemap.org_spectra_01_Cs-137_OSGI_source.xml", ("Cs-137",)),
    Case("Mushrooms, Belarus", "community/Dosemap.org_spectra_02_Cs-137_Belarus_mushrooms.zip/Dosemap.org_spectra_02_Cs-137_Belarus_mushrooms.xml",
         ({"Cs-137", OLD},), ("K-40",)),
    Case("Polluted soil", "community/Dosemap.org_spectra_03_Cs-137_Russia_Kirovo-Chepetsk_soil.zip/Dosemap.org_spectra_03_Cs-137_Russia_Kirovo-Chepetsk_soil.xml",
         ({"Cs-137", OLD},), NATURAL),
    Case("Polluted soil, 2", "community/Dosemap.org_spectra_04_Cs-137_Russia_Kirovo-Chepetsk_soil.zip/Dosemap.org_spectra_04_Cs-137_Russia_Kirovo-Chepetsk_soil.xml",
         ({"Cs-137", OLD},), NATURAL),
    Case("K-40, 2", "community/RadiaCode_data_Mike Busyrev.zip/K-40.xml", ("K-40",)),
    Case("Thorium", "community/RadiaCode_data_Mike Busyrev.zip/Thorium.xml", (TH,)),
]
UNSEEN = [
    Case("Sr-90, RC-101", "firefighters/Sr-90.xml", (BETA,)),
    Case("Am-241, RC-101", "firefighters/Am-241.xml", ("Am-241",)),
    Case("Cs-137, RC-101", "firefighters/Cs-137.xml", ("Cs-137",)),
    Case("Co-60, RC-101", "firefighters/Co-60.xml", ("Co-60",)),
    Case("Am-241, smoke detector", "elements/am-95-his07.xml", ("Am-241",)),
    Case("Am-241, smoke detector 2", "elements/np-93-his07.xml", ("Am-241",)),
    Case("Plutonium, smoke detector", "elements/pu-94-rid6m.xml", ({"Am-241", ACTIVATION},), ("Am-241", ACTIVATION)),
    Case("Radium paint", "elements/ra-88-spd.xml", ({RA, U},)),
    Case("Radium paint, 2", "elements/rn-86-spd.xml", ({RA, U},)),
    Case("Radium lamp", "elements/ra-88-mazda0a2.xml", ({RA, U},)),
    Case("Thorium pendant", "elements/th-90-pendant.xml", (TH,), NATURAL),
    Case("Thoriated tungsten", "elements/th-90-wt20.xml", (TH,)),
    Case("Uranium glass beads", "elements/u-92-glass.xml", (PURIFIED,)),
    Case("Ni-63, spark gap", "elements/ni-28-r26.xml", acceptable=(BETA,)),   # its betas do not get out of the glass
    Case("Po-210", "elements/po-84-staticmaster.xml"),                         # it emits one photon in 100,000 decays
    Case("Lead shield", "elements/bg-lead-shield.xml"),
    Case("Table, 7.5 days", "spectrakit/background_tabletop_7.5d.xml", background="-"),
    Case("Autunite", "spectrakit/autunite_20260815__141748.xml", ({U, RA, PURIFIED},), (U, RA, PURIFIED)),
    Case("Watch hand", "spectrakit/radium_watch_hand.xml", ({RA, U},), background="Table, 7.5 days"),
    Case("Lepidolite", "spectrakit/lepidolite_1.2.xml", ("K-40",), (*NATURAL, BETA), background="-"),   # with Rb-87
    Case("Potassium salt", "spectrakit/potassium_salt_16h.xml", ("K-40",), background="-"),
    Case("Background, RC-110, 2", "plot/Background.xml"),
    Case("Wall with lead paint", "plot/Spectrum_18-02-2026.xml", acceptable=NATURAL, background="Background, RC-110, 2"),
    Case("In a pocket", "plot/Pocket.xml", acceptable=NATURAL, background="Background, RC-110, 2"),
    Case("Radium vial", "plot/Spectrum_19-02-2026.xml", ({RA, U},), background="Background, RC-110, 2"),
    # There is another one with potassium, but its energies are 90 keV off at the beginning of the scale
    Case("I-131, RC-101", "becqmoni/RC101_I131.xml", ("I-131",), background="-"),   # 4,000 counts per second; its background has another calibration
    Case("Charoite", "becqmoni/RC103_Charoite.xml", ({RA, U},), NATURAL),
    Case("Cs-137 at 0 cm", "becqmoni/RC103_Cs137_0cm.xml", ("Cs-137",)),
    Case("Cs-137 at 5 cm", "becqmoni/RC103_Cs137_50mm.xml", ("Cs-137",)),
    Case("Potassium chloride, 680 g", "becqmoni/RC103_K40.xml", ("K-40",)),
    Case("Lu-176", "becqmoni/RC103_Lu176.xml", ("Lu-176",)),
    Case("Thorium, 2", "becqmoni/RC103_Th232Village.xml", (TH,), NATURAL),
    Case("Thoriated tungsten, 2", "becqmoni/RC103_Th232WT20.xml", (TH,)),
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
    if case.background == "-":
        return None
    if case.background:
        return load(next(c.path for c in CASES + UNSEEN if c.name == case.background))
    if case.path.endswith(".xml"):
        s = read_spectra(os.path.join(FOLDER, case.path))[0].background
        if s is not None:
            return s.energies, s.counts, s.live_time_s
    return None


def main():
    for case in CASES + SECOND + UNSEEN:
        repository, _, rest = case.path.partition("/")
        target = os.path.join(FOLDER, case.path)
        if not os.path.exists(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            file, archived, member = rest.partition(".zip/")
            url = "https://raw.githubusercontent.com/" + urllib.parse.quote(f"{REPOSITORIES[repository]}/{file}{archived[:-1]}")
            with urllib.request.urlopen(url) as answer:
                content = answer.read()
            if archived:
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    content = z.read(next(name for name in z.namelist() if name.split("/")[-1] == member))
            with open(target, "wb") as f:
                f.write(content)
        _, counts, seconds = load(case.path)
        print(f"{case.name:22s} {counts.sum():12,.0f} counts in {seconds:8,.0f} s" + ("" if background_of(case) is None else "   with background"))


if __name__ == "__main__":
    main()
