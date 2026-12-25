"""Files of the app. They are in the same place in the repository and inside the Windows build."""
import os

PACKAGE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE)  # folder of main.py; _internal in the Windows build

LOGO_PATH = os.path.join(ROOT, "docs", "logo-light.svg")      # for a light background
ICON_LOGO_PATH = os.path.join(ROOT, "docs", "logo-dark.svg")  # for the dark one of the window icon
NETWORK_PATH = os.path.join(PACKAGE, "model", "network.npz")
SIMULATION_PATH = os.path.join(PACKAGE, "model", "simulation.npz")   # spectrum of the simulation mode
SHIELDS_PATH = os.path.join(PACKAGE, "model", "shields.npz")  # photons of each source and what gets through each material
RATIOS_PATH = os.path.join(PACKAGE, "model", "ratios.npz")    # two isotopes of the same sample, for their ratio
SHAPES_PATH = os.path.join(PACKAGE, "model", "shapes.npz")   # of each source, for the composition
