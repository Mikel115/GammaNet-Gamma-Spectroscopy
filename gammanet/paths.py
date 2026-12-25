"""Files of the app. They are in the same place in the repository and inside the Windows build."""
import os

PACKAGE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE)  # folder of main.py; _internal in the Windows build

LOGO_PATH = os.path.join(ROOT, "docs", "logo-dark.svg")
NETWORK_PATH = os.path.join(PACKAGE, "model", "network.npz")
SIMULATION_PATH = os.path.join(PACKAGE, "model", "simulation.npz")   # spectrum of the simulation mode
