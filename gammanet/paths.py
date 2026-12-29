"""Files of the app. They are in the same place in the repository and inside the Windows build."""
import json
import os
import sys

PACKAGE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE)  # folder of main.py; _internal in the Windows build

LOGO_PATH = os.path.join(ROOT, "docs", "logo-light.svg")      # for a light background
ICON_LOGO_PATH = os.path.join(ROOT, "docs", "logo-dark.svg")  # for a dark one, as that of the window icon
NETWORK_PATH = os.path.join(PACKAGE, "model", "network.npz")
SIMULATION_PATH = os.path.join(PACKAGE, "model", "simulation.npz")   # spectrum of the simulation mode
SHIELDS_PATH = os.path.join(PACKAGE, "model", "shields.npz")  # photons of each source and what gets through each material
RATIOS_PATH = os.path.join(PACKAGE, "model", "ratios.npz")    # two isotopes of the same sample, for their ratio
SHAPES_PATH = os.path.join(PACKAGE, "model", "shapes.npz")   # of each source, for the composition
TAILS_PATH = os.path.join(PACKAGE, "model", "tails.npz")     # what a gamma line leaves out of its peak, for the refined peaks
PEAKS_PATH = os.path.join(PACKAGE, "model", "peaks_list.npz")     # the network that looks for the peaks


def config_dir() -> str:
    """Per-user configuration folder; GAMMANET_CONFIG_DIR overrides it (used for testing)."""
    override = os.environ.get("GAMMANET_CONFIG_DIR")
    if override:
        return override
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "GammaNet")


def user_data_dir() -> str:
    """Folder of settings.json and calibration.json: that of main.py or, in the .exe, the user's one."""
    if getattr(sys, "frozen", False):
        return config_dir()
    return ROOT


def write_json(path: str, data, indent=None):
    """Write it apart and put it in place at the end: if something fails, the previous file stays as it was."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
    os.replace(path + ".tmp", path)


SETTINGS_PATH = os.path.join(user_data_dir(), "settings.json")
