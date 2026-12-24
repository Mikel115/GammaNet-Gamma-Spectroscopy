"""Files of the app. They are in the same place in the repository and inside the Windows build."""
import os

PACKAGE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE)  # folder of main.py; _internal in the Windows build

LOGO_PATH = os.path.join(ROOT, "docs", "logo-dark.svg")
MODEL_PATH = os.path.join(PACKAGE, "model", "gamma_cnn.npz")
LABELS_PATH = os.path.join(PACKAGE, "model", "gamma_labels.json")
TEMPLATES_PATH = os.path.join(PACKAGE, "model", "templates.npz")
