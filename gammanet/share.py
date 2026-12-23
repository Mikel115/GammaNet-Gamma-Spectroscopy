"""
Files with which users share a spectrum to improve GammaNet. No Qt here.

They have what is needed to train and test: raw counts, calibration, time, background and detector model.
They leave out the serial number and the dates. The app sends nothing: the user attaches the file to a form.
"""
import json
import re

import numpy as np

FORMAT_VERSION = 1


def _spectrum(energies, counts, live_time_s) -> dict:
    return {
        "energies_kev": [round(float(e), 4) for e in np.asarray(energies)],
        "counts": [float(c) for c in np.asarray(counts)],
        "live_time_s": round(float(live_time_s), 1) if live_time_s else None,
    }


def detector_model(serial: str) -> str | None:
    """Model at the start of a serial number: "RC-110" for "RC-110-001234"."""
    match = re.match(r"(RC-\d{3}[A-Z]?)-", serial or "")
    return match.group(1) if match else None


def shared_spectrum(energies, counts, live_time_s, background=None, custom_calibration=None, app_version="",
                    serial="") -> dict:
    """
    `energies` is the device's own calibration; `custom_calibration`, its coefficients if the user has made one.
    Only the model is taken from `serial`.
    """
    data = {"format": "gammanet-spectrum", "version": FORMAT_VERSION, "app_version": app_version,
            "detector": detector_model(serial)}
    data.update(_spectrum(energies, counts, live_time_s))
    data["custom_calibration"] = [float(c) for c in custom_calibration] if custom_calibration else None
    # Field by field, so that the serial number and the date of the background never get in
    data["background"] = (
        _spectrum(background.energies, background.counts, background.live_time_s) if background is not None else None
    )
    return data


def save_shared_spectrum(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
