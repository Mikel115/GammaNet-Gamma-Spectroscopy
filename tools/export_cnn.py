"""
Write gammanet/model/gamma_cnn.npz, the weights the app reads, from training/gamma_cnn.pt. The training script
does it when it finishes.

    python tools/export_cnn.py
"""
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONVOLUTIONS = (0, 4, 8, 12)  # positions in GammaCNN1D.features; the batch normalisation is the next one
LINEAR = (2, 5)               # positions in GammaCNN1D.classifier
BATCH_NORM_EPS = 1e-5         # default of nn.BatchNorm1d


def export(state: dict, path: str):
    """`state` is the state_dict of a trained GammaCNN1D."""
    state = {name: tensor.detach().cpu().numpy().astype(np.float64) for name, tensor in state.items()}
    arrays = {}
    for i, n in enumerate(CONVOLUTIONS):
        norm = f"features.{n + 1}."
        factor = state[norm + "weight"] / np.sqrt(state[norm + "running_var"] + BATCH_NORM_EPS)
        arrays[f"conv{i}_weight"] = state[f"features.{n}.weight"] * factor[:, None, None]
        arrays[f"conv{i}_bias"] = (state[f"features.{n}.bias"] - state[norm + "running_mean"]) * factor + state[norm + "bias"]
    for i, n in enumerate(LINEAR):
        for kind in ("weight", "bias"):
            arrays[f"linear{i}_{kind}"] = state[f"classifier.{n}.{kind}"]
    np.savez(path, **{name: array.astype(np.float32) for name, array in arrays.items()})


if __name__ == "__main__":
    import torch
    export(torch.load(os.path.join(REPO, "training", "gamma_cnn.pt"), map_location="cpu", weights_only=True),
           os.path.join(REPO, "gammanet", "model", "gamma_cnn.npz"))
