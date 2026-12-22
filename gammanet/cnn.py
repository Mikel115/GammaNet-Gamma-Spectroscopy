"""
The trained neural network, run with NumPy. No Qt and no PyTorch here.

PyTorch is only needed to train: importing it took most of the start of the app, and it was most of the size of the
Windows version. model/gamma_cnn.npz has the weights of training/gamma_cnn.pt (see tools/export_cnn.py), with each batch
normalisation already merged into its convolution, which gives the same result in one step.
"""
import numpy as np


class GammaCNN:
    """Same layers as GammaCNN1D of train_cnn_gpu_chains_3.py, in evaluation mode."""

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as data:
            self.convolutions = [(data[f"conv{i}_weight"], data[f"conv{i}_bias"]) for i in range(4)]
            self.linear = [(data[f"linear{i}_weight"], data[f"linear{i}_bias"]) for i in range(2)]

    def __call__(self, x) -> np.ndarray:
        """Probability of each class for one input of shape (2, 1024)."""
        x = np.asarray(x, dtype=np.float32)
        for i, (weight, bias) in enumerate(self.convolutions):
            outputs, inputs, size = weight.shape
            padded = np.pad(x, ((0, 0), (size // 2, size // 2)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=1)  # inputs, position, size
            x = windows.transpose(1, 0, 2).reshape(-1, inputs * size) @ weight.reshape(outputs, -1).T + bias
            x = np.maximum(x, 0.0).T
            groups = 2 if i < 3 else x.shape[1] // 16  # maximum of each pair; in the last one, 16 means
            x = x.reshape(outputs, -1, groups)
            x = x.max(axis=2) if i < 3 else x.mean(axis=2)
        (w0, b0), (w1, b1) = self.linear
        logits = w1 @ np.maximum(w0 @ x.reshape(-1) + b0, 0.0) + b1
        return 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
