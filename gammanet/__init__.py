"""GammaNet: gamma spectrometry with a Radiacode. Open the app with main.py."""
import os

# Before NumPy is imported. By default OpenBLAS starts a thread for each core, and each one reserves memory and waits busy
# for work: with the small matrices of GammaNet, more than two only cost processor.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
