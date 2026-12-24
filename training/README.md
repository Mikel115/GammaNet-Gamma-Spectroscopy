# Training the network

The network only learns from simulated spectra. Real ones are used to test it, never to train it or to adjust the simulator.

| File | Contents |
|---|---|
| `physics/gnmc.cc` | Geant4 program: response of the crystals, decays, self-absorption, shields and scattering |
| `physics/jobs.py`, `physics/tables.py` | Its 694 runs, and how they are joined in `physics.npz` |
| `simulator.py` | Makes the spectra from those tables, on the GPU: samples, backgrounds, detectors and their defects |
| `network.py` | The network in PyTorch. `gammanet/network.py` is the same one in NumPy, for the app |
| `train.py` | The training |

```powershell
pip install torch
python training/train.py --name medium --hours 3
```

It needs a [PyTorch build with CUDA](https://pytorch.org/get-started/locally/). The result is `training/runs/<name>/network.npz`; copy it to `gammanet/model/` to use it in the app. If the training stops, the same command goes on from the last checkpoint.

## What is simulated

- **Physics.** Geant4 11.4 follows the photons and electrons, with the decay data that it takes from ENSDF. The models of the detector are a CsI(Tl) crystal of 14 mm (Radiacode 110), another of 10 mm (101, 102, 103) and one of GAGG of 10 mm (103G), inside a simplified device with its case, board and battery.
- **Samples.** 117 nuclides in 11 kinds of sample, from a point source to a rock, with their self-absorption; eight materials as shields; the photons that come back from the table and the walls; betas that reach the crystal, and photons that add up when the source touches the detector.
- **Backgrounds.** Potassium, uranium and thorium in the walls, the scattering inside a room, the radon of the air and cosmic rays, also inside a lead box or in a plane. In most spectra the network also receives the background that the user would have measured before, which is not exactly the one under the sample.
- **Defects.** Resolution, energy calibration, low-energy threshold, noise, pulses that pile up and smooth errors of the efficiency, all of them at random and more than is usual, so that the network does not depend on what the simulation may have wrong.
- **Unknown sources.** Nuclides that are not in the list, and invented ones with random lines, so that the network can say that there is something that it does not know.

To repeat the Geant4 runs you need Geant4 11.4 with its data files, and about an hour with four cores:

```bash
cd training/physics
cmake -B build && cmake --build build
python jobs.py 4
python tables.py
```
