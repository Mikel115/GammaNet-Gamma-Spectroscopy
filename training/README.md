# Training the network

The network only learns from simulated spectra. Real ones are used to test it, never to train it, and nothing in the simulator is fitted to them (see [below](#what-is-simulated)).

| File | Contents |
|---|---|
| `physics/gnmc.cc` | Geant4 program: response of the crystals, decays, self-absorption, shields, scattering and cosmic rays |
| `physics/jobs.py`, `physics/tables.py` | Its 724 runs, and how they are joined in `physics.npz` |
| `simulator.py` | Makes the spectra from those tables, on the GPU: samples, backgrounds, detectors and their defects |
| `composition_shapes.py` | Shapes of each source for the composition of a spectrum, `gammanet/model/shapes.npz`. It takes seconds, on the CPU |
| `ratio_shapes.py` | Pairs of isotopes in the same sample, `gammanet/model/ratios.npz`, for the page of isotope ratios. It takes seconds, on the CPU |
| `physics/shield.cc`, `shield_tables.py` | Dose that gets through each material, `gammanet/model/shields.npz`, for the page of shielding and dose |
| `network.py` | The network in PyTorch. `gammanet/network.py` is the same one in NumPy, for the app |
| `train.py` | The training |

```powershell
pip install torch
python training/train.py --name large --size large --hours 8 --batch 640 --lr 7e-4
python training/train.py --name medium --hours 6 --batch 768 --lr 9e-4 --teacher training/runs/large/network.npz
```

This is how the first network was made, in 14 hours with an RTX 3080. The large one, with 17.9 million parameters, learned from 79 million spectra. The medium one, with 7.6 million, learned from 70 million more, with their labels and the answers of the large one: it is as good, and takes less than half the space and the time.

The network of the app is the second one. It goes on from the first one, with the simulator corrected (see [below](#what-is-simulated)), in 8.4 hours more and 92 million spectra:

```powershell
python training/train.py --name pilot --start training/runs/medium/checkpoint.pt --hours 0.42 --batch 768 --lr 3e-4
python training/train.py --name large2 --size large --start training/runs/large/checkpoint.pt --hours 4 --batch 640 --lr 4e-4
python training/train.py --name medium2 --start training/runs/pilot/checkpoint.pt --hours 4 --batch 768 --lr 5e-4 --teacher training/runs/large2/network.npz
```

The simulator was also corrected a little between some of these steps, so a new training will not give exactly the same network.

It needs a [PyTorch build with CUDA](https://pytorch.org/get-started/locally/). The result is `training/runs/<name>/network.npz`; copy it to `gammanet/model/` to use it in the app. If the training stops, the same command goes on from the last checkpoint.

## What is simulated

- **Physics.** Geant4 11.4 follows the photons and electrons, with the decay data that it takes from ENSDF. The models of the detector are a CsI(Tl) crystal of 14 mm (Radiacode 110), another of 10 mm (101, 102, 103) and one of GAGG of 10 mm (103G), inside a simplified device with its case, board and battery. The light that a crystal gives is not proportional to the energy, which moves the edges and valleys of a spectrum with respect to its peaks: it follows the measurements of [CsI(Tl)](https://arxiv.org/abs/2207.06696) and [GAGG](https://arxiv.org/abs/2308.06759).
- **Samples.** 117 nuclides in 12 kinds of sample, from a point source to a rock, a tungsten rod or the glaze of an old dish, with their self-absorption and the X-rays that their own radiation makes in them; eight materials as shields; the photons that come back from the table and the walls, above all those that turn back just behind the source or the detector; betas that reach the crystal, and photons that add up when the source touches the detector.
- **Backgrounds.** Potassium, uranium and thorium in the walls, the scattering in the walls and in what there is in a room, the radon of the air and the showers of cosmic rays, also inside a lead box or in a plane. In most spectra the network also receives the background that the user would have measured before, which is not exactly the one under the sample: another day, elsewhere in the house or in another place. A large sample also changes the background under it: it hides part of it and turns part into photons of less energy.
- **Defects.** Resolution, low-energy threshold, noise, pulses that pile up, smooth errors of the efficiency, the 256 channels and the resolution of the first devices, perhaps worse, and the energy calibration: a polynomial that goes through a few known peaks cannot follow the light of the crystal between and beyond them, and some devices are 2 or 3% off. All of them are at random and more than is usual, so that the network does not depend on what the simulation may have wrong.
- **Unknown sources.** Nuclides that are not in the list, and invented ones with random lines, so that the network can say that there is something that it does not know.

Comparing the first versions with real spectra, our own and others that people have published, showed what was missing: the matter between the walls and the detector, the lead in the glaze of old dishes, the X-rays that betas make in heavy samples, the energy that they lose before the crystal, the light of the crystal, larger calibration errors, at low energies and in the whole range, the small pulses near the threshold, bundles of tungsten rods, and that the shape of a source can be a few percent off also at the scale of a peak. All of it was added from physics and with wide ranges, without fitting any number to those spectra, but it means that they are not a completely independent test. For that there are others that were not looked at until the network was finished (`UNSEEN` in `bench/public_spectra.py`).

The first network made the same mistakes with several of those: I-123 besides Ba-133, an unknown source besides Co-60, and uranium or a beta emitter in weak samples with cesium. They came from two things that were missing or too weak, the photons that turn back behind the source and the detector, and the change that the sample makes in the background. With both in the simulator, the first network names something wrong in 6.8% of the simulated spectra with a background, instead of 0.7%. After training with them, the second one makes a third of the mistakes of the first in the spectra that showed the problem, but only a tenth fewer in others that had not been looked at (see [the benchmark](../bench/README.md#the-two-networks)).

To repeat the Geant4 runs you need Geant4 11.4 with its data files, and about an hour with four cores:

```bash
cd training/physics
cmake -B build && cmake --build build
python jobs.py 4
python tables.py
```
