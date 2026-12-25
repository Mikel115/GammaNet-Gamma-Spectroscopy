# Benchmark

Measures what the app says with spectra whose contents are known, using its own code: the same reader of files, the same
network (`gammanet/model/network.npz`), the same peaks and the same verdict.

| Script | What it measures |
|---|---|
| `real_spectra.py` | Real spectra, whole and with fewer counts, with and without the background. Writes `results/real_spectra.md` |
| `weak_sources.py` | Samples that add between 5% and 100% to the background, mixed from our own spectra. Writes `results/weak_sources.md` |
| `simulated.py` | How weak each source can be, with spectra of the simulator of the training. Needs PyTorch |
| `public_spectra.py` | Downloads the spectra that other people have published, and says what each one contains |

```powershell
pip install -r requirements.txt
python bench/public_spectra.py
python bench/real_spectra.py
python bench/weak_sources.py
```

Class names appear in Spanish, as in the training ("Serie" means series).

## The real spectra

None of them has been used to train the network, which only learns from simulations. There are three groups:

- **Published, kept apart** (`UNSEEN` in `public_spectra.py`): 39 spectra measured with a Radiacode 101, most of them by the
  National Radiation Protection Institute of the Czech Republic (SÚRO). They were not looked at until the network was
  finished, so they are the best measure of how it does with somebody else's samples. Only one thing was changed after that,
  in the verdict: an excess without peaks is no longer taken for a beta emitter if the network sees something else as
  possible. Before, the granodiorite with the background was a mistake, and the wrong names of the last column were 8%
  instead of 6%.
- **Published, compared with the simulator** (`CASES`): 23 spectra of the Radiacode 102, 103 and 110. Together with ours, they
  showed which effects were missing in the first versions of the simulator (see [training](../training/README.md#what-is-simulated)).
- **Ours**, measured with a Radiacode 110. They are not in the repository (`.gitignore`), because the files contain the serial
  number of the device. `real_spectra.py` uses those that it finds in `bench/data/`: thorium (`Thorium-232.xml`), radium
  (`Radium-226.xml`), uranium glass (`Uranio.xml`), Sr-90, and a long background without a sample (`Fondo.xml`).

## How it is measured

- **Fewer counts**: the counts of a spectrum are drawn at random (binomial), which is the same as a shorter measurement.
- **Right**: the verdict names what is in the sample. For a mineral with uranium, the series of Ra-226 and of U-238 are both
  right.
- **Wrong**: it names something that is not in the sample. Potassium and the natural series can also be in the room, so they
  only count as wrong when there is a background to compare with.
- **Weak samples**: they are optimistic, because there is only one real background: half of it is the background of the user,
  and the other half is under the sample.
