# Benchmark

Measures what the app says with spectra whose contents are known, using its own code: the same reader of files, the same
network (`gammanet/model/network.npz`), the same peaks and the same verdict.

| Script | What it measures |
|---|---|
| `real_spectra.py` | Real spectra, whole and with fewer counts, with and without the background. Writes `results/real_spectra.md` |
| `weak_sources.py` | Samples that add between 5% and 100% to the background, mixed from our own spectra. Writes `results/weak_sources.md` |
| `refined_peaks.py` | Refined peaks in simulated spectra: false lines, pairs that are separated and size of the errors. Prints `results/refined_peaks.md` |
| `simulated.py` | How weak each source can be, with spectra of the simulator of the training. Needs PyTorch |
| `public_spectra.py` | Downloads the spectra that other people have published, and says what each one contains |

```powershell
pip install -r requirements.txt
python bench/public_spectra.py
python bench/real_spectra.py
python bench/weak_sources.py
python bench/refined_peaks.py 5 > bench/results/refined_peaks.md
```

Class names appear in Spanish, as in the training ("Serie" means series).

## The real spectra

None of them has been used to train the network, which only learns from simulations. There are three groups:

- **Published, kept apart** (`UNSEEN` in `public_spectra.py`): 33 spectra measured with the Radiacode 101, 102, 103 and 110.
  No network had seen them until the second one was finished, so they are the best measure of how it does with somebody else's
  samples. What each one contains was written down before, from what its author says, and has not been changed after that. The
  one published as Sr-90 clearly has the lines of thorium and Co-60 too, so both networks are "wrong" with it.
- **Published, compared with the simulator** (`CASES` and `SECOND`): 62 spectra. The first ones, together with ours, showed
  which effects were missing in the first versions of the simulator. The second ones, most of them by the National Radiation
  Protection Institute of the Czech Republic (SÚRO), were the independent test of the first network, and its mistakes with them
  showed what was missing in the simulator of the second one (see [training](../training/README.md#what-is-simulated)).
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

## The two networks

What the app says, with every spectrum and number of counts, from 1,000 to 100,000:

| Spectra | Network | Names the source | Names something that is not there |
|---|---|---|---|
| Kept apart | first | 80.9% | 7.9% |
| | second, in the app | 81.0% | 7.1% |

With the probabilities alone, from 80%, in the spectra compared with the simulator, the wrong names went from 1.7% to 0.5%. That
is more than in the group kept apart because those spectra had shown what to correct.

- **Better**: Ba-133 is no longer named with I-123, nor Co-60 with an unknown source, and a background measured elsewhere is
  mistaken less often for a beta emitter.
- **The same**: Am-241 besides some thoriated tungsten, whose own X-rays have almost the same energy, and thorium besides a
  weak radium source.
- **Worse**: very weak uranium, and Sr-90 behind 1 cm of plastic, which is no longer recognised.
