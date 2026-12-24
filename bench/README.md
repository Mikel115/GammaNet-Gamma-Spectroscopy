# Benchmark with real spectra

Measures the CNN (`gammanet/model/gamma_cnn.npz`) and the rules (`gammanet/isotopes.py`) with **real** Radiacode spectra,
using the same code as the app (`gammanet/app.py`): the same file reader, the same CNN preprocessing
and the same Th-232 self-calibration.

## Usage

1. Copy the spectra exported from the Radiacode (`.xml`) into `bench/data/`, with the names that
   `common.py` expects (`REAL_SPECTRA`):
   - `Thorium-232.xml`: natural Th-232
   - `Radium-226.xml`: Ra-226 source
   - `Uranio.xml`: uranium glass ("uranio" is Spanish for uranium), measured in the same place as the background
   - `Fondo.xml`: long environmental background, without a sample ("fondo" is Spanish for background)

   They are not uploaded to the repository (`.gitignore`), because the files contain the serial number of the device.
2. Install the dependencies: `pip install -r requirements.txt torch matplotlib` (PyTorch is used by the simulator, not by the app)
3. Run: `python bench/run_bench.py`

The script writes `bench/results/report.md` and its plots. It takes less than a minute on a CPU.

Class names appear in Spanish, as in `gamma_labels.json` ("Serie" means series).

## What it measures

1. **Full spectra**: top-3 of each method.
2. **Shorter measurements**: binomial (Poisson) subsampling of the real spectrum, to simulate measurements of a few seconds or minutes.
3. **Real mixtures**: sum of the two spectra, subsampled in different proportions.
4. **Simulator versus reality**: compares the simulator in `training/train_cnn_gpu_chains_3.py` with the real spectra (resolution, efficiency and shape).
5. **Th-232 self-calibration**: errors before and after calibrating, and cross-validation with the Ra-226 spectrum.
6. **False positives with a real background**: the background in full and subsampled. The natural series are counted separately,
   because indoor radon can genuinely be seen. This background led to changes in the simulator (scattered hump and radon),
   so it is not a fully independent test.
7. **Purified uranium**: real uranium glass, raw and with the background subtracted. The rules were adjusted after seeing
   this spectrum, so for them it is not an independent test.
8. **Using the user's own background**: raw against net spectrum for the CNN and the rules, and how often the app marks a
   natural class as "possible background". The constants in `gammanet/background.py` were chosen before running it.

To add a new spectrum, copy it into `bench/data/` and add its label to `REAL_SPECTRA` in `common.py`.

## Weak samples

`python bench/weak_sources.py` compares the verdict with and without the fit of `gammanet/spectrum_fit.py`, in samples that
add between 5% and 100% to the background. It writes `bench/results/weak_sources.md` in about a minute. It is optimistic:
there is only one real background, and the limits of the fit were chosen while looking at these spectra.

## Synthetic test with bootstrap

`python bench/synthetic_test.py` evaluates the CNN with 40,000 new simulated spectra and computes the confidence
interval of the F1. It does not need the real spectra. It is useful for detecting overfitting, but it does not prove that
the simulator resembles reality. To compare models: `python bench/synthetic_test.py a.pt b.pt`.
