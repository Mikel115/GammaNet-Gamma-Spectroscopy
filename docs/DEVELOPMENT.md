# Development

For those who want to review the code. The [license](../README.md#license) does not allow modified versions.

## Building the .exe

On Windows, with a separate environment without PyTorch:

```powershell
python -m venv build\venv
build\venv\Scripts\python.exe -m pip install -r requirements.txt libusb-package pyinstaller
build\venv\Scripts\python.exe release\build.py
```

The result is in `dist/`: the program folder and the `.zip` to publish. `GammaNet.exe` needs the `_internal` folder next to it.

## Files

| File | Contents |
|---|---|
| `main.py` | Opens the app |
| `gammanet/` | Code of the app |
| `training/` | Physics, simulator and training of the network. The app does not need it |
| `bench/` | Benchmark and results |
| `tests/` | Tests: `python -m unittest discover tests` |
| `tools/ensdf_lines.py` | Calculation of the lines from ENSDF |
| `release/` | Packaging of the Windows version |
| `docs/` | Logo and images |

The main files in `gammanet/`:

| File | Contents |
|---|---|
| `app.py` | Main window |
| `background.py` | Storage and use of the user's background, and peak detection |
| `isotopes.py` | Line library and identification rules |
| `network.py` | Runs the neural network with NumPy |
| `calibration.py`, `calibration_dialog.py` | Energy calibration with known sources |
| `model/` | Trained network, the shapes of the sources, what gets through each shield, and the spectrum of the simulation mode |
| `verdict.py` | Verdict: joins the network and the peaks |
| `regions.py`, `regions_page.py` | Fit of the peaks in the regions of interest and their page |
| `composition.py`, `composition_page.py` | Composition of the spectrum and its page |
| `activity.py`, `activity_page.py` | Activity of the sources, calibration of the efficiency, and their page |
| `nuclides.py`, `nuclides_page.py` | Library of isotopes, evidence of each one in the spectrum, and their page |
| `dose.py`, `dose_page.py` | Dose rate of a source behind a shield, and its page |
| `batch.py`, `batch_page.py` | Analysis of many files, sum of spectra, and their page |
| `quality.py`, `quality_page.py` | Control charts of a check source, and their page |
| `widgets.py` | Tables and empty pages that several pages share |
| `report.py` | PDF report |
| `theme.py`, `theme_switch.py` | Colours of the light and the dark mode, and the switch between them |
| `spectra.py` | Reading and writing of spectrum files |
| `spectrogram.py`, `spectrogram_page.py` | Spectrogram and its page |
| `rate_page.py`, `alarm_sound.py` | Time plot and alarm |
| `share.py` | File for sharing a spectrum |
| `updater.py` | Search and installation of new versions |
| `usb_driver.py` | Installation of the USB driver on Windows |
| `i18n.py` | Interface texts in English and Spanish |
| `about.py` | "About" dialog, version and donations link |

## Sources of the data

The gamma lines come from ENSDF: *From ENSDF database as of December 20, 2026. Version available at http://www.nndc.bnl.gov/ensarchivals/*. They are downloaded through the IAEA LiveChart API and recalculated with `python tools/ensdf_lines.py`.

The structure of the `.rcspg` files was learnt from [radiacode-tools](https://github.com/ckuethe/radiacode-tools), by Chris Kuethe.
