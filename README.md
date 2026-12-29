<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="Logo: a gamma letter that turns into a spectrum peak" width="260">
  </picture>
</p>

<h1 align="center">GammaNet</h1>

GammaNet is a desktop application that reads the gamma spectrum of a Radiacode over USB, or from a saved file, and identifies isotopes in real time. It combines a neural network, which compares the whole spectrum with your own background and learned only from physics simulations, with rules that compare the peaks against a library of gamma lines.

![Spectrum and acquisition with a simulated spectrum of thorium, whose peaks are marked in blue](docs/screenshot.png)

*All the screenshots show simulated spectra, not real measurements.*

> [!WARNING]
> This is an experimental project. Do not use it for radiation safety, medical or legal decisions: it can give false positives and miss isotopes that are present.

GammaNet is a complement to the official Radiacode apps, not a replacement for them: it is for a deeper analysis of the spectra, live or saved. It is **source-available, not open source**: free for noncommercial use, but it cannot be modified or redistributed (see [License](#license)).

## What it does

- **Identifies** single isotopes, natural series, purified uranium, fission and activation products and more, with a confidence and the reasons for it.
- **Measures**: fits of the peaks, composition of the spectrum, activity in becquerels, age of thorium and enrichment of uranium.
- **Separates peaks that overlap**, with a calculation that uses the resolution of your detector and with a second neural network that looks for peaks.
- **Subtracts your own background**, which it remembers for each Radiacode, and recalibrates the energy with known sources.
- **Opens** the files of the Radiacode apps (`.xml`, `.csv`, `.rcspg`) without a detector, one by one or many at once, and **saves** `.xml`, `.n42`, `.spe`, `.csv` and PDF reports.
- **Watches** the count rate and the dose, with an alarm, a spectrogram and scheduled measurements.
- Calculates dose rates and shields, and has a library of about 50 isotopes.

In English and Spanish, with a light and a dark mode. The [user guide](docs/GUIDE.md) explains each function.

## Download for Windows

1. Download the `.zip` of the [latest release](https://github.com/Mikel115/GammaNet-Gamma-Spectroscopy/releases/latest), extract it and open `GammaNet.exe`. You do not need Python.
2. The program has no digital signature, so Windows may show a warning the first time: choose **More info** and **Run anyway**.
3. If **Connect USB** cannot open the Radiacode, accept the installation of the [WinUSB driver](docs/GUIDE.md#usb-driver-on-windows) that GammaNet offers.

Official builds are published only in the Releases of this repository, with their SHA-256 hash. The app tells you when there is a new version, and [installs it](docs/GUIDE.md#updates) if you want.

## Installation from the code

You need Python 3.10 or later and, to take measurements, a Radiacode connected over USB. It is developed on Windows.

```powershell
git clone https://github.com/Mikel115/GammaNet-Gamma-Spectroscopy.git
cd GammaNet-Gamma-Spectroscopy
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install libusb-package
```

`libusb-package` provides the USB library on Windows. PyTorch is only needed to train the neural network: the app runs it with NumPy.

Then open it with `python main.py`.

## First steps

1. Press **Connect USB**, open a [saved spectrum](docs/GUIDE.md#saved-spectra), or press **Simulation** to try the app.
2. Measure [your own background](docs/GUIDE.md#your-own-background) the first time. This erases the spectrum accumulated in the Radiacode.
3. Place the sample. The first result comes at 1,000 counts, and below about 20,000 it is less reliable.
4. Read the result in [**Analysis**](docs/GUIDE.md#analysis).

## How reliable it is

In 33 real spectra published by other people, which were not looked at until the neural network was finished:

| Counts | Names the source | Names something that is not there |
|---|---|---|
| 1,000 | 50% | 2% |
| 3,000 | 87% | 4% |
| 10,000 or more | 90% | 10% |

Known mistakes:

- Some thoriated tungsten rods are named together with Am-241.
- Weak radium can be named together with thorium, and weak Cs-137 with purified uranium.
- A strong Cs-137 source in a Radiacode 101 was named together with other fission products.
- Sr-90 behind 1 cm of plastic is not recognised.

Many classes, such as most medical isotopes, have only been tested with simulated spectra. The [benchmark](bench/README.md) has the details, the rest of the results and how to repeat the tests.

The network learns only from spectra simulated with [Geant4](https://geant4.web.cern.ch), never from real ones: see [how it was trained](training/README.md). The code and the build are described in [Development](docs/DEVELOPMENT.md).

## Privacy

The app sends nothing about you, your device or your measurements. It only asks GitHub for the latest version, which you can turn off in the settings. The `.xml` and `.n42` files include the serial number of the Radiacode: check them before sharing them.

## Support and feedback

- Support the project on [Ko-fi](https://ko-fi.com/gammanet).
- Send suggestions and questions with the [feedback form](https://tally.so/r/aOxWOy). Please use it instead of pull requests: the license does not allow modified versions.
- Share a measured spectrum with the [spectrum form](https://tally.so/r/rDKXOp).

## License

© 2026 GammaNet. The code, the trained model and the documentation are licensed under the [PolyForm Strict License 1.0.0](LICENSE). In short (the license text is what counts):

- **You can** read and review the code, and use the app free of charge for noncommercial purposes, such as personal, educational or research use.
- **You cannot** modify it, make new works based on it, redistribute it or use it commercially.

For any other use, ask for permission through the [feedback form](https://tally.so/r/aOxWOy).

The third-party libraries used by the application (including PySide6, pyqtgraph, NumPy, SciPy and radiacode) are not covered by this license and keep their own.

Unofficial project, not affiliated with or endorsed by Radiacode. It complements the official Radiacode apps and does not intend to replace them. "Radiacode" is a trademark of its respective owner.
