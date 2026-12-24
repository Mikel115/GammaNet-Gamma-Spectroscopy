<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="Logo: a gamma letter that turns into a spectrum peak" width="260">
  </picture>
</p>

<h1 align="center">GammaNet</h1>

GammaNet is a desktop application that reads the gamma spectrum of a Radiacode over USB, or from a saved file, and identifies isotopes in real time. It combines a neural network (CNN), which recognises the whole spectrum, with rules that compare the peaks against a library of gamma lines.

![The application in simulation mode, with Cs-137 and K-40](docs/screenshot.png)

*Screenshot of the simulation mode: not a real measurement.*

> [!WARNING]
> This is an experimental project. Do not use it for radiation safety, medical or legal decisions: it can give false positives and miss isotopes that are present.

> [!IMPORTANT]
> GammaNet is **source-available, not open source**. Anyone can read the code and use the app free of charge for noncommercial purposes, but not modify or redistribute it. See [License](#license).

## What it does

- Shows the live spectrum, with the counts, the measurement time and the estimated dose.
- Opens spectra saved with the Radiacode apps (`.xml`, `.csv`, `.rcspg`) and analyses them without a detector.
- Compares two spectra on the same plot, scaled by time.
- Saves the spectrum as a Radiacode `.xml` or as CSV.
- Gives the five most likely sources according to the CNN, which distinguishes 30 classes: single isotopes, natural series (Th-232, U-238, Ra-226), purified uranium, and fission or activation mixtures.
- Detects peaks and compares them with 196 gamma and X-ray lines from 51 labels (isotopes and artefacts).
- Remembers your own background for each Radiacode and subtracts it, scaled by time. It can be measured in the app or loaded from a file.
- Recalibrates the energy with Th-232, Ra-226, K-40, Cs-137, Co-60, Eu-152 or Na-22 sources.
- Tells you when there is a new version and, on Windows, installs it.
- Is available in English and Spanish.

## Download for Windows

Download the Windows `.zip` of the [latest release](https://github.com/Mikel115/GammaNet-Gamma-Spectroscopy/releases/latest), extract it and open `GammaNet.exe`. You do not need Python. The program has no digital signature, so Windows may show a warning the first time: choose **More info** and **Run anyway**.

Official builds are published only in the Releases of this repository, with their SHA-256 hash. Do not trust copies from other sites. If you prefer to run the code you have reviewed, follow the steps below.

### Updates

When it opens, GammaNet asks GitHub for the latest release, and shows a notice if it is newer than yours. **Update** downloads the `.zip`, checks its SHA-256 against the one GitHub publishes, and extracts it. **Restart and update** then replaces the program files and opens the new version. If anything fails, the version you had stays. Your settings, calibration and backgrounds are not touched.

The request to GitHub carries no data about you, your device or your measurements, but GitHub sees your IP address, as with any web page. You can turn the check off in the settings, and look for updates by hand in the **Help** menu. When you run the app from the code, or from a folder where it cannot write, the notice only links to the download page. Versions before 0.3.0 do not have this function: update them by hand.

### USB driver on Windows

GammaNet talks to the Radiacode through libusb, which on Windows can only open a device that uses the **WinUSB** driver. If **Connect USB** says that Windows found the Radiacode but cannot open it ("Operation not supported or unimplemented on this platform"), GammaNet offers to install WinUSB: answer **Yes** and accept the administrator prompt of Windows. It uses `wdi-simple.exe` from [libwdi](https://github.com/pbatard/libwdi), the library behind Zadig, which the Windows build ships (see `release/build_wdi.py`). If that fails, install WinUSB once with [Zadig](https://zadig.akeo.ie):

1. Connect the Radiacode and open Zadig.
2. In **Options**, tick **List All Devices**.
3. Choose your RadiaCode in the list (USB ID `0483 F123`).
4. Choose **WinUSB** as the driver and press **Replace Driver** (or **Install Driver**).
5. Unplug the Radiacode, plug it in again and press **Connect USB**.

This changes the driver of the Radiacode for every program on that computer. If another program stops seeing it over USB, go back to its previous driver in Device Manager (**Properties**, **Driver**, **Roll Back Driver**), or use that program over Bluetooth.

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

`libusb-package` provides the USB library on Windows. PyTorch is only needed to train the CNN: the app runs it with NumPy.

## Usage

```powershell
python main.py
```

1. Press **Connect USB**. Without a detector, open a [saved spectrum](#saved-spectra), or press **Simulation** to try the app.
2. Measure your own background the first time (see [below](#your-own-background)). The app loads it by itself whenever you connect that Radiacode.
3. Place the sample and let counts accumulate. The first result comes at 5,000 counts, and below about 20,000 the results are unreliable.
4. Read the verdict above the plot: what there is, how sure it is and why. The tables on the right have the details.

**Clear** also erases the spectrum accumulated in the Radiacode. Save it first if you want to keep it.

### Side bar

The button with three lines, in the top left corner, shows and hides the side bar (also Ctrl+B). At the top are the functions of the app: **Gamma spectrum**, [**Time plot**](#time-plot-and-alarm) and [**Spectrogram**](#spectrogram). Below them are the options of the one in use, and at the bottom the settings and the help. The app remembers whether you left it open.

### Verdict

It joins the neural network and the peaks. The network decides, because it makes far fewer mistakes than the peak rules in the [benchmark](bench/README.md), and the peaks confirm it:

- **High**: the network gives at least 80%, the peaks support it and there are at least 20,000 counts.
- **Medium**: one of the two is missing, or there are fewer than 20,000 counts.
- **Low**: both are missing.

If your own background is loaded, the app also fits the whole spectrum as your background plus the simulated shape of each class. The network does not know what your background is, so with a weak sample this fit decides:

- **The sample adds less than your background does**: the first name is the one that the fit gives, and the network can only add others that the fit also accepts. It counts as the 80% of the network for the confidence.
- **It adds less than 30%**: without the support of the fit, nothing is named.
- **It adds less than 10% and it looks like radium**: it is shown as background, because it may be just a change in the radon of the air.
- **It adds more than your background does**: the network decides, as without a background.

The families of fission and activation products always need the network. If you set the factor of the background by hand, the fit is not used.

Below 5,000 counts it says nothing, so a weak sample takes several minutes and a strong one takes seconds. It also says how many counts are missing, and whether what it sees may be just the natural background.

### Possible pure β emitter

Emitters such as Sr-90/Y-90 give no useful gamma peaks, only a continuous excess: betas that enter the detector and bremsstrahlung. If your background is loaded, the excess is large (at least 30% and 40 sigma) and there is no peak above 40 keV, the verdict is **Possible pure β emitter**, in a card of its own because no isotope has been identified, whatever the network says: in short measurements it sometimes sees gamma sources in that continuum. It does not say which isotope it is, and a gamma source behind a thick shield can look the same. It has only been tried with one source, the Sr-90 check source of a DP-5V.

### Area of the peaks

The table of detected peaks gives the net area of each one with its statistical error (1 sigma), as in `5,240 ± 2%`, and the plot colours the part that has been added up (it can be turned off in the settings). It is what stands above a straight line under the peak, so with peaks that overlap it is only approximate. Peaks whose area is less than 3 times its error are taken as noise: they are not shown and do not count as evidence of any isotope. The area is not an activity: that would need the efficiency of the detector.

### Scheduled measurement

It stops the measurement at the time or the number of counts you choose, shows at about what time it will end, warns you and, if you want, saves the spectrum as `.xml`; **Show in folder** takes you to it. If the connection fails before, it saves what there is. If you do not start from zero, what is already measured counts too. The Radiacode itself goes on accumulating.

### Time plot and alarm

Count rate and dose of each reading, as the Radiacode gives them: it already smooths them, but follows sudden changes. Useful to look for sources. The alarm compares the mean of the last three readings with the level you set, and shows and sounds from any of the functions. A vertical line marks in the plot when it went off, and you can choose among several sounds: selecting one plays it. Next to them is the volume. It is only a help: it does not replace a calibrated dosimeter. **Save as .csv** keeps the readings.

### Spectrogram

Shows how the spectrum changes with time. It is recorded by itself while you measure, in samples of 10 seconds that get longer in long measurements, and it also opens the `.rcspg` files of Radiacode. Drag the two lines to choose a section, and press **Identify isotopes** to analyse only that part. **Save spectrogram** writes a `.rcspg` that GammaNet can open again; it has not been tested with the Radiacode apps.

### Saved spectra

Press **Open spectrum…** (Ctrl+O) and drag the file to the rectangle, or look for it with **Browse files…**. You can also drop it on the main window at any time. The analysis is the same as in a live measurement.

| File | Contents |
|---|---|
| `.xml` | Spectrum with its calibration, time, serial number and, if it has one, its background. The best option |
| `.csv` | Energies and counts. The time is only known if it is in the name, as the Radiacode app writes it (`…_1426s.csv`) |
| `.rcspg` | [Spectrogram](#spectrogram): its samples are added up into one spectrum |
| `.zip` | Several of the above, to choose one |

- The background is the one saved in the file or, if there is none, the one you have stored for the device with that serial number.
- If the file does not say how long the measurement took, the background is not subtracted until you set the factor by hand.
- A file is shown with its own calibration. The one you make in GammaNet is only applied to live measurements.
- Opening a file stops reading the Radiacode, which keeps accumulating. Press **Connect USB** to go back to it.

**Compare** draws another saved spectrum over the current one, scaled to the same measurement time (or to the same counts, if a time is unknown). If the background is being subtracted, it is subtracted from both.

**Save** writes a Radiacode `.xml` with the raw counts, the calibration in use, the time, the background and the serial number of the device; or a `.csv` table with the spectrum as it is on screen.

### Settings

**Settings**, at the bottom of the side bar, opens the settings page: language, check for updates, reading interval, count rate unit, confirmation before clearing, plot elements and minimum peak significance. Changes apply immediately and are saved in `settings.json` (next to `main.py` or, in the `.exe` version, in `%APPDATA%\GammaNet`). The measurement does not stop while the page is open.

### Welcome window and help

When it opens, GammaNet shows a welcome window with the same links as the **Help** menu. Press **Start** to go on to the app.

The **Help** menu, at the bottom of the side bar, has **About GammaNet** (version, author and license), **Check for updates** and a link to support the project, **☕ Support GammaNet**, which opens [Ko-fi](https://ko-fi.com/gammanet).

Two more options open forms (`FEEDBACK_URL` and `SPECTRUM_URL` in `gammanet/about.py`):

- **Send feedback**, in the same menu, opens the [feedback form](https://tally.so/r/aOxWOy).
- **Share a spectrum**, in the side bar, saves a `.json` file and opens the [form](https://tally.so/r/rDKXOp) to attach it. The app sends nothing by itself. The file has the raw spectrum, the calibration, the measurement time, the detector model and your background, without the serial number or the dates.

### Your own background

The background depends on the place and on the detector, so nobody else's is valid for you. With the Radiacode connected, press **Measure background**, move any source at least 2 metres away and choose a time; several hours are recommended. Starting **erases the spectrum accumulated in the Radiacode**. You can also use the current spectrum (**Use current**) or a file (**Load file**), in any of the formats of the [saved spectra](#saved-spectra).

It is stored for that serial number in your user configuration folder (`%APPDATA%\GammaNet` on Windows), outside the repository. The app tells you when there is no background, when it is more than 30 days old and when the calibration of the device has changed.

With a background, the plot and the rules use the subtracted spectrum. The CNN always gets the raw one, because subtracting gave more false positives in most of our short measurements. If it detects K-40 or a natural series whose peaks do not clearly exceed your background, the table says **background?**. In measurements under about a minute this also happens with real sources.

### Energy calibration

With a live measurement of a known source on screen (not a saved file), open **Calibration**, choose **Calibrate with a source** and check the sources that you are measuring. The app looks for their lines and shows the error before and after, so you can decide whether to apply it. Each time it starts from the calibration of the device. It is saved in `calibration.json`, in the same folder as the settings; **Restore original calibration** removes it.

| Source | Lines (keV) |
|---|---|
| Th-232, with its daughters | 238.6, 583.2, 911.2, 2614.5 |
| Ra-226, with its daughters | 186.2, 351.9, 609.3, 1120.3, 1764.5 |
| Eu-152 | 121.8, 344.3, 778.9, 1408.0 |
| Co-60 | 1173.2, 1332.5 |
| Na-22 | 511.0, 1274.5 |
| Cs-137 | 661.7 |
| K-40 | 1460.8 |
| Am-241, only together with another source | 59.5 |

With lines from low energies to above 2000 keV (Th-232), a new curve is fitted. With fewer, the calibration of the device is kept and corrected with a straight line, or with a single factor. Two sources can be measured at the same time; the lines that they would hide from each other are not used.

Do not expect it to be exact at all the energies: in our Radiacode 110 the peaks are up to 1.5% away from their energies, and not in the same direction, so no simple curve corrects them all. Measured with ten lines of Th-232, Ra-226 and K-40, the mean error went from 0.89% to 0.91% calibrating with Th-232, to 0.74% with Ra-226 and to 1.81% with K-40 alone. It is worth it if your lines are clearly displaced.

## Results

| Test | Result |
|---|---|
| 40,000 simulated spectra | F1 of 0.937 (precision 0.968; recall 0.908) |
| Real Th-232, from 10,000 counts | Detected in 100% of the repetitions |
| Real Ra-226, from 10,000 counts | Detected in 100% of the repetitions |
| Real Ra-226, with 1,000–3,000 counts | Detected in 62–80% |
| Real Ra-226 adding 25% to the background, 10 minutes, with your background | Right verdict in 100% of the repetitions; 34% without the fit |
| Real background, from 10,000 counts | No artificial class detected by the CNN |

The real tests are subsamples of only three spectra: Th-232, Ra-226 and one background. The other classes have only been evaluated with simulated data. The rules give many more false positives than the CNN.

Details: [real spectra](bench/results/report.md), [weak samples](bench/results/weak_sources.md), [synthetic test](bench/results/synthetic_test.md) and [how to repeat the tests](bench/README.md).

## Training the CNN

This section documents how the model was made. The [license](#license) does not allow modified versions of the code or the model.

```powershell
pip install torch
python training/train_cnn_gpu_chains_3.py
```

Training simulates new spectra at every step from `gammanet/isotopes.py`. It takes about 24 minutes on an RTX 3080 and needs a [PyTorch build with CUDA](https://pytorch.org/get-started/locally/) to use the GPU. When it finishes, it overwrites `training/gamma_cnn.pt` and, in `gammanet/model/`, `gamma_cnn.npz` (the same weights, in the form the app reads) and `gamma_labels.json`: keep a copy if you want to compare models.

If you change `gammanet/isotopes.py`, the rules are updated immediately, but the CNN does not change until you retrain it.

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
| `training/` | Simulator, CNN training and the trained model in PyTorch. The app does not need it |
| `bench/` | Benchmark and results |
| `tests/` | Tests: `python -m unittest discover tests` |
| `tools/ensdf_lines.py` | Calculation of the lines from ENSDF |
| `tools/export_cnn.py` | Writes `gamma_cnn.npz` from `gamma_cnn.pt` |
| `tools/export_templates.py` | Writes `templates.npz`, the shapes of the fit, from the simulator |
| `release/` | Packaging of the Windows version |
| `docs/` | Logo and images |

The main files in `gammanet/`:

| File | Contents |
|---|---|
| `app.py` | Main window |
| `background.py` | Storage and use of the user's background, and peak detection |
| `isotopes.py` | Line library and identification rules |
| `cnn.py` | Runs the CNN with NumPy |
| `calibration.py`, `calibration_dialog.py` | Energy calibration with known sources |
| `model/` | Trained model, in the form the app reads, and its classes |
| `verdict.py` | Verdict: joins the CNN, the fit and the peaks |
| `spectrum_fit.py` | Fit of the whole spectrum with the user's background |
| `spectra.py` | Reading and writing of spectrum files |
| `spectrogram.py`, `spectrogram_page.py` | Spectrogram and its page |
| `rate_page.py`, `alarm_sound.py` | Time plot and alarm |
| `share.py` | File for sharing a spectrum |
| `updater.py` | Search and installation of new versions |
| `usb_driver.py` | Installation of the USB driver on Windows |
| `i18n.py` | Interface texts in English and Spanish |
| `about.py` | "About" dialog, version and donations link |

## Data and privacy

The gamma lines come from ENSDF: *From ENSDF database as of December 20, 2026. Version available at http://www.nndc.bnl.gov/ensarchivals/*. They are downloaded through the IAEA LiveChart API and recalculated with `python tools/ensdf_lines.py`.

Radiacode `.xml` files include the serial number of the device. So do those saved by GammaNet. Those you copy into `bench/data/` are kept out of Git; check any others before sharing them.

The structure of the `.rcspg` files was learnt from [radiacode-tools](https://github.com/ckuethe/radiacode-tools), by Chris Kuethe.

## Support and feedback

- Support the project on [Ko-fi](https://ko-fi.com/gammanet).
- Send suggestions and questions with the [feedback form](https://tally.so/r/aOxWOy).
- Share a measured spectrum with the [spectrum form](https://tally.so/r/rDKXOp) (see [Help](#help)).

Please use the forms instead of pull requests: the license does not allow modified versions.

## License

© 2026 Miguel García Sanz. The code, the trained model and the documentation are licensed under the [PolyForm Strict License 1.0.0](LICENSE). In short (the license text is what counts):

- **You can** read and review the code, and use the app free of charge for noncommercial purposes, such as personal, educational or research use.
- **You cannot** modify it, make new works based on it, redistribute it or use it commercially.

For any other use, ask for permission through the [feedback form](https://tally.so/r/aOxWOy).

The third-party libraries used by the application (including PySide6, pyqtgraph, NumPy, SciPy and radiacode) are not covered by this license and keep their own.

Unofficial project, not affiliated with or endorsed by Radiacode. "Radiacode" is a trademark of its respective owner.
