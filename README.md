<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="Logo: a gamma letter that turns into a spectrum peak" width="260">
  </picture>
</p>

<h1 align="center">GammaNet</h1>

GammaNet is a desktop application that reads the gamma spectrum of a Radiacode over USB, or from a saved file, and identifies isotopes in real time. It combines a neural network, which compares the whole spectrum with your own background and learned only from physics simulations, with rules that compare the peaks against a library of gamma lines.

![The page Analysis with a simulated spectrum of Cs-137](docs/screenshot.png)

*All the screenshots show simulated spectra, not real measurements.*

> [!NOTE]
> GammaNet is a **complement to the official Radiacode apps, not a replacement for them**. Keep using the official ones for the everyday use of your Radiacode, its settings and its firmware. GammaNet is for afterwards: a deeper analysis of the spectra, which can also be the files that you save with the official apps.

> [!WARNING]
> This is an experimental project. Do not use it for radiation safety, medical or legal decisions: it can give false positives and miss isotopes that are present.

> [!IMPORTANT]
> GammaNet is **source-available, not open source**. Anyone can read the code and use the app free of charge for noncommercial purposes, but not modify or redistribute it. See [License](#license).

## What it does

- Shows the live spectrum, with the counts, the measurement time and the estimated dose.
- Opens spectra saved with the Radiacode apps (`.xml`, `.csv`, `.rcspg`) and analyses them without a detector.
- Compares two spectra on the same plot, scaled by time.
- Saves the spectrum as a Radiacode `.xml`, or as `.n42`, `.spe` or `.csv` for other programs.
- Gives the most likely sources according to the neural network, which distinguishes 35 classes: single isotopes, natural series (Th-232, U-238, Ra-226), purified uranium, fission or activation mixtures, positron emitters, pure beta emitters, and gamma sources that are none of the others.
- Detects peaks and compares them with 205 gamma and X-ray lines from 53 labels (isotopes and artefacts).
- Fits the peaks of the regions you choose, with their residuals, resolution, net area and detection limit.
- Refines the peaks: finds the lines behind them, also when two overlap, with the error of each one. It can measure the resolution of your detector with a known source to do it better.
- Splits the whole spectrum into your background and each radionuclide, and shows the residuals.
- Dates purified thorium, and estimates the U-235 abundance of uranium without radium.
- Calculates the dose rate near a source, and how much of it each shield takes off.
- Makes a PDF report of the measurement, with the spectrum, the activity, the composition, the lines of each isotope, the table of peaks and their fits.
- Remembers your own background for each Radiacode and subtracts it, scaled by time. It can be measured in the app or loaded from a file.
- Recalibrates the energy with Th-232, Ra-226, K-40, Cs-137, Co-60, Eu-152 or Na-22 sources.
- Tells you when there is a new version and, on Windows, installs it.
- Has a light and a dark mode.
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

`libusb-package` provides the USB library on Windows. PyTorch is only needed to train the neural network: the app runs it with NumPy.

## Usage

```powershell
python main.py
```

1. Press **Connect USB**. Without a detector, open a [saved spectrum](#saved-spectra), or press **Simulation** to try the app.
2. Measure your own background the first time (see [below](#your-own-background)). The app loads it by itself whenever you connect that Radiacode.
3. Place the sample and let counts accumulate. The first result comes at 1,000 counts, and below about 20,000 it is less reliable.
4. Read the result in [**Analysis**](#analysis): what there is, how sure it is, how much, and whether the fit can be trusted.

In **Spectrum and acquisition**, click a source or an isotope of the lists to mark its peaks in the plot in another colour, and again to take the marks off. Dashed lines show where its other lines should be: those that were not detected, because they are too weak or are hidden by stronger peaks. The controls below the plot subtract the background, smooth the curve, change the scale and hide the labels of the peaks.

If the USB connection fails, GammaNet tries to connect to the same Radiacode again for 10 minutes. The Radiacode goes on accumulating meanwhile, so the spectrum has no gap; the time plot does.

**Clear** asks first, and also erases the spectrum accumulated in the Radiacode. Save it before if you want to keep it.

### Side bar

The button with three lines, in the top left corner, shows and hides the side bar (also Ctrl+B). At the top are the functions of the app: **Spectrum and acquisition** (the live spectrum, with its peaks and candidates), [**Analysis**](#analysis), [**Regions**](#regions-of-interest), [**Composition**](#composition), [**Activity**](#activity), [**Nuclides**](#nuclides), [**Isotope ratios**](#isotope-ratios), [**Shielding and dose**](#shielding-and-dose), [**Batch analysis**](#batch-analysis), [**Quality control**](#quality-control), [**Time plot**](#time-plot-and-alarm) and [**Spectrogram**](#spectrogram). Below them are the options of the one in use, and at the bottom the buttons to share a spectrum and to send feedback, the settings and the help. The app remembers whether you left it open.

The switch in the top right corner changes between the light mode, with a sun in its circle, and the dark one, with a moon. The measurement does not stop, and the app remembers the last one used. The PDF reports are always light, to be printed.

### Analysis

![The page Analysis with a mixture of radium and Cs-137](docs/analysis.png)

This page puts together what the others calculate for the spectrum on screen:

- the radionuclides identified and the [confidence](#verdict), and the data of the measurement: time, count rate, ratio to the background and χ²/ν of the decomposition;
- the spectral decomposition: the background and each radionuclide, one on top of another, under the measured spectrum, with the normalised residuals;
- the quantification: probability of the neural network, fraction of the counts and [activity](#activity), if there is a calibrated geometry;
- the ambient dose equivalent rate H*(10) that this activity gives at 10 cm. With “>”, the activity of some radionuclide is not known;
- the evidence and the quality of the acquisition.

A box says whether the fit is acceptable. If it is not, it tells the first problem to solve, such as a missing background, too few counts or significant residuals, with a button to do it.

### Verdict

It joins the neural network and the peaks. The network decides, because it makes far fewer mistakes than the peak rules in the [benchmark](bench/README.md): it names what it gives at least 80%, and what it gives between 50% and 80% is only mentioned as possible. The peaks confirm it:

- **High**: the network gives at least 95%, the peaks support it and there are at least 20,000 counts.
- **Medium**: one of the two is missing, or there are fewer than 20,000 counts.
- **Low**: both are missing.

The network receives your own background too, if it is loaded, so it can recognise a sample that adds little to it. Without a background it cannot know whether the potassium, uranium or thorium that it sees are in the sample or in the room, and the verdict says so. If the sample adds less than 10% to your background and it looks like radium, it is shown as background, because it may be just a change in the radon of the air.

Below 1,000 counts it says nothing, so a weak sample takes a few minutes and a strong one takes seconds. It also says how many counts are missing for a reliable result.

### Unknown gamma source

If the network sees a source that is none of those it knows, the verdict is **Unknown gamma source**, in a card of its own. The energies of its peaks, on the right, can tell you which one it is.

### Possible pure β emitter

Emitters such as Sr-90/Y-90 give no useful gamma peaks, only a continuous excess: betas that enter the detector and bremsstrahlung. If the network recognises that shape and nothing else, the verdict is **Possible pure β emitter**, in a card of its own because no isotope has been identified. The same happens if your background is loaded, the excess is large (at least 30% and 40 sigma), there is no peak above 40 keV and the network sees nothing else, not even as possible. It does not say which isotope it is, and a gamma source behind a thick shield can look the same.

### Area of the peaks

The table of detected peaks gives the net area of each one with its statistical error (1 sigma), as in `5,240 ± 2%`, and the plot colours the part that has been added up (it can be turned off in the settings). It is what stands above a straight line under the peak, so with peaks that overlap it is only approximate. Peaks whose area is less than 3 times its error are taken as noise: they are not shown and do not count as evidence of any isotope. With **Log scale**, the plot and the table also show peaks that are tiny next to the highest one, such as the 2614 keV line of Tl-208, if they stand out clearly from what is around them. They do not change the result. The area is not an activity: that would need the efficiency of the detector.

### Regions of interest

![Fit of the Cs-137 peak in simulation mode, with its residuals](docs/regions.png)

**Regions** fits each peak with a Gaussian over a smooth continuum, and shows the fit and how far each channel is from it (the residuals, in sigmas). At first there is one region for each detected peak; peaks that overlap share it and are fitted together. For each peak it gives the centroid, the width (FWHM), the resolution, the net area and the net rate, with their statistical errors, and the detection limit.

- Drag the edges of the orange region to change it. Click on another one, or on its row of the table, to use it.
- **Add region** and a click on the spectrum measure at that energy. If there is no peak, the area is measured there with the typical width and the table gives the detection limit (Currie, 95%): the smallest area that would be detected 95% of the times. It also works beside a stronger peak, for example to look for Cs-137 next to the 609 keV line of Bi-214.
- **Automatic peak search** goes back to the detected peaks. If you change the regions, they stay when you open another spectrum, so you can compare the same ones.
- **Save as .csv** keeps the table.
- **PDF report…** makes a report with the result, the data of the measurement, the spectrum, the table and the fit of each region. It also has what the other pages say of the same spectrum, if they can say it: the [composition](#composition), the [activity](#activity) in the geometry in use, and which [lines](#nuclides) of each isotope of the result are there. You can leave parts out, and give it a title and notes. The serial number of your Radiacode is only written if you ask for it.

If your background is being subtracted, it is subtracted from the areas too, with its error. χ²/ν tells how good the fit is: around 1 is good, and above 2 the peak has another shape or hides more peaks, so its errors are larger than those shown. This is usual below 100 keV and in the thorium series. The area is not an activity.

### Composition

![Composition of a mixture of radium and thorium](docs/composition.png)

**Composition** fits the whole spectrum, from 45 keV up, as the sum of your background and of each source that the neural network has identified. It gives the fraction of the counts and the counts per second of each component, with their errors, and the residuals.

- **Counts explained** is the percentage of the counts that the model reproduces at their energy. If counts are left over at some energy, the page says where: that is how a source that is missing is noticed.
- **Add radionuclide** and **Remove** let you try other sources. If one that you add is not there, only an upper limit is shown. **Identified ones** goes back to the sources of the neural network.
- **Save as .csv** keeps the table.

It needs your background. The shapes of the sources come from the same simulator as the training of the network, with many materials, thicknesses and shields, and the resolution and small errors of the calibration are fitted too. A sample unlike all of them leaves residuals even if no source is missing, above all if it is strong. The fractions are of the counts: they are not activities.

### Activity

![Activity of a sample of radium, with the efficiency calibrated with potassium chloride](docs/activity.png)

**Activity** gives the becquerels of each source, with their error, and the Bq/kg if you write the mass of the sample. The efficiency of the detector depends on the distance and on the container, so each geometry has to be calibrated once with a reference source, of known activity:

1. Load or measure your background, and keep it on.
2. Measure the reference source. Potassium chloride is enough: all of it has 16.6 Bq of K-40 per gram. Fill the container that you will use for the samples and measure for some hours: with 100 g next to the detector there are few counts.
3. In **Activity**, press **Calibrate**, write a name for the geometry, choose the source and how much there is: grams of potassium chloride or of potassium, or Bq, kBq, nCi or µCi with the date of the certificate.
4. Measure the samples in the same place, in the same container and filled to the same height.

How the efficiency changes with the energy comes from a simulation of the crystal of your Radiacode, so one source is enough. The farther a line is from those measured, the larger the error that is shown. Other known sources can be added to the same geometry to reduce it.

- **Time to reach a detection limit of** says how long to measure to be able to see an activity that you write, with the same background.
- A source that is not detected has an upper limit, with “<”. One whose lines overlap with those of another source has no result: **interference**.
- The page warns when the lines of a source do not agree with each other, or when the geometry was calibrated with another detector.
- In a series, such as those of radium and thorium, the activity is that of the first isotope, and all the others are taken as being in equilibrium with it.
- The activities are corrected for true coincidence summing: next to the detector, two photons of the same decay can add up and leave the peak. With whole decays simulated 5 mm from the case, it is 2-7% for Co-60, Na-22, Cs-134 and the main lines of the series, and up to 17% for Eu-152. It becomes smaller with the distance, like the efficiency.
- Some sources of the neural network do not have a line that can be measured this way, such as Ba-133 and the pure beta emitters.

The method was checked with simulated sources: calibrating with one and measuring another, the typical error was 15-20% from 350 keV up. With Am-241, at 60 keV, it can be more than 50% if the geometry has not been calibrated with a source of low energy. It is an estimate, not the result of a certified laboratory.

### Nuclides

![Lines of Bi-214 over a spectrum of radium](docs/nuclides.png)

The library of the app, with about 50 isotopes and 200 lines. Search by energy or by name, or click on a peak of the spectrum to find what it can be. For the isotope chosen, the page draws its lines and says which ones are in the spectrum, how many counts were expected in each and which ones are **absent**. One line that matches is not enough: an isotope whose other lines are absent is probably not there. It also shows the half-life, where the isotope is usually found and how much is left after some time.

The expected counts come from the simulation of the crystal, without a shield: with one, the lines of low energy may be missing even if the isotope is there.

### Isotope ratios

![Time since the purification of simulated thorium, from the ratio of Th-228 to Ra-228](docs/ratios.png)

What the ratio of two isotopes of the same sample says of it. The whole spectrum is fitted with simulated samples in which both isotopes go through the same material, so no calibration of the efficiency is needed, but your background is.

- **Thorium**, from Th-228 / Ra-228: time since it was chemically purified, for example in a welding rod or a gas mantle. The purification takes away the Ra-228, which then grows back in some years. Two ages can give the same ratio, and then both are shown. After about 20 years there is only a lower limit.
- **Purified uranium**, from U-235 / U-238: abundance of U-235, to tell natural uranium from depleted uranium in glass or glazes. With radium in the sample it is not valid, because its line at 186 keV overlaps the one of U-235.

It was tested with 28 simulated samples that the fit had not seen: the true value was inside the range shown in the 14 of thorium and in 12 of the 14 of uranium. It has not been compared with samples of known age or enrichment. If the fit is poor, the page says so, and the real error is larger than the one shown.

### Shielding and dose

![Dose rate of Cs-137 behind lead, and the thickness needed with each material](docs/dose.png)

Dose rate of the gamma and X-rays of a source at a distance, with a shield or without it. Choose the source, its activity, the distance, the material and the thickness; if the activity of the spectrum on screen has been measured, a button uses it. The table compares nine materials: half-value layer, tenth-value layer, thickness for the target that you write, and areal density of that wall.

- The dose is the ambient dose equivalent H*(10), the quantity that dose meters show, with the coefficients of ICRP 74. The natural dose rate is not added.
- The photons that scatter in the shield and still get out are counted, and so are the X-rays that lead and tungsten give. They come from a Geant4 simulation with the source in the middle of a ball of the material. A wide wall also sends back what scatters in the air and the floor, which is not counted.
- Without a shield, Cs-137, Co-60, I-131 and Tc-99m agree within 4% with the published dose rate constants, and the thicknesses of lead for Cs-137 within 5% with those of the usual buildup factors. It has not been compared with a measurement.
- Betas and neutrons are not counted. A bare beta source can give a much larger dose to the skin next to it.

It is an estimate to learn and to compare, not to decide how to protect somebody.

### Batch analysis

![Table with the analysis of several spectra](docs/batch.png)

Choose several files, or a folder, and every spectrum is analysed: time, counts, excess over the background, sources, peaks and, if there is a [geometry](#activity) for that detector, activities. **Add up the chosen ones** makes a single spectrum with the counts and the time of several measurements of the same sample, where weak lines are seen better. The table can be saved as .csv.

### Quality control

![Control charts of the energy, the resolution and the counts of a source](docs/quality.png)

Control charts, as in a laboratory, to know whether the detector still measures the same. Measure the same source now and then, in the same place, and press **Add the spectrum on screen**. The page follows the energy, the resolution and the counts of its main line, these corrected for the decay of the source. From the sixth measurement, each one is compared with the previous ones:

- farther than 2 sigmas from the mean, it is worth repeating it: one in 20 is, by chance;
- farther than 3, something has changed: the place of the source, the temperature, the calibration or the detector;
- seven in a row on the same side of the mean are a slow drift.

### Scheduled measurement

It stops the measurement at the time or the number of counts you choose, shows at about what time it will end, warns you and, if you want, saves the spectrum as `.xml`; **Show in folder** takes you to it. If the connection is lost and does not come back, it saves what there is. If you do not start from zero, what is already measured counts too. The Radiacode itself goes on accumulating.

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

**Save** writes a Radiacode `.xml` with the raw counts, the calibration in use, the time, the background and the serial number of the device; or, for other programs:

- `.n42` (ANSI N42.42-2012), with the same data as the `.xml`;
- `.spe` (IAEA), a simple text format with the raw counts, the calibration and the time, but without the background or the serial number;
- `.csv`, a table with the spectrum as it is on screen.

GammaNet does not open `.n42` or `.spe` files: keep the `.xml` if you want to come back to a spectrum.

### Settings

**Settings**, at the bottom of the side bar, opens the settings page: language, check for updates, reading interval, count rate unit, confirmation before clearing, plot elements and minimum peak significance. Changes apply immediately and are saved in `settings.json` (next to `main.py` or, in the `.exe` version, in `%APPDATA%\GammaNet`). The measurement does not stop while the page is open.

### Welcome window and help

When it opens, GammaNet shows a welcome window with the same links as the **Help** menu. Press **Start** to go on to the app.

The **Help** menu, at the bottom of the side bar, has **About GammaNet** (version, author and license), **Check for updates** and a link to support the project, **☕ Support GammaNet**, which opens [Ko-fi](https://ko-fi.com/gammanet).

Two more options open forms (`FEEDBACK_URL` and `SPECTRUM_URL` in `gammanet/about.py`):

- **Send feedback**, at the bottom of the side bar, opens the [feedback form](https://tally.so/r/aOxWOy).
- **Share a spectrum**, above it, saves a `.json` file and opens the [form](https://tally.so/r/rDKXOp) to attach it. The app sends nothing by itself. The file has the raw spectrum, the calibration, the measurement time, the detector model and your background, without the serial number or the dates.

### Your own background

The background depends on the place and on the detector, so nobody else's is valid for you. With the Radiacode connected, press **Measure background**, move any source at least 2 metres away and choose a time; several hours are recommended. Starting **erases the spectrum accumulated in the Radiacode**. You can also use the current spectrum (**Use current**) or a file (**Load file**), in any of the formats of the [saved spectra](#saved-spectra).

It is stored for that serial number in your user configuration folder (`%APPDATA%\GammaNet` on Windows), outside the repository. The app tells you when there is no background, when it is more than 30 days old and when the calibration of the device has changed.

With a background, the plot and the rules use the subtracted spectrum. The neural network gets both spectra as they were measured, because subtracting them would hide how much noise each one has.

### Energy calibration

With a live measurement of a known source on screen (not a saved file), open **Calibration**, then **Calibrate with a source**, and choose the one that you are measuring. The app looks for its lines and shows the error before and after, so you can decide whether to apply it. Each time it starts from the calibration of the device. It is saved in `calibration.json`, in the same folder as the settings; **Restore original calibration** removes it.

| Source | Lines (keV) |
|---|---|
| Th-232, with its daughters | 238.6, 583.2, 911.2, 2614.5 |
| Ra-226, with its daughters | 186.2, 351.9, 609.3, 1120.3, 1764.5 |
| Eu-152 | 121.8, 344.3, 778.9, 1408.0 |
| Co-60 | 1173.2, 1332.5 |
| Na-22 | 511.0, 1274.5 |
| Cs-137 | 661.7 |
| K-40 | 1460.8 |

With lines from low energies to above 2000 keV (Th-232), a new curve is fitted. With fewer, the calibration of the device is kept and corrected with a straight line, or with a single factor.

Do not expect it to be exact at all the energies: in our Radiacode 110 the peaks are up to 1.5% away from their energies, and not in the same direction, so no simple curve corrects them all. Measured with ten lines of Th-232, Ra-226 and K-40, the mean error went from 0.89% to 0.91% calibrating with Th-232, to 0.74% with Ra-226 and to 1.81% with K-40 alone. It is worth it if your lines are clearly displaced.

## Results

What the verdict says of real spectra, none of which was used to train the network:

| Test | Counts | Names the source | Names something that is not there |
|---|---|---|---|
| 33 spectra published by others, not looked at until the network was finished | 1,000 | 50% | 2% |
| | 3,000 | 87% | 4% |
| | 10,000 or more | 90% | 10% |
| The same ones, with the previous network | 10,000 or more | 90% | 11% |
| 69 others, ours and published, that showed what the simulator lacked | 10,000 or more | 93% | 0.6% |

The first group is the one to trust. Most of its wrong names come from five spectra, and one of them was published as Sr-90 but also has the lines of thorium and Co-60. With your own background, weak samples can also be recognised: thorium or uranium glass that adds 10% to the background is named after an hour in 99% of the repetitions or more, and thorium in 97% of those of 10 minutes. Radium needs to add about 25%, because less could be the radon of the air.

It still makes mistakes, and these came up again and again in those spectra:

- Some thoriated tungsten rods are named together with Am-241, because the X-rays of the tungsten have almost the same energy.
- A weak radium source was named together with thorium when it was compared with the background, and weak contamination with Cs-137, in soil or mushrooms, sometimes with purified uranium.
- A strong Cs-137 source in a Radiacode 101 was named together with other fission products.
- Sr-90 behind 1 cm of plastic is not recognised.

Many classes, such as most medical isotopes, have only been tested with simulated spectra.

Details: [real spectra](bench/results/real_spectra.md), [weak samples](bench/results/weak_sources.md) and [how to repeat the tests](bench/README.md).

## Training the network

The network learns only from simulated spectra. [Geant4](https://geant4.web.cern.ch) follows the radiation of 117 nuclides through samples, shields and the crystals of the Radiacode, and `training/simulator.py` combines the results at random into tens of millions of different measurements. No real spectrum is used to train it: they are only for the tests.

[training/README.md](training/README.md) documents how the model was made. The [license](#license) does not allow modified versions of the code or the model.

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

## Data and privacy

The gamma lines come from ENSDF: *From ENSDF database as of December 20, 2026. Version available at http://www.nndc.bnl.gov/ensarchivals/*. They are downloaded through the IAEA LiveChart API and recalculated with `python tools/ensdf_lines.py`.

Radiacode `.xml` files include the serial number of the device. So do the `.xml` and `.n42` files saved by GammaNet. Those you copy into `bench/data/` are kept out of Git; check any others before sharing them.

The structure of the `.rcspg` files was learnt from [radiacode-tools](https://github.com/ckuethe/radiacode-tools), by Chris Kuethe.

## Support and feedback

- Support the project on [Ko-fi](https://ko-fi.com/gammanet).
- Send suggestions and questions with the [feedback form](https://tally.so/r/aOxWOy).
- Share a measured spectrum with the [spectrum form](https://tally.so/r/rDKXOp) (see [Help](#help)).

Please use the forms instead of pull requests: the license does not allow modified versions.

## License

© 2026 GammaNet. The code, the trained model and the documentation are licensed under the [PolyForm Strict License 1.0.0](LICENSE). In short (the license text is what counts):

- **You can** read and review the code, and use the app free of charge for noncommercial purposes, such as personal, educational or research use.
- **You cannot** modify it, make new works based on it, redistribute it or use it commercially.

For any other use, ask for permission through the [feedback form](https://tally.so/r/aOxWOy).

The third-party libraries used by the application (including PySide6, pyqtgraph, NumPy, SciPy and radiacode) are not covered by this license and keep their own.

Unofficial project, not affiliated with or endorsed by Radiacode. It complements the official Radiacode apps and does not intend to replace them. "Radiacode" is a trademark of its respective owner.
