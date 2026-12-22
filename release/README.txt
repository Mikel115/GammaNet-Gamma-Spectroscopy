GAMMANET FOR WINDOWS (64-bit)

1. Extract the whole .zip to a folder. Do not run the program from inside the .zip.
2. Open GammaNet.exe. Keep it in its folder, next to "_internal".
3. Press "Connect USB" with your Radiacode connected, "Open spectrum" to analyse
   a saved one (.xml, .csv, .rcspg), or "Simulation" to try it without a detector.

You do not need to install Python or anything else.

USB DRIVER: if "Connect USB" says that Windows found the Radiacode but cannot
open it, the Radiacode needs the WinUSB driver. GammaNet offers to install it:
answer "Yes" and accept the administrator prompt of Windows. If that fails,
install it once with Zadig
(https://zadig.akeo.ie): connect the Radiacode, open Zadig, tick "List All
Devices" in "Options", choose your RadiaCode (USB ID 0483 F123), choose
"WinUSB" and press "Replace Driver" or "Install Driver". Then unplug the
Radiacode, plug it in again and press "Connect USB". This changes the driver for
every program: if another one stops seeing the Radiacode over USB, roll the
driver back in Device Manager.

The first time, Windows may say that it protected your PC, because the program
has no digital signature. If you downloaded it from the official page, choose
"More info" and "Run anyway":
https://github.com/Mikel115/GammaNet-Gamma-Spectroscopy

UPDATES: when it opens, GammaNet asks GitHub whether there is a new version and
offers to install it. It sends no data about you or your measurements. You can
turn it off in the settings.

Language: the app starts in English. To change it, open "Settings", at the bottom
of the side bar, and choose "Español" in "Language".

Your settings, calibration and backgrounds are kept in %APPDATA%\GammaNet. To
uninstall, delete the folder of the program and, if you want, that one too.

WARNING: experimental project. Do not use it for radiation safety, medical or
legal decisions.

LICENSE: free for noncommercial use under the PolyForm Strict License 1.0.0. You
may not modify or redistribute GammaNet. See LICENSE.txt.

Third-party libraries keep their own licences: see the "licenses" folder.
Qt and PySide6 are used under the LGPL 3 (source: https://download.qt.io) and
libusb under the LGPL 2.1 (source: https://github.com/libusb/libusb). The USB
driver is installed with wdi-simple.exe, built from libwdi 1.5.1 under the
LGPL 3 (source: https://github.com/pbatard/libwdi). You can replace their files
in "_internal" with your own versions.
