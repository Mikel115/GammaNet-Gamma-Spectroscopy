GAMMANET FOR WINDOWS (64-bit)

1. Extract the whole .zip to a folder. Do not run the program from inside the .zip.
2. Open GammaNet.exe. Keep it in its folder, next to "_internal".
3. Press "Connect USB" with your Radiacode connected, or "Simulation" to try it
   without a detector.

You do not need to install Python or anything else.

The first time, Windows may say that it protected your PC, because the program
has no digital signature. If you downloaded it from the official page, choose
"More info" and "Run anyway":
https://github.com/Mikel115/GammaNet-Gamma-Spectroscopy

Language: the app starts in English. To change it, open the settings (the gear)
and choose "Español" in "Language".

Your settings, calibration and backgrounds are kept in %APPDATA%\GammaNet. To
uninstall, delete the folder of the program and, if you want, that one too.

WARNING: experimental project. Do not use it for radiation safety, medical or
legal decisions.

LICENSE: free for noncommercial use under the PolyForm Strict License 1.0.0. You
may not modify or redistribute GammaNet. See LICENSE.txt.

Third-party libraries keep their own licences: see the "licenses" folder.
Qt and PySide6 are used under the LGPL 3 (source: https://download.qt.io) and
libusb under the LGPL 2.1 (source: https://github.com/libusb/libusb). You can
replace their files in "_internal" with your own versions.
