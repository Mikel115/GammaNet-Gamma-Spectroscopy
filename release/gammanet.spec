# PyInstaller recipe. Run it with release/build.py, which prepares what it needs.
import os
import re

REPO = os.path.dirname(SPECPATH)
VERSION = os.environ["GAMMANET_VERSION"]
ICON = os.path.join(SPECPATH, "gammanet.ico")

from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
)

# Windows only takes four numbers: "0.2.0-beta" is 0.2.0.0
numbers = tuple(int(n) for n in re.match(r"(\d+)\.(\d+)\.(\d+)", VERSION).groups()) + (0,)
strings = [
    ("ProductName", "GammaNet"), ("FileDescription", "GammaNet"), ("ProductVersion", VERSION),
    ("FileVersion", VERSION), ("CompanyName", "GammaNet"),
    ("LegalCopyright", "© 2026 GammaNet"), ("OriginalFilename", "GammaNet.exe"),
]
# The details of the file are in English and in Spanish
version = VSVersionInfo(
    ffi=FixedFileInfo(filevers=numbers, prodvers=numbers),
    kids=[
        StringFileInfo([StringTable(code, [StringStruct(*s) for s in strings]) for code in ("040904B0", "0C0A04B0")]),
        VarFileInfo([VarStruct("Translation", [0x0409, 1200, 0x0C0A, 1200])]),
    ],
)

# Installs the WinUSB driver for the Radiacode (usb_driver.py). Build it with release/build_wdi.py
WDI_SIMPLE = os.path.join(REPO, "build", "tools", "wdibuild", "wdi-simple.exe")

a = Analysis(
    [os.path.join(REPO, "main.py")],
    pathex=[REPO],
    binaries=[(WDI_SIMPLE, ".")],
    datas=[
        (os.path.join(REPO, "docs", "logo-light.svg"), "docs"),
        (os.path.join(REPO, "docs", "logo-dark.svg"), "docs"),
        (os.path.join(REPO, "gammanet", "model", "network.npz"), "gammanet/model"),
        (os.path.join(REPO, "gammanet", "model", "simulation.npz"), "gammanet/model"),
        (os.path.join(REPO, "gammanet", "model", "shapes.npz"), "gammanet/model"),
        (os.path.join(REPO, "gammanet", "model", "ratios.npz"), "gammanet/model"),
        (os.path.join(REPO, "gammanet", "model", "shields.npz"), "gammanet/model"),
        (os.path.join(REPO, "gammanet", "model", "tails.npz"), "gammanet/model"),
        (os.path.join(REPO, "gammanet", "model", "peaks_list.npz"), "gammanet/model"),
    ],
    excludes=["torch", "tkinter", "matplotlib", "PyQt5", "PyQt6", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="GammaNet", console=False, icon=ICON, version=version, upx=False)
# A folder and not a single file: it starts sooner, and the LGPL libraries (Qt, libusb) can be replaced
COLLECT(exe, a.binaries, a.datas, name="GammaNet", upx=False)
