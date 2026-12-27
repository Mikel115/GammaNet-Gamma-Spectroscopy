"""
Build the Windows version: dist/GammaNet/GammaNet.exe and the .zip to publish.

Run from a clean environment, without PyTorch (see docs/DEVELOPMENT.md):
    build\\venv\\Scripts\\python.exe release\\build.py
"""
import hashlib
import importlib.metadata as metadata
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DIST = os.path.join(REPO, "dist")
APP = os.path.join(DIST, "GammaNet")
NOT_SHIPPED = {"pip", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile", "pywin32-ctypes"}


def copy_licenses(target):
    """Licences of Python and of every library of the environment, plus the GNU texts that Qt and libusb need."""
    shutil.copytree(os.path.join(HERE, "licenses"), target)
    shutil.copy(os.path.join(sys.base_prefix, "LICENSE.txt"), os.path.join(target, "Python.txt"))
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name.lower() in NOT_SHIPPED:
            continue
        for file in dist.files or []:
            # Long paths are flattened: Windows may refuse to extract them
            if ".dist-info" in file.parts[0] and re.search(r"licen[sc]e|copying|notice", file.name, re.I):
                folder = os.path.join(target, f"{name}-{dist.version}")
                os.makedirs(folder, exist_ok=True)
                inner = "_".join(p for p in file.parts[1:] if p != "licenses")
                if len(inner) > 80:
                    inner = hashlib.sha1(inner.encode()).hexdigest()[:8] + "_" + inner[-70:]
                shutil.copy(dist.locate_file(file), os.path.join(folder, inner))


def main():
    with open(os.path.join(REPO, "gammanet", "about.py"), encoding="utf-8") as f:
        version = re.search(r'APP_VERSION = "(.+)"', f.read())[1]
    if not os.path.isfile(os.path.join(REPO, "build", "tools", "wdibuild", "wdi-simple.exe")):
        sys.exit("wdi-simple.exe is missing: build it first with release/build_wdi.py.")
    if any(dist.metadata["Name"].lower() == "torch" for dist in metadata.distributions()):
        sys.exit("The app does not use PyTorch, and its licences would be shipped. Use the clean environment.")

    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", DIST,
         "--workpath", os.path.join(REPO, "build", "pyinstaller"), os.path.join(HERE, "gammanet.spec")],
        check=True, env={**os.environ, "GAMMANET_VERSION": version},
    )
    copy_licenses(os.path.join(APP, "licenses"))
    wdi = os.path.join(REPO, "build", "tools", "wdibuild")
    os.makedirs(os.path.join(APP, "licenses", "libwdi"))
    for name in ("libwdi-COPYING.txt", "libwdi-COPYING-LGPL.txt"):
        shutil.copy(os.path.join(wdi, name), os.path.join(APP, "licenses", "libwdi", name[7:]))
    shutil.copy(os.path.join(REPO, "LICENSE"), os.path.join(APP, "LICENSE.txt"))
    for name in ("README.txt", "LEEME.txt"):
        shutil.copy(os.path.join(HERE, name), APP)

    path = shutil.make_archive(os.path.join(DIST, f"GammaNet-v{version}-windows-x64"), "zip", DIST, "GammaNet")
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"{path}\n{os.path.getsize(path) / 1e6:.0f} MB\nSHA-256 {digest}")


if __name__ == "__main__":
    main()
