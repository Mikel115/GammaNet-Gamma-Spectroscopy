"""
Build wdi-simple.exe, the libwdi tool that installs the WinUSB driver for the Radiacode (see usb_driver.py).

It goes to build/tools/wdibuild/, where gammanet.spec takes it from. You need, under build/tools/:
    libwdi/     the libwdi sources:  git clone --branch v1.5.1 https://github.com/pbatard/libwdi.git
    mingw/      a MinGW-w64 toolchain (for example WinLibs, x86_64 UCRT), with mingw64/bin/gcc.exe
    wdk/redist/wdf/x64/WdfCoInstaller01011.dll and winusbcoinstaller2.dll
                the WinUSB co-installers of the Windows Driver Kit redistributables. libwdi embeds them for
                Windows 7; Windows 8 and later already include WinUSB.
Run: build\\venv\\Scripts\\python.exe release\\build_wdi.py
"""
import glob
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "build", "tools")
SRC = os.path.join(TOOLS, "libwdi", "libwdi")
OUT = os.path.join(TOOLS, "wdibuild")
BIN = os.path.join(TOOLS, "mingw", "mingw64", "bin")
FLAGS = ["-Os", "-m64", "-D_WIN64", "-DWINVER=0x0601", "-D_WIN32_WINNT=0x0601", "-D_WIN32_IE=0x0700",
         "-DCOBJMACROS", "-Wno-pointer-sign", "-Wno-stringop-truncation", f"-I{OUT}", f"-I{SRC}",
         f"-I{os.path.dirname(SRC)}"]


def run(program, *arguments):
    if not os.path.isabs(program):
        program = os.path.join(BIN, program + ".exe")
    subprocess.run([program, *arguments], cwd=SRC, check=True,
                   env={**os.environ, "PATH": BIN + os.pathsep + os.environ["PATH"]})


def main():
    os.makedirs(OUT, exist_ok=True)
    wdk = os.path.join(TOOLS, "wdk").replace("\\", "/")
    with open(os.path.join(OUT, "config.h"), "w") as f:
        f.write(f'#define _GNU_SOURCE\n#define WDK_DIR "{wdk}"\n#define WDF_VER 1011\n#define COINSTALLER_DIR "wdf"\n'
                '#define X64_DIR "x64"\n#define OPT_M64\n#define INSTALLER_PATH_64 "."\n#define ENABLE_LOGGING 1\n'
                '#define INCLUDE_DEBUG_LOGGING 1\n')
    # The installer that runs elevated is embedded in the library, with the driver templates
    run("gcc", *FLAGS, "installer.c", "-o", "installer_x64.exe", "-static", "-lsetupapi", "-lnewdev", "-lole32")
    run("gcc", f"-I{OUT}", f"-I{os.path.dirname(SRC)}", "embedder.c", "-o", os.path.join(OUT, "embedder.exe"))
    run(os.path.join(OUT, "embedder.exe"), os.path.join(OUT, "embedded.h"))
    sources = ["logging.c", "tokenizer.c", "vid_data.c", "pki.c", "libwdi_dlg.c", "libwdi.c"]
    run("gcc", *FLAGS, "-c", *sources)
    run("gcc", *FLAGS, os.path.join("..", "examples", "wdi-simple.c"), *[s[:-2] + ".o" for s in sources],
        "-o", os.path.join(OUT, "wdi-simple.exe"), "-static", "-lsetupapi", "-lole32", "-lntdll", "-lcfgmgr32",
        "-lshlwapi")
    for leftover in glob.glob(os.path.join(SRC, "*.o")) + [os.path.join(SRC, "installer_x64.exe")]:
        os.remove(leftover)
    # libwdi is LGPL 3: its licence is COPYING-LGPL, which builds on the GPL 3 of COPYING
    for name in ("COPYING", "COPYING-LGPL"):
        shutil.copy(os.path.join(os.path.dirname(SRC), name), os.path.join(OUT, f"libwdi-{name}.txt"))
    print(os.path.join(OUT, "wdi-simple.exe"))


if __name__ == "__main__":
    main()
