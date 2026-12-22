"""
Look for a new version in the GitHub Releases of the project, and install it in the Windows build. No Qt here.

GammaNet.exe cannot replace itself while it is open. The new version is extracted into UPDATE_DIR, inside the folder
of the program, and started from there with FINISH_ARG: it waits until the old one closes, puts its files in place of
the old ones (or leaves everything as it was, if something fails) and opens the updated program.
"""
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass

REPOSITORY = "Mikel115/GammaNet-Gamma-Spectroscopy"
API_URL = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
PAGE_URL = f"https://github.com/{REPOSITORY}/releases/latest"
FILES_URL = f"https://github.com/{REPOSITORY}/releases/download/"
UPDATE_DIR = "_gammanet_update"
FINISH_ARG = "--finish-update"
EXE = "GammaNet.exe"
CHUNK = 1 << 18


class Cancelled(Exception):
    pass


@dataclass
class Release:
    version: str
    url: str = ""     # .zip for Windows; empty if the release does not have it, or not with its hash
    sha256: str = ""
    size: int = 0


def version_key(text: str):
    """Sortable version: "v0.3.0-beta" goes after "0.2.1-beta" and before "0.3.0". None if it is not a version."""
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?", text.strip())
    if not m:
        return None
    suffix = [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in m[4].split(".")] if m[4] else []
    return tuple(int(n) for n in m.groups()[:3]), not suffix, suffix


def _open(url: str, timeout: float):
    # Nothing about the user or the device is sent: only the request itself
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "GammaNet"}), timeout=timeout)


def newer_release(current: str) -> Release | None:
    """The latest release if it is newer than `current`, or None. It fails with OSError or ValueError."""
    with _open(API_URL, 5) as reply:
        data = json.load(reply)
    if not isinstance(data, dict):
        raise ValueError("Unexpected answer from GitHub")
    tag = str(data.get("tag_name", ""))
    latest, mine = version_key(tag), version_key(current)
    if latest is None or mine is None:
        raise ValueError(f"Unexpected version: {tag}")
    if latest <= mine:
        return None
    release = Release(tag.removeprefix("v"))
    for asset in data.get("assets") or []:
        digest = str(asset.get("digest") or "")
        url = str(asset.get("browser_download_url") or "")
        if (asset.get("name") == f"GammaNet-{tag}-windows-x64.zip" and url.startswith(FILES_URL)
                and re.fullmatch(r"sha256:[0-9a-f]{64}", digest)):
            release.url, release.sha256, release.size = url, digest[7:], int(asset.get("size") or 0)
    return release


def program_dir() -> str | None:
    """Folder of the Windows build if it can be updated; None when running from the code or without permission."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return None
    folder = os.path.dirname(os.path.abspath(sys.executable))
    if os.path.basename(sys.executable).lower() != EXE.lower():
        return None
    probe = os.path.join(folder, f"{UPDATE_DIR}.tmp")
    try:
        with open(probe, "w"):
            pass
        os.remove(probe)
    except OSError:
        return None
    return folder


def download(release: Release, folder: str, progress=lambda percent: None, cancelled=lambda: False) -> str:
    """Download, check and extract the release inside `folder`. Returns the new GammaNet.exe, ready for start_install."""
    work = os.path.join(folder, UPDATE_DIR)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "download.zip")
    try:
        digest, done = hashlib.sha256(), 0
        with _open(release.url, 30) as reply, open(path, "wb") as f:
            while chunk := reply.read(CHUNK):
                if cancelled():
                    raise Cancelled
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if release.size:
                    progress(min(99, done * 100 // release.size))
        if digest.hexdigest() != release.sha256:
            raise ValueError("The SHA-256 of the download is not the published one")
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if cancelled():
                    raise Cancelled
                if info.filename.split("/")[0] != "GammaNet":
                    raise ValueError(f"Unexpected file in the .zip: {info.filename}")
                archive.extract(info, work)
        os.remove(path)
        exe = os.path.join(work, "GammaNet", EXE)
        if not os.path.isfile(exe):
            raise ValueError(f"The .zip has no {EXE}")
        return exe
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def _start(exe: str, *arguments: str, cwd: str):
    # Without this variable, PyInstaller takes the new process for a part of this one
    subprocess.Popen([exe, *arguments], cwd=cwd, close_fds=True, env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"})


def start_install(new_exe: str, language: str):
    """Start the downloaded version, which waits for this process to end. Close the app right after."""
    target = os.path.dirname(os.path.dirname(os.path.dirname(new_exe)))
    _start(new_exe, FINISH_ARG, str(os.getpid()), language, cwd=target)


def _wait_for_exit(pid: int, timeout_s: float) -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return True  # it has already ended
    try:
        return kernel32.WaitForSingleObject(handle, int(timeout_s * 1000)) == 0
    finally:
        kernel32.CloseHandle(handle)


def _retry(action, *args, tries=20):
    """Antivirus programs keep new files open for a moment."""
    for attempt in range(tries):
        try:
            return action(*args)
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.5)


def _remove(path: str):
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


def replace_program(new: str, target: str, tries=20):
    """
    Put each file and folder of `new` in `target`, in place of the one with that name. Anything else that the user
    keeps there is not touched. If something fails, everything goes back to how it was.
    """
    old = os.path.join(target, UPDATE_DIR, "old")
    os.makedirs(old)
    names, moved, copied = os.listdir(new), [], []
    try:
        for name in names:
            current = os.path.join(target, name)
            if os.path.lexists(current):
                _retry(os.rename, current, os.path.join(old, name), tries=tries)
                moved.append(name)
        for name in names:
            source, copied_to = os.path.join(new, name), os.path.join(target, name)
            copied.append(name)
            (shutil.copytree if os.path.isdir(source) else shutil.copy2)(source, copied_to)
    except BaseException:
        for name in dict.fromkeys(copied + moved):  # one that cannot be restored must not stop the rest
            try:
                if name in copied:
                    _retry(_remove, os.path.join(target, name), tries=tries)
                if name in moved:
                    _retry(os.rename, os.path.join(old, name), os.path.join(target, name), tries=tries)
            except OSError:
                pass
        raise


def finish_install(arguments: list[str]) -> int:
    """What the downloaded version does when started with FINISH_ARG, before showing any window."""
    from gammanet.i18n import set_language, tr
    new = os.path.dirname(os.path.abspath(sys.executable))
    work = os.path.dirname(new)
    target = os.path.dirname(work)
    if not getattr(sys, "frozen", False) or os.path.basename(work) != UPDATE_DIR:
        return 2  # not started by the update
    set_language(arguments[1] if len(arguments) > 1 else "en")
    problem = None
    try:
        if not _wait_for_exit(int(arguments[0]), 60):
            raise TimeoutError(tr("The previous version is still open."))
        replace_program(new, target)
    except Exception as e:
        problem = e
    if problem is not None:
        ctypes.windll.user32.MessageBoxW(None, tr(
            "GammaNet could not be updated, and the version you had is still there. Close every GammaNet window and try "
            "again, or download the new version from:\n{url}\n\nDetails: {e}", url=PAGE_URL, e=problem),
            "GammaNet", 0x30)  # MB_ICONWARNING
    if os.path.isfile(os.path.join(target, EXE)):
        _start(os.path.join(target, EXE), cwd=target)
    return 1 if problem is not None else 0


def clean_up(folder: str):
    """Delete what the last update left behind. Its process may need a few seconds to end."""
    work = os.path.join(folder, UPDATE_DIR)
    try:  # without "old" it may be a download of another GammaNet window, unless it was abandoned
        if not os.path.isdir(os.path.join(work, "old")) and time.time() - os.path.getmtime(work) < 86400:
            return
    except OSError:
        return  # there is nothing to delete
    for _ in range(20):
        shutil.rmtree(work, ignore_errors=True)
        if not os.path.isdir(work):
            return
        time.sleep(1)
