"""
Install the WinUSB driver for the Radiacode on Windows, so that libusb can open it.

libusb opens a device on Windows only when it uses WinUSB, and a Radiacode usually has none, or the driver of the
official Radiacode app. wdi-simple.exe, the command line tool of libwdi (the library behind Zadig), installs it the
way Zadig does: it writes a driver package for the Radiacode, signs it with a certificate it creates on this computer
and installs it. It needs administrator rights, so Windows asks first.

wdi-simple.exe is built from the libwdi sources and shipped next to the app (see release/build_wdi.py). No Qt here.
"""
import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes

VID, PID = 0x0483, 0xF123  # every Radiacode 10x
OK, FAILED, MISSING = 0, -1, -2  # results of request_install besides libwdi's own error codes; None: refused
LOG = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "GammaNet", "usb-driver.log")


def tool_path():
    """wdi-simple.exe: in _internal next to GammaNet.exe, or in the build folder when running from the code."""
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, "wdi-simple.exe")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "tools", "wdibuild", "wdi-simple.exe")


def radiacode_present():
    """
    Whether Windows sees a Radiacode connected now, with or without a driver. Without any driver libusb does not
    even list it, and it looks as if none were connected.
    """
    setupapi = ctypes.WinDLL("setupapi", use_last_error=True)
    setupapi.SetupDiGetClassDevsW.restype = ctypes.c_void_p
    setupapi.SetupDiGetClassDevsW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, wintypes.HWND, wintypes.DWORD]
    setupapi.SetupDiEnumDeviceInfo.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    setupapi.SetupDiGetDeviceInstanceIdW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.LPWSTR,
                                                     wintypes.DWORD, ctypes.c_void_p]
    setupapi.SetupDiDestroyDeviceInfoList.argtypes = [ctypes.c_void_p]

    class SP_DEVINFO_DATA(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("ClassGuid", ctypes.c_byte * 16), ("DevInst", wintypes.DWORD),
                    ("Reserved", ctypes.c_size_t)]

    devices = setupapi.SetupDiGetClassDevsW(None, "USB", None, 0x2 | 0x4)  # DIGCF_PRESENT | DIGCF_ALLCLASSES
    if devices in (None, ctypes.c_void_p(-1).value):
        return False
    wanted = f"USB\\VID_{VID:04X}&PID_{PID:04X}\\"
    try:
        index = 0
        while True:
            device = SP_DEVINFO_DATA(cbSize=ctypes.sizeof(SP_DEVINFO_DATA))
            if not setupapi.SetupDiEnumDeviceInfo(devices, index, ctypes.byref(device)):
                return False
            index += 1
            buffer = ctypes.create_unicode_buffer(512)
            if setupapi.SetupDiGetDeviceInstanceIdW(devices, ctypes.byref(device), buffer, len(buffer), None):
                if buffer.value.upper().startswith(wanted):
                    return True
    finally:
        setupapi.SetupDiDestroyDeviceInfoList(devices)


class SHELLEXECUTEINFOW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("fMask", wintypes.ULONG), ("hwnd", wintypes.HWND),
                ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                ("dwHotKey", wintypes.DWORD), ("hIconOrMonitor", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]


def request_install():
    """
    Install the driver, after the Windows administrator prompt, and wait for it.
    Return OK, a negative error code (libwdi's, FAILED or MISSING), or None if the user refused the prompt.
    What wdi-simple printed is kept in LOG.
    """
    tool = tool_path()
    if not os.path.isfile(tool):
        return MISSING
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    work = os.path.join(os.environ.get("TEMP", os.path.dirname(LOG)), "GammaNet-usb-driver")
    arguments = subprocess.list2cmdline([
        tool, "--name", "RadiaCode", "--manufacturer", "Radiacode", "--vid", f"0x{VID:04X}", "--pid", f"0x{PID:04X}",
        "--type", "0", "--inf", "radiacode_winusb.inf", "--dest", work, "--log", "1",
    ])
    # cmd keeps what the tool prints, to know what happened on the user's computer
    parameters = f'/d /c "{arguments} > {subprocess.list2cmdline([LOG])} 2>&1"'
    info = SHELLEXECUTEINFOW(cbSize=ctypes.sizeof(SHELLEXECUTEINFOW), fMask=0x40,  # SEE_MASK_NOCLOSEPROCESS
                             lpVerb="runas", lpFile=os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                                                                 "System32", "cmd.exe"),
                             lpParameters=parameters, nShow=0)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(SHELLEXECUTEINFOW)]
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        return None  # ERROR_CANCELLED: the user said no
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
    code = wintypes.DWORD()
    kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
    kernel32.CloseHandle(info.hProcess)
    result = ctypes.c_int32(code.value).value  # libwdi errors are negative
    if result == OK:
        time.sleep(3)  # Windows starts the device again with its new driver
    return result
