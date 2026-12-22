"""Sounds of the alarm. They are calculated here, so there are no sound files to distribute."""
import io
import sys
import threading
import wave

import numpy as np
from PySide6.QtWidgets import QApplication

RATE = 44100
# Value stored in the settings -> name shown. "system" is the warning sound of the operating system
SOUNDS = {"double": "Double beep", "fast": "Fast beeps", "siren": "Siren", "chime": "Chime", "system": "System sound"}

_lock = threading.Lock()
_next = None      # sound that waits for the current one to end
_playing = False


def _tone(frequency, seconds, fade=0.008):
    """Sine wave with some harmonics, so that small speakers play it well. It fades at both ends to avoid clicks."""
    n = int(seconds * RATE)
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(frequency, n)) / RATE
    wave_ = (np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)) / 1.5
    ramp = np.minimum(np.arange(n), np.arange(n)[::-1]) / (fade * RATE)
    return wave_ * np.minimum(ramp, 1.0)


def _silence(seconds):
    return np.zeros(int(seconds * RATE))


def samples(name) -> np.ndarray:
    """Between -1 and 1. All of them last less than their period()."""
    if name == "double":
        return np.concatenate([_tone(1480, 0.09), _silence(60 / 190 - 0.09), _tone(1480, 0.09)])  # at 190 bpm
    if name == "fast":
        return np.concatenate([part for _ in range(5) for part in (_tone(1480, 0.07), _silence(0.05))])
    if name == "siren":
        t = np.arange(int(1.4 * RATE)) / RATE
        return _tone(850 - 300 * np.cos(2 * np.pi * t / 0.7), 1.4)
    if name == "chime":
        out = np.zeros(int(1.4 * RATE))
        for start, frequency in ((0.0, 1047), (0.22, 784)):
            i = int(start * RATE)
            note = _tone(frequency, 1.1)
            out[i:i + len(note)] += 0.6 * note * np.exp(-np.arange(len(note)) / RATE / 0.3)
        return out
    raise ValueError(name)


def wav(name, volume=100) -> bytes:
    """`volume`: percentage. It is squared because the ear does not perceive the amplitude in a linear way."""
    data = io.BytesIO()
    with wave.open(data, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(samples(name), -1, 1) * (volume / 100) ** 2 * 32767).astype("<i2").tobytes())
    return data.getvalue()


def period(name) -> float:
    """Seconds from the start of a sound to its repetition while the alarm lasts."""
    if name == "double":
        return len(samples(name)) / RATE + 1.0  # one second of silence between pairs
    return 2.0


def has_volume(name) -> bool:
    """Only Windows can play the calculated sounds; elsewhere, all of them are the one of the system."""
    return name != "system" and sys.platform == "win32"


def play(name, volume=100):
    """Returns at once."""
    if not has_volume(name):
        QApplication.beep()
        return
    global _next, _playing
    with _lock:
        _next = wav(name, volume)
        if _playing:
            return  # it will play after the current one, instead of any other that was waiting
        _playing = True
    threading.Thread(target=_play_waiting, daemon=True).start()


def _play_waiting():
    global _next, _playing
    while True:
        with _lock:
            data, _next = _next, None
            if data is None:
                _playing = False
                return
        _play_wav(data)


def _play_wav(data):
    import winsound
    try:
        winsound.PlaySound(data, winsound.SND_MEMORY)  # from memory it always waits for the end: hence the thread
    except RuntimeError:
        pass  # no sound device
