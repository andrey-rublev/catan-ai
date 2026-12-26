"""Speech to text on this computer. Audio goes to a recogniser as 16 kHz mono samples and is never written to disk.

``Recogniser`` is the whole interface, so tests use ``Scripted`` and a better model can replace ``WindowsSpeech``.
"""
from __future__ import annotations

import base64
from collections.abc import Iterable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Lock
from typing import Protocol

import numpy as np

RATE = 16_000


@dataclass(frozen=True)
class Heard:
    text: str
    confidence: float


def clean(samples: np.ndarray) -> np.ndarray:
    """Turn down steady background noise and ease the ends, where an abrupt start sounds like a consonant."""
    size, hop = 512, 128
    if len(samples) < 4 * size:
        return samples
    window = np.hanning(size + 1)[:-1]
    padded = np.pad(samples, (size, 2 * size))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop] * window
    waves = np.fft.rfft(frames)
    level = np.abs(waves)
    noise = np.quantile(level[4:-8], .2, axis=0) * 1.5
    waves *= np.maximum(1 - (noise / np.maximum(level, 1e-9)) ** 2, .02) ** .5
    out = np.zeros(len(padded))
    for i, frame in enumerate(np.fft.irfft(waves, size) * window):
        out[i * hop:i * hop + size] += frame
    out = out[size:size + len(samples)] / 1.5
    ramp = min(len(out) // 4, RATE // 20)
    ease = np.linspace(0, 1, ramp)
    out[:ramp] *= ease
    out[-ramp:] *= ease[::-1]
    return out.astype(np.float32)


class Recogniser(Protocol):
    name: str

    def hear(self, samples: np.ndarray, names: Iterable[str] = ()) -> Heard | None:
        """One utterance as float samples in [-1, 1]. None if nothing was understood."""

    def close(self) -> None: ...


class Scripted:
    """Returns prepared lines in order."""

    name = "scripted"

    def __init__(self, lines: Iterable[Heard | str]):
        self.lines = [Heard(x, 1.) if isinstance(x, str) else x for x in lines]

    def hear(self, samples: np.ndarray, names: Iterable[str] = ()) -> Heard | None:
        return self.lines.pop(0) if self.lines else None

    def close(self) -> None:
        pass


class WindowsSpeech:
    """The recogniser that ships with Windows, offline, held to a grammar of table talk.

    It bends other talk into that grammar and misses much in a noisy room (see docs/table_mode.md), so weak matches are
    dropped and the rest stay below the level that records a move without asking.
    """

    name = "Windows speech recognition"
    WEAK, MOST = .7, .8

    def __init__(self) -> None:
        script = Path(__file__).with_name("windows_speech.ps1")
        shell = shutil.which("powershell.exe")
        if os.name != "nt" or not shell:
            raise RuntimeError("Windows speech recognition needs Windows")
        self._process = subprocess.Popen(
            [shell, "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-File", str(script)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._lock = Lock()
        self._names: tuple[str, ...] | None = None
        ready = json.loads(self._process.stdout.readline() or "{}")
        if not ready.get("ready"):
            raise RuntimeError(ready.get("error", "Windows speech recognition is not installed"))

    def _ask(self, **message) -> dict:
        self._process.stdin.write(json.dumps(message) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("The speech recogniser stopped")
        return json.loads(line)

    def hear(self, samples: np.ndarray, names: Iterable[str] = ()) -> Heard | None:
        names = tuple(names)
        samples = clean(samples)
        peak = float(np.abs(samples).max(initial=0))
        if len(samples) < RATE // 5 or peak < .005:
            return None
        loud = (samples / max(peak, .05) * .8 * 32767).astype("<i2")
        with self._lock:
            if names != self._names:
                self._ask(names=list(names))
                self._names = names
            found = self._ask(audio=base64.b64encode(loud.tobytes()).decode())
        sure = float(found.get("confidence", 0))
        return Heard(found["text"], min(sure, self.MOST)) if found.get("text") and sure >= self.WEAK else None

    def close(self) -> None:
        self._process.kill()


class Segmenter:
    """Cut a stream into utterances by loudness, relative to the room's own noise."""

    FRAME = RATE // 50  # 20 ms

    def __init__(self, pause: float = .55, longest: float = 9.) -> None:
        self.pause, self.longest = int(pause * 50), int(longest * 50)
        self.floor = .004
        self._left = np.zeros(0, np.float32)
        self._frames: list[np.ndarray] = []
        self._before: list[np.ndarray] = []
        self._loud = self._quiet = 0

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        done = []
        data = np.concatenate((self._left, samples.astype(np.float32)))
        count = len(data) // self.FRAME
        self._left = data[count * self.FRAME:]
        for frame in data[:count * self.FRAME].reshape(count, self.FRAME):
            level = float(np.sqrt((frame ** 2).mean()))
            loud = level > max(.008, 3 * self.floor)
            if not loud:
                self.floor += .03 * (level - self.floor)
            if self._frames:
                self._frames.append(frame)
                self._loud += loud
                self._quiet = 0 if loud else self._quiet + 1
                if self._quiet >= self.pause or len(self._frames) >= self.longest:
                    if self._loud >= 8:  # At least 160 ms of sound, so a dropped die is no word.
                        done.append(np.concatenate(self._frames))
                    self._frames, self._loud, self._quiet = [], 0, 0
            else:
                self._before = (self._before + [frame])[-15:]
                if loud:
                    self._frames, self._before = self._before, []
                    self._loud, self._quiet = 1, 0
        return done


def available() -> str | None:
    """The local recogniser this computer can run, without starting it."""
    return WindowsSpeech.name if os.name == "nt" and shutil.which("powershell.exe") else None


def load() -> Recogniser:
    return WindowsSpeech()
