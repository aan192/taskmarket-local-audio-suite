"""Minimal 16-bit PCM WAV I/O using only the standard library.

Audio is represented in memory as a list of float samples in [-1.0, 1.0],
mono.  Mono keeps the mock synthesizers and the loudness code simple and
auditable; real-model adapters may write their own WAV, which we then read
back (stereo is down-mixed to mono for measurement, and re-written mono).
That trade-off is documented in the README.
"""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path


class AudioError(ValueError):
    """Raised for unreadable / unsupported audio files."""


def write_wav(path: str | Path, samples: list[float], sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for s in samples:
        v = max(-1.0, min(1.0, s))
        frames += struct.pack("<h", int(round(v * 32767)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(bytes(frames))


def read_wav(path: str | Path) -> tuple[list[float], int]:
    """Read a PCM WAV (8/16/24/32-bit, any channel count) as mono floats."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"audio file not found: {path}")
    try:
        with wave.open(str(path), "rb") as w:
            channels, width, rate, n = (
                w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
            raw = w.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"cannot read WAV {path}: {exc}") from exc
    if width not in (1, 2, 3, 4):
        raise AudioError(f"unsupported sample width {width} bytes in {path}")
    samples: list[float] = []
    step = width * channels
    for i in range(0, len(raw) - step + 1, step):
        total = 0.0
        for ch in range(channels):
            chunk = raw[i + ch * width: i + (ch + 1) * width]
            if width == 1:  # 8-bit WAV is unsigned
                total += (chunk[0] - 128) / 128.0
            else:
                total += int.from_bytes(chunk, "little", signed=True) / float(1 << (8 * width - 1))
        samples.append(total / channels)
    if not samples:
        raise AudioError(f"WAV {path} contains no samples")
    return samples, rate


def peak_dbfs(samples: list[float]) -> float:
    peak = max((abs(s) for s in samples), default=0.0)
    return 20.0 * math.log10(peak) if peak > 0 else float("-inf")


def apply_gain_db(samples: list[float], gain_db: float) -> list[float]:
    factor = 10.0 ** (gain_db / 20.0)
    return [s * factor for s in samples]
