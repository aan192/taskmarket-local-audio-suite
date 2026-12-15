#!/usr/bin/env python3
"""Measure mock-pipeline runtime per minute of audio on this machine.

Usage: python3 scripts/benchmark.py
Prints wall-clock seconds to generate + loudness-normalize 60 s of audio
for each pipeline (mock path only; real models depend on your hardware).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from local_audio_suite.batch import BatchItem          # noqa: E402
from local_audio_suite.pipeline import run_items       # noqa: E402
import tempfile                                        # noqa: E402

CASES = [
    ("tts", BatchItem("tts", " ".join(["The quick brown fox jumps over "
                                       "the lazy dog."] * 12), "b.wav", 42)),
    ("music", BatchItem("music", "calm lofi background pad", "b.wav", 42, 60.0)),
    ("sfx", BatchItem("sfx", "gentle rain on a window", "b.wav", 42, 60.0)),
]

for name, item in CASES:
    with tempfile.TemporaryDirectory() as d:
        started = time.perf_counter()
        entry = run_items([item], d)[0]
        wall = time.perf_counter() - started
    per_minute = wall / entry["duration_sec"] * 60
    print(f"{name}: {entry['duration_sec']}s audio in {wall:.2f}s wall "
          f"= {per_minute:.2f}s per minute of audio "
          f"({entry['duration_sec'] / wall:.1f}x realtime)")
