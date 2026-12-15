"""Deterministic mock synthesizers (the offline / CI model path).

These are *procedural stand-ins*, not AI models and not quality TTS:
- mock TTS renders a formant-buzz "voice-like" contour per character so
  timing, batching and loudness can be tested; it is NOT intelligible
  speech and must never be shipped as a voiceover.
- mock music renders a seeded chord pad + bass + arpeggio that loops
  seamlessly (tail crossfaded into the head).
- mock SFX renders keyword-matched procedural effects (rain, chime,
  whoosh, thunder, wind, ocean, beep, click).

Everything is seeded and pure-stdlib, so the same input + seed always
produces byte-identical WAVs on any machine, fully offline.
"""
from __future__ import annotations

import hashlib
import math
import random

VOWEL_FORMANTS = {  # (F1, F2) Hz, rough adult values
    "a": (730, 1090), "e": (530, 1840), "i": (270, 2290),
    "o": (570, 840), "u": (300, 870), "y": (270, 2290),
}


def _seeded_rng(seed: int, text: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{text}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


def _envelope(n: int, attack: float = 0.01, release: float = 0.03,
              sr: int = 22050) -> list[float]:
    a = max(1, int(attack * sr)); r = max(1, int(release * sr))
    env = []
    for i in range(n):
        if i < a:
            env.append(i / a)
        elif i >= n - r:
            env.append(max(0.0, (n - i) / r))
        else:
            env.append(1.0)
    return env


def mock_tts(text: str, seed: int, sample_rate: int,
             duration_sec: float | None = None) -> list[float]:
    """Formant-buzz placeholder speech. NOT intelligible - see module doc."""
    rng = _seeded_rng(seed, text)
    base_f0 = rng.uniform(105, 135)
    # Per-character timing: vowels longer, spaces are pauses.
    units: list[tuple[str, float]] = []
    for ch in text.lower():
        if ch == " ":
            units.append((ch, 0.09))
        elif ch in VOWEL_FORMANTS:
            units.append((ch, 0.11))
        elif ch in ".,!?;:":
            units.append((ch, 0.18))
        else:
            units.append((ch, 0.07))
    natural = sum(d for _, d in units) + 0.15
    scale = (duration_sec / natural) if duration_sec else 1.0
    out: list[float] = []
    phase = 0.0
    for idx, (ch, dur) in enumerate(units):
        n = max(1, int(dur * scale * sample_rate))
        env = _envelope(n, sr=sample_rate)
        # Gentle declination + per-unit jitter, like a speaking contour.
        f0 = base_f0 * (1.0 - 0.12 * idx / max(1, len(units))) * rng.uniform(0.96, 1.04)
        if ch in " \t.,!?;:":
            out.extend([0.0] * n)
            continue
        f1, f2 = VOWEL_FORMANTS.get(ch, (500, 1500))
        is_fricative = ch in "sfvzshx"
        for i in range(n):
            t = i / sample_rate
            phase += 2 * math.pi * f0 / sample_rate
            if is_fricative:
                s = rng.uniform(-1, 1) * 0.35
            else:
                # Saw-ish buzz through two resonant formant sines.
                buzz = 2.0 * ((phase / (2 * math.pi)) % 1.0) - 1.0
                s = (0.45 * buzz
                     + 0.30 * math.sin(2 * math.pi * f1 * t)
                     + 0.18 * math.sin(2 * math.pi * f2 * t))
            out.append(0.5 * env[i] * s)
    out.extend([0.0] * int(0.1 * sample_rate))
    return out


# Chord progressions as semitone offsets from the root (major-key friendly).
_PROGRESSIONS = [
    [(0, 4, 7), (-3, 0, 4), (5, 9, 12), (7, 11, 14)],      # I vi IV V-ish
    [(0, 3, 7), (5, 8, 12), (-2, 2, 5), (3, 7, 10)],       # minor drift
    [(0, 4, 7, 11), (9, 12, 16), (5, 9, 12), (7, 11, 14)], # jazzy
]


def mock_music(prompt: str, seed: int, sample_rate: int,
               duration_sec: float = 20.0) -> list[float]:
    """Seeded loopable pad/bass/arpeggio. Loops seamlessly by construction."""
    rng = _seeded_rng(seed, prompt)
    p = prompt.lower()
    bpm = 72 if any(w in p for w in ("calm", "ambient", "slow", "lofi", "lo-fi")) \
        else 124 if any(w in p for w in ("upbeat", "energetic", "fast", "dance")) \
        else 96
    root_midi = rng.choice([45, 47, 48, 50, 52])  # A2..E3 region
    progression = _PROGRESSIONS[rng.randrange(len(_PROGRESSIONS))]
    beat = 60.0 / bpm
    bar = beat * 4
    bars = max(1, round(duration_sec / bar))
    total = int(bars * bar * sample_rate)
    out = [0.0] * total

    def freq(midi: float) -> float:
        return 440.0 * 2 ** ((midi - 69) / 12)

    for bar_idx in range(bars):
        chord = progression[bar_idx % len(progression)]
        bar_start = int(bar_idx * bar * sample_rate)
        bar_len = int(bar * sample_rate)
        # Pad: slow-attack chord tones, phase-continuous across the loop.
        for semi in chord:
            f = freq(root_midi + 12 + semi)
            for i in range(bar_len):
                t = (bar_start + i) / sample_rate
                swell = 0.6 + 0.4 * math.sin(2 * math.pi * (i / bar_len) - math.pi / 2)
                out[bar_start + i] += 0.10 * swell * (
                    math.sin(2 * math.pi * f * t)
                    + 0.4 * math.sin(2 * math.pi * f * 2 * t))
        # Bass: root on beats 1 and 3.
        bf = freq(root_midi + chord[0])
        for beat_idx in (0, 2):
            start = bar_start + int(beat_idx * beat * sample_rate)
            n = int(beat * 0.9 * sample_rate)
            env = _envelope(n, 0.005, 0.08, sample_rate)
            for i in range(min(n, total - start)):
                t = i / sample_rate
                out[start + i] += 0.28 * env[i] * math.sin(2 * math.pi * bf * t)
        # Arpeggio: eighth notes cycling the chord, seeded order.
        notes = [root_midi + 24 + s for s in chord]
        order = [rng.randrange(len(notes)) for _ in range(8)]
        for step, note_idx in enumerate(order):
            start = bar_start + int(step * beat / 2 * sample_rate)
            n = int(beat / 2 * 0.95 * sample_rate)
            env = _envelope(n, 0.003, 0.06, sample_rate)
            f = freq(notes[note_idx])
            for i in range(min(n, total - start)):
                t = i / sample_rate
                out[start + i] += 0.12 * env[i] * (
                    math.sin(2 * math.pi * f * t)
                    + 0.3 * math.sin(2 * math.pi * f * 3 * t))
    # Seamless loop: equal-power crossfade of the tail into the head.
    fade = min(int(0.25 * sample_rate), total // 4)
    for i in range(fade):
        w = i / fade
        out[i] = out[i] * math.sqrt(w) + out[total - fade + i] * math.sqrt(1 - w)
    return out[:total - fade] if fade else out


def _filtered_noise(rng: random.Random, n: int, coeff: float) -> list[float]:
    out, state = [], 0.0
    for _ in range(n):
        state += coeff * (rng.uniform(-1, 1) - state)
        out.append(state)
    return out


def mock_sfx(prompt: str, seed: int, sample_rate: int,
             duration_sec: float = 2.0) -> list[float]:
    """Keyword-matched procedural SFX (rain/chime/whoosh/thunder/...)."""
    rng = _seeded_rng(seed, prompt)
    p = prompt.lower()
    n = max(1, int(duration_sec * sample_rate))
    sr = sample_rate
    if any(w in p for w in ("rain", "shower", "waterfall")):
        noise = _filtered_noise(rng, n, 0.35)
        hiss = _filtered_noise(rng, n, 0.9)
        env = _envelope(n, 0.3, 0.3, sr)
        return [env[i] * (0.7 * noise[i] + 0.3 * hiss[i]) for i in range(n)]
    if any(w in p for w in ("thunder", "rumble", "earthquake")):
        noise = _filtered_noise(rng, n, 0.02)
        out = []
        for i in range(n):
            t = i / sr
            env = min(1.0, t * 3) * math.exp(-t * 0.9)
            out.append(env * (2.2 * noise[i] + 0.3 * math.sin(2 * math.pi * 45 * t)))
        return out
    if any(w in p for w in ("doorbell", "chime", "bell", "ding")):
        out = [0.0] * n
        for strike, base in ((0.0, 880.0), (0.45, 659.25)):
            start = int(strike * sr)
            for i in range(n - start):
                t = i / sr
                out[start + i] += math.exp(-t * 3.5) * (
                    0.6 * math.sin(2 * math.pi * base * t)
                    + 0.25 * math.sin(2 * math.pi * base * 2.76 * t)
                    + 0.1 * math.sin(2 * math.pi * base * 5.4 * t))
        return out
    if any(w in p for w in ("whoosh", "swoosh", "transition", "wind", "ocean", "wave")):
        out, state = [], 0.0
        for i in range(n):
            frac = i / n
            coeff = 0.02 + 0.5 * math.sin(math.pi * frac) ** 2  # sweep up/down
            state += coeff * (rng.uniform(-1, 1) - state)
            out.append(1.6 * math.sin(math.pi * frac) * state)
        return out
    if any(w in p for w in ("beep", "alarm", "notification", "pop", "click")):
        out = [0.0] * n
        pulses = 2 if "alarm" in p or "notification" in p else 1
        for k in range(pulses):
            start = int(k * 0.35 * sr)
            length = min(int(0.18 * sr), n - start)
            env = _envelope(length, 0.005, 0.02, sr)
            for i in range(length):
                out[start + i] += 0.7 * env[i] * math.sin(
                    2 * math.pi * 1046.5 * i / sr)
        return out
    # Default: short seeded tonal burst so unknown prompts still produce
    # deterministic, clearly-synthetic audio instead of an error.
    f = rng.choice([220.0, 330.0, 440.0, 550.0])
    env = _envelope(n, 0.01, duration_sec * 0.6, sr)
    return [0.6 * env[i] * math.sin(2 * math.pi * f * i / sr) for i in range(n)]
