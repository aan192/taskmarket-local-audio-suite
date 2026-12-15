"""Approximate BS.1770 integrated loudness (LUFS) + normalization.

What this is, honestly
----------------------
A small, dependency-free *approximation* of ITU-R BS.1770 gated loudness:

1. K-weighting: the standard two-stage filter (a high-frequency shelf
   followed by a high-pass), with biquad coefficients designed at the
   actual sample rate from the published filter parameters
   (shelf f0=1681.97 Hz, G=+4.0 dB, Q=0.707; high-pass f0=38.14 Hz,
   Q=0.500) using the RBJ audio-EQ cookbook formulas.
2. Gating: 400 ms blocks with 75% overlap, an absolute gate at -70 LUFS
   and a relative gate 10 LU below the ungated level, as in BS.1770.
3. Integrated loudness = -0.691 + 10*log10(mean of gated block energies)
   (mono: channel weight 1.0).

What it is not: a certified BS.1770 meter.  Differences vs. a reference
implementation (e.g. pyloudnorm / ffmpeg loudnorm) are typically a few
tenths of a LU on broadband material, more on pure tones or very short
clips.  It is more than accurate enough to land every output of this
suite on the same -14 LUFS target, which is the actual job here; the
manifest records before/after values from this same meter so the numbers
are internally consistent and reproducible offline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _biquad(kind: str, f0: float, q: float, gain_db: float, sr: int):
    """RBJ cookbook biquad coefficients (b0,b1,b2,a1,a2), a0 normalized."""
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w = math.cos(w0)
    if kind == "highpass":
        b0 = (1 + cos_w) / 2; b1 = -(1 + cos_w); b2 = (1 + cos_w) / 2
        a0 = 1 + alpha; a1 = -2 * cos_w; a2 = 1 - alpha
    elif kind == "highshelf":
        a_gain = 10.0 ** (gain_db / 40.0)
        sq = 2.0 * math.sqrt(a_gain) * alpha
        b0 = a_gain * ((a_gain + 1) + (a_gain - 1) * cos_w + sq)
        b1 = -2 * a_gain * ((a_gain - 1) + (a_gain + 1) * cos_w)
        b2 = a_gain * ((a_gain + 1) + (a_gain - 1) * cos_w - sq)
        a0 = (a_gain + 1) - (a_gain - 1) * cos_w + sq
        a1 = 2 * ((a_gain - 1) - (a_gain + 1) * cos_w)
        a2 = (a_gain + 1) - (a_gain - 1) * cos_w - sq
    else:  # pragma: no cover - internal guard
        raise ValueError(kind)
    return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def _run_biquad(samples, coeffs):
    b0, b1, b2, a1, a2 = coeffs
    out = []
    x1 = x2 = y1 = y2 = 0.0
    for x in samples:
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out.append(y)
        x2, x1 = x1, x
        y2, y1 = y1, y
    return out


def k_weight(samples: list[float], sample_rate: int) -> list[float]:
    shelf = _biquad("highshelf", 1681.974450955533, 0.7071752369554196,
                    3.999843853973347, sample_rate)
    hp = _biquad("highpass", 38.13547087602444, 0.5003270373238773, 0.0,
                 sample_rate)
    return _run_biquad(_run_biquad(samples, shelf), hp)


def integrated_lufs(samples: list[float], sample_rate: int) -> float:
    """Gated integrated loudness in LUFS; -inf for silence."""
    if not samples:
        return float("-inf")
    weighted = k_weight(samples, sample_rate)
    block = max(1, int(round(0.400 * sample_rate)))   # 400 ms blocks
    hop = max(1, block // 4)                          # 75% overlap
    energies: list[float] = []
    if len(weighted) <= block:
        energies.append(sum(s * s for s in weighted) / len(weighted))
    else:
        # Prefix sums make each block's mean square O(1).
        prefix = [0.0]
        for s in weighted:
            prefix.append(prefix[-1] + s * s)
        start = 0
        while start + block <= len(weighted):
            energies.append((prefix[start + block] - prefix[start]) / block)
            start += hop
    energies = [e for e in energies if e > 0]
    if not energies:
        return float("-inf")

    def loudness(mean_energy: float) -> float:
        return -0.691 + 10.0 * math.log10(mean_energy)

    # Absolute gate (-70 LUFS), then relative gate (-10 LU).
    abs_gated = [e for e in energies if loudness(e) > -70.0]
    if not abs_gated:
        return float("-inf")
    ungated = loudness(sum(abs_gated) / len(abs_gated))
    rel_gated = [e for e in abs_gated if loudness(e) > ungated - 10.0]
    return loudness(sum(rel_gated) / len(rel_gated))


@dataclass
class NormalizationResult:
    samples: list[float]
    lufs_before: float
    lufs_after: float
    gain_db: float
    target_lufs: float
    peak_dbfs_after: float
    target_reached: bool  # False if the peak ceiling limited the gain


def normalize(samples: list[float], sample_rate: int,
              target_lufs: float = -14.0,
              peak_ceiling_dbfs: float = -1.0) -> NormalizationResult:
    """Gain-stage `samples` to `target_lufs`, never exceeding the ceiling.

    If reaching the target would push peaks past the ceiling we apply the
    largest safe gain instead and say so (`target_reached=False`) rather
    than clipping or silently limiting.
    """
    from .audio import apply_gain_db, peak_dbfs

    before = integrated_lufs(samples, sample_rate)
    if not math.isfinite(before):
        raise ValueError("cannot loudness-normalize silent audio")
    wanted_gain = target_lufs - before
    max_gain = peak_ceiling_dbfs - peak_dbfs(samples)
    gain = min(wanted_gain, max_gain)
    out = apply_gain_db(samples, gain)
    after = integrated_lufs(out, sample_rate)
    return NormalizationResult(
        samples=out, lufs_before=before, lufs_after=after, gain_db=gain,
        target_lufs=target_lufs, peak_dbfs_after=peak_dbfs(out),
        target_reached=abs(after - target_lufs) <= 0.5)
