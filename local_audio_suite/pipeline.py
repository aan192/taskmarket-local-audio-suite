"""Pipeline orchestration: generate -> loudness-normalize -> manifest."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .audio import write_wav
from .batch import BatchItem
from .loudness import normalize
from .models import ExternalCommandAdapter, MockAdapter, get_model

CONSENT_WARNING = (
    "VOICE CLONING: only clone your own voice, or a voice whose owner gave "
    "documented consent for this use. Cloning a third party without consent "
    "is not a feature of this suite and may be unlawful.")


class ConsentError(ValueError):
    """Voice cloning was requested without confirmed consent."""


def run_items(items: list[BatchItem], out_dir: str | Path, *,
              model: str = "mock", adapter_cmd: str | None = None,
              model_path: str | None = None, target_lufs: float = -14.0,
              peak_ceiling_dbfs: float = -1.0, sample_rate: int = 22050,
              consent_confirmed: bool = False) -> list[dict]:
    """Run every item; write WAVs + manifest.json into out_dir.

    Returns the manifest entries.  Raises ConsentError / MissingModelError /
    ValueError with a human-readable message on bad input - nothing is
    silently skipped.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(it.voice_clone for it in items) and not consent_confirmed:
        raise ConsentError(
            "voice_clone requested but consent not confirmed. "
            + CONSENT_WARNING
            + " If you have documented consent, re-run with --consent-confirmed.")
    entries: list[dict] = []
    for idx, item in enumerate(items, 1):
        info = get_model(model, item.kind)
        output_name = item.output or f"{idx:03d}_{item.kind}.wav"
        if not output_name.lower().endswith(".wav"):
            output_name += ".wav"
        output_path = out_dir / output_name
        started = time.perf_counter()
        if info.runnable_here:
            samples = MockAdapter(sample_rate).generate(
                item.kind, item.text, item.seed, item.duration_sec)
            rate = sample_rate
        else:
            adapter = ExternalCommandAdapter(info, adapter_cmd, model_path)
            tmp_path = out_dir / (output_name + ".raw.wav")
            samples, rate = adapter.generate_to_file(
                item.text, item.seed, item.duration_sec, tmp_path)
            tmp_path.unlink(missing_ok=True)
        result = normalize(samples, rate, target_lufs, peak_ceiling_dbfs)
        write_wav(output_path, result.samples, rate)
        entries.append({
            "input": item.text,
            "kind": item.kind,
            "output": output_name,
            "model": info.name,
            "model_source": info.source,
            "license": info.license,
            "seed": item.seed,
            "duration_sec": round(len(result.samples) / rate, 3),
            "sample_rate": rate,
            "target_lufs": target_lufs,
            "lufs_before": round(result.lufs_before, 2),
            "lufs_after": round(result.lufs_after, 2),
            "gain_db": round(result.gain_db, 2),
            "peak_dbfs_after": round(result.peak_dbfs_after, 2),
            "loudness_target_reached": result.target_reached,
            "voice_clone": item.voice_clone,
            "consent_warning": CONSENT_WARNING if item.voice_clone else None,
            "runtime_sec": round(time.perf_counter() - started, 3),
        })
    manifest = {"target_lufs": target_lufs, "items": entries}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return entries
