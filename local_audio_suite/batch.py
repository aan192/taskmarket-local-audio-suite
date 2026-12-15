"""Batch file parsing (JSON or CSV) with row-level error messages.

Item fields:
  kind          tts | music | sfx            (required unless CLI default)
  text / prompt input text (either name)     (required, non-empty)
  output        output file name            (optional; auto-named)
  seed          integer                      (optional, default 42)
  duration_sec  number > 0                   (optional; music/sfx)
  voice_clone   true/false                   (optional; consent-gated)
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

KINDS = ("tts", "music", "sfx")


class BatchError(ValueError):
    """A batch file is malformed; message names the offending row."""


@dataclass
class BatchItem:
    kind: str
    text: str
    output: str | None = None
    seed: int = 42
    duration_sec: float | None = None
    voice_clone: bool = False


def _coerce(raw: dict, where: str, default_kind: str | None) -> BatchItem:
    if not isinstance(raw, dict):
        raise BatchError(f"{where}: each item must be an object/row, got {type(raw).__name__}")
    kind = str(raw.get("kind") or default_kind or "").strip().lower()
    if kind not in KINDS:
        raise BatchError(f"{where}: kind must be one of {KINDS}, got {kind!r}")
    text = raw.get("text", raw.get("prompt", raw.get("input", "")))
    text = str(text).strip()
    if not text:
        raise BatchError(f"{where}: missing non-empty 'text' (or 'prompt')")
    try:
        seed = int(raw.get("seed") or 42)
    except (TypeError, ValueError):
        raise BatchError(f"{where}: seed must be an integer, got {raw.get('seed')!r}")
    duration = raw.get("duration_sec", raw.get("duration"))
    if duration in (None, ""):
        duration_sec = None
    else:
        try:
            duration_sec = float(duration)
        except (TypeError, ValueError):
            raise BatchError(f"{where}: duration_sec must be a number, got {duration!r}")
        if duration_sec <= 0 or duration_sec > 600:
            raise BatchError(f"{where}: duration_sec must be in (0, 600], got {duration_sec}")
    vc = raw.get("voice_clone", False)
    voice_clone = vc is True or str(vc).strip().lower() in ("1", "true", "yes")
    output = str(raw["output"]).strip() if raw.get("output") else None
    if output and ("/" in output or "\\" in output or output in (".", "..")):
        raise BatchError(f"{where}: output must be a plain file name, got {output!r}")
    return BatchItem(kind, text, output, seed, duration_sec, voice_clone)


def parse_batch(path: str | Path,
                default_kind: str | None = None) -> list[BatchItem]:
    path = Path(path)
    if not path.is_file():
        raise BatchError(f"batch file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BatchError(f"{path}: invalid JSON: {exc}") from exc
        rows = data.get("items") if isinstance(data, dict) else data
        if not isinstance(rows, list) or not rows:
            raise BatchError(f"{path}: expected a non-empty JSON list or {{'items': [...]}}")
        return [_coerce(r, f"{path} item {i + 1}", default_kind)
                for i, r in enumerate(rows)]
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise BatchError(f"{path}: CSV has no data rows")
        return [_coerce(r, f"{path} row {i + 2}", default_kind)
                for i, r in enumerate(rows)]
    raise BatchError(f"{path}: unsupported batch format {suffix!r}; use .json or .csv")
