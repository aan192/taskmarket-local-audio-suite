"""One CLI, three pipelines: tts / music / sfx (+ batch, models, measure).

Examples (offline mock path, the default):
  python -m local_audio_suite tts   --text "Hello world" --out hello.wav
  python -m local_audio_suite music --prompt "calm lofi piano" --duration 20 --out loop.wav
  python -m local_audio_suite sfx   --prompt "gentle rain" --duration 3 --out rain.wav
  python -m local_audio_suite batch examples/batch.json --out-dir out/
  python -m local_audio_suite tts --batch lines.csv --out-dir out/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audio import peak_dbfs, read_wav
from .batch import BatchError, BatchItem, parse_batch
from .loudness import integrated_lufs
from .models import REGISTRY, MissingModelError
from .pipeline import CONSENT_WARNING, ConsentError, run_items


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="mock",
                   help="mock (offline, default) or a registered local model")
    p.add_argument("--adapter-cmd", default=None,
                   help="local command template for a real model: "
                        "'cmd --in {input} --out {output} --seed {seed} "
                        "--duration {duration} --model {model_path}'")
    p.add_argument("--model-path", default=None,
                   help="where you installed the real model (never downloaded here)")
    p.add_argument("--target-lufs", type=float, default=-14.0,
                   help="loudness target in LUFS (default -14)")
    p.add_argument("--peak-ceiling", type=float, default=-1.0,
                   help="peak ceiling in dBFS (default -1)")
    p.add_argument("--sample-rate", type=int, default=22050,
                   help="mock sample rate (default 22050)")
    p.add_argument("--consent-confirmed", action="store_true",
                   help="confirm documented consent for voice cloning")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-audio-suite",
        description="Offline-first TTS + music + SFX pipelines (local models only).")
    sub = parser.add_subparsers(dest="command", required=True)
    for kind, help_text in (("tts", "text -> speech WAV"),
                            ("music", "prompt -> loopable music WAV"),
                            ("sfx", "prompt -> short SFX WAV")):
        p = sub.add_parser(kind, help=help_text)
        p.add_argument("--text" if kind == "tts" else "--prompt",
                       dest="text", default=None)
        p.add_argument("--batch", default=None, help="JSON/CSV batch file")
        p.add_argument("--out", default=None, help="output WAV (single item)")
        p.add_argument("--out-dir", default=None, help="output dir (batch)")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--duration", type=float, default=None,
                       help="seconds (music default 20, sfx default 2)")
        p.add_argument("--voice-clone", action="store_true",
                       help="request voice cloning (consent-gated; see README)")
        _add_common(p)
    p = sub.add_parser("batch", help="run a mixed JSON/CSV batch file")
    p.add_argument("batch_file")
    p.add_argument("--out-dir", required=True)
    _add_common(p)
    sub.add_parser("models", help="list registered models + weight licenses")
    p = sub.add_parser("measure", help="measure LUFS / peak of a WAV")
    p.add_argument("wav")
    return parser


def _report(entries: list[dict], out_dir: Path) -> None:
    for e in entries:
        print(f"{e['output']}: {e['kind']} model={e['model']} seed={e['seed']} "
              f"{e['duration_sec']}s LUFS {e['lufs_before']} -> {e['lufs_after']} "
              f"(target {e['target_lufs']})")
    print(f"manifest: {out_dir / 'manifest.json'}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "models":
            for info in REGISTRY.values():
                print(f"{info.name} [{info.kind}] weights: {info.license}\n"
                      f"  source: {info.source}\n  {info.notes}")
            return 0
        if args.command == "measure":
            samples, rate = read_wav(args.wav)
            print(f"{args.wav}: {len(samples) / rate:.2f}s @ {rate} Hz, "
                  f"{integrated_lufs(samples, rate):.2f} LUFS (approx. BS.1770), "
                  f"peak {peak_dbfs(samples):.2f} dBFS")
            return 0
        common = dict(model=args.model, adapter_cmd=args.adapter_cmd,
                      model_path=args.model_path, target_lufs=args.target_lufs,
                      peak_ceiling_dbfs=args.peak_ceiling,
                      sample_rate=args.sample_rate,
                      consent_confirmed=args.consent_confirmed)
        if args.command == "batch":
            items = parse_batch(args.batch_file)
            out_dir = Path(args.out_dir)
        elif args.batch:
            items = parse_batch(args.batch, default_kind=args.command)
            out_dir = Path(args.out_dir or "out")
        else:
            if not args.text or not args.text.strip():
                raise BatchError(
                    f"{args.command}: provide --{'text' if args.command == 'tts' else 'prompt'} "
                    f"or --batch FILE")
            if args.voice_clone:
                print(CONSENT_WARNING, file=sys.stderr)
            out = Path(args.out or f"{args.command}.wav")
            items = [BatchItem(args.command, args.text.strip(), out.name,
                               args.seed, args.duration, args.voice_clone)]
            out_dir = out.parent if str(out.parent) else Path(".")
        entries = run_items(items, out_dir, **common)
        _report(entries, out_dir)
        return 0
    except (BatchError, ConsentError, MissingModelError, ValueError,
            RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
