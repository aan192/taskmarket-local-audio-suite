# Submission: Local Audio Suite — TTS + Background Music + Sound Effects

Task: 0x2798981204004ccc1fad2b0b89e2ca9190e64cac0083d436452e279cd49f8896 (5 USDC on Base)
Repo: https://github.com/aan192/taskmarket-local-audio-suite
License: MIT (this code). No model weights are included.

## What is delivered

- One CLI, three pipelines: `tts` (text -> WAV), `music` (prompt -> loopable
  WAV), `sfx` (prompt -> WAV), plus `batch`, `models`, `measure`.
- JSON/CSV batch files for every pipeline; `manifest.json` per run with
  input, model, model source, license, seed, duration, sample rate,
  target LUFS, LUFS before/after, gain, peak, runtime.
- Loudness normalization to -14 LUFS (configurable `--target-lufs`,
  peak ceiling `--peak-ceiling`) using a dependency-free approximate
  BS.1770 implementation (K-weighting + absolute/relative gating),
  explained honestly in README and `loudness.py`.
- Python 3.11+ standard library only; zero dependencies; fully offline.

## Model / license story (honest)

Runnable here: the **mock** path only — deterministic procedural
synthesizers for offline CI. Mock TTS is a formant-buzz contour, **not
intelligible speech**. Real models are registered only if their *weights*
are Apache-2.0/MIT, checked against official sources (Dec 2026), and are
wired through an external-command adapter; they were **not downloaded or
run** for this submission:

- TTS: Kokoro-82M, Apache-2.0 weights — https://huggingface.co/hexgrad/Kokoro-82M/blob/main/README.md
- Music: ACE-Step v1, Apache-2.0 — https://github.com/ACE-Music/ACE-Step
  (full bf16 weights are several GB; 4 GB VRAM would need quantization/offload)
- SFX: MOSS-SoundEffect v2.0, Apache-2.0 per model card —
  https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect/blob/main/README.md
  (no official VRAM figure published)

Rejected: MusicGen/AudioGen, MMAudio, Woosh, ControlFoley (CC-BY-NC
weights despite permissive code); Stable Audio (revenue-capped community
license, not Apache/MIT).

Voice cloning: not implemented in the mock path; requesting it requires
`--consent-confirmed` and records a consent warning in the manifest.
Cloning a third party without documented consent is not a feature.

## Samples (mock pipeline, exact command)

    python3 -m local_audio_suite batch examples/batch.json --out-dir samples/

samples/tts_welcome.wav (3.18s), samples/music_loop.wav (19.75s loop),
samples/sfx_rain.wav, samples/sfx_doorbell.wav, samples/sfx_whoosh.wav,
with samples/manifest.json (LUFS before/after per file).

## Measured runtime (mock, AMD EPYC 9D25, 4 vCPU, Python 3.12.3, no GPU)

`python3 scripts/benchmark.py`: TTS 10.83 s, music 24.27 s, SFX 14.99 s
wall time per minute of audio (generation + normalization).

## Tests

    python3 -m unittest discover -s tests -v   # 12 tests, all offline, OK

Covers batch parsing (JSON/CSV), manifest fields, loudness within 0.5 LU
on synthetic audio, missing-model and bad-input errors, consent gate,
seed determinism, seamless loop, CLI smoke.
