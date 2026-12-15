"""Model registry + adapter interface.

License rule for this suite: a model may only be registered if its
*weights* (not just its code) are Apache-2.0 or MIT.  That is why the
famous MusicGen / AudioGen weights (CC-BY-NC 4.0, non-commercial) are
deliberately absent - see README "Models we rejected".

Only the mock adapter ships runnable code.  Real models are integrated
through `ExternalCommandAdapter`: you install the model yourself from its
official source, then point this suite at a local command that turns
{input}/{seed}/{duration} into a WAV at {output}.  This suite never
downloads weights, never calls a cloud API, and never asks for or stores
credentials.  If the model/command is missing you get a clear error
telling you exactly what to install - not a silent fallback.
"""
from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import synth
from .audio import read_wav


class MissingModelError(RuntimeError):
    """The requested model/adapter is not installed locally."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    kind: str            # tts | music | sfx
    license: str         # weights license
    source: str          # official source only
    notes: str
    runnable_here: bool  # True only for the mock path


REGISTRY: dict[str, ModelInfo] = {
    "mock": ModelInfo(
        "mock", "tts/music/sfx", "MIT (this repo; no weights)",
        "included in this repository",
        "Procedural stand-in for offline CI. TTS output is NOT intelligible "
        "speech; music/SFX are simple synthesized loops/effects.",
        runnable_here=True),
    "kokoro-82m": ModelInfo(
        "kokoro-82m", "tts", "Apache-2.0 (weights)",
        "https://huggingface.co/hexgrad/Kokoro-82M/blob/main/README.md",
        "82M-parameter TTS, Apache-licensed weights per the official model "
        "card. Small enough for CPU / <=4 GB VRAM in principle; NOT "
        "downloaded or run by this submission - wire it via --adapter-cmd.",
        runnable_here=False),
    "ace-step-v1": ModelInfo(
        "ace-step-v1", "music", "Apache-2.0 (project + weights)",
        "https://github.com/ACE-Music/ACE-Step",
        "Text-to-music foundation model (3.5B). Official repo states "
        "Apache License 2.0. Full bf16 weights are several GB, so a 4 GB "
        "GPU needs quantization/offload; NOT downloaded or run here.",
        runnable_here=False),
    "moss-soundeffect-v2": ModelInfo(
        "moss-soundeffect-v2", "sfx", "Apache-2.0 (weights, per model card)",
        "https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect/blob/main/README.md",
        "1.3B DiT text-to-SFX, 48 kHz, up to 30 s; model card tags "
        "license: apache-2.0. Weight files are large and no official VRAM "
        "figure is published; NOT downloaded or run here.",
        runnable_here=False),
}

# Which registry models may serve each pipeline (mock serves all three).
KIND_MODELS = {
    "tts": {"mock", "kokoro-82m"},
    "music": {"mock", "ace-step-v1"},
    "sfx": {"mock", "moss-soundeffect-v2"},
}


def get_model(name: str, kind: str) -> ModelInfo:
    if name not in REGISTRY:
        raise MissingModelError(
            f"unknown model {name!r}; known models: {', '.join(sorted(REGISTRY))}")
    if name not in KIND_MODELS[kind]:
        raise MissingModelError(
            f"model {name!r} does not serve the {kind!r} pipeline; "
            f"choose one of: {', '.join(sorted(KIND_MODELS[kind]))}")
    return REGISTRY[name]


class MockAdapter:
    """Offline procedural adapter (see synth.py). Deterministic per seed."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate

    def generate(self, kind: str, text: str, seed: int,
                 duration_sec: float | None) -> list[float]:
        if kind == "tts":
            return synth.mock_tts(text, seed, self.sample_rate, duration_sec)
        if kind == "music":
            return synth.mock_music(text, seed, self.sample_rate,
                                    duration_sec or 20.0)
        return synth.mock_sfx(text, seed, self.sample_rate,
                              duration_sec or 2.0)


class ExternalCommandAdapter:
    """Run a user-installed local model via a command template.

    Template placeholders: {input} (text/prompt), {output} (WAV path to
    write), {seed}, {duration}, {model_path}.  Example for a locally
    installed Kokoro checkout (illustrative - adapt to your install):

        --model kokoro-82m --model-path ~/models/Kokoro-82M \\
        --adapter-cmd "python my_kokoro.py --text {input} --out {output} --seed {seed}"

    The command runs locally with no shell, inherits no credentials from
    this suite, and must produce a WAV; anything else is a clear error.
    """

    def __init__(self, info: ModelInfo, command_template: str | None,
                 model_path: str | None):
        self.info = info
        if not command_template:
            raise MissingModelError(
                f"model {info.name!r} is not bundled and no weights were "
                f"downloaded by this suite. Install it yourself from the "
                f"official source ({info.source}; weights license: "
                f"{info.license}), then re-run with --adapter-cmd "
                f"'<your local command with {{input}} {{output}} {{seed}} "
                f"{{duration}}>' and --model-path <where you installed it>. "
                f"Or use --model mock for the offline path.")
        if model_path and not Path(model_path).exists():
            raise MissingModelError(
                f"--model-path {model_path!r} does not exist; install "
                f"{info.name!r} from {info.source} first (this suite never "
                f"downloads weights).")
        self.template = command_template
        self.model_path = model_path or ""

    def generate_to_file(self, text: str, seed: int,
                         duration_sec: float | None,
                         output_path: Path) -> tuple[list[float], int]:
        rendered = self.template.format(
            input=text, output=str(output_path), seed=seed,
            duration=duration_sec or "", model_path=self.model_path)
        argv = shlex.split(rendered)
        if not argv:
            raise MissingModelError("empty --adapter-cmd")
        try:
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=3600)
        except FileNotFoundError as exc:
            raise MissingModelError(
                f"adapter command not found: {argv[0]!r} - is the model "
                f"installed locally? Official source: {self.info.source}"
            ) from exc
        if proc.returncode != 0:
            raise RuntimeError(
                f"adapter command failed (exit {proc.returncode}): "
                f"{proc.stderr.strip()[-500:]}")
        if not output_path.is_file():
            raise RuntimeError(
                f"adapter command finished but wrote no WAV at {output_path}")
        return read_wav(output_path)
