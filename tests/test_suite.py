"""Offline test suite (stdlib unittest, mock path only, no network)."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from local_audio_suite import synth
from local_audio_suite.audio import read_wav
from local_audio_suite.batch import BatchError, BatchItem, parse_batch
from local_audio_suite.cli import main
from local_audio_suite.loudness import integrated_lufs, normalize
from local_audio_suite.models import MissingModelError
from local_audio_suite.pipeline import ConsentError, run_items

SR = 22050


class TestBatchParsing(unittest.TestCase):
    def _write(self, name, content):
        d = tempfile.mkdtemp()
        p = Path(d) / name
        p.write_text(content)
        return p

    def test_json_list_and_items_wrapper(self):
        items = parse_batch(self._write("b.json", json.dumps(
            [{"kind": "tts", "text": "hi", "seed": 7},
             {"kind": "sfx", "prompt": "rain", "duration_sec": 3}])))
        self.assertEqual([i.kind for i in items], ["tts", "sfx"])
        self.assertEqual(items[0].seed, 7)
        items = parse_batch(self._write("b.json", json.dumps(
            {"items": [{"kind": "music", "prompt": "calm"}]})))
        self.assertEqual(items[0].kind, "music")

    def test_csv(self):
        items = parse_batch(self._write(
            "b.csv", "kind,text,seed,duration_sec\nmusic,calm piano,5,20\n"))
        self.assertEqual(items[0].duration_sec, 20.0)

    def test_bad_inputs_are_clear(self):
        for content, name in [
                ('[{"kind":"video","text":"x"}]', "b.json"),      # bad kind
                ('[{"kind":"tts","text":"  "}]', "b.json"),        # empty text
                ('[{"kind":"tts","text":"x","seed":"abc"}]', "b.json"),
                ('[{"kind":"sfx","prompt":"x","duration_sec":-1}]', "b.json"),
                ('not json', "b.json"),
                ('[]', "b.json")]:
            with self.assertRaises(BatchError, msg=content):
                parse_batch(self._write(name, content))
        with self.assertRaises(BatchError):
            parse_batch("/nonexistent/batch.json")
        with self.assertRaises(BatchError):
            parse_batch(self._write("b.txt", "hello"))


class TestLoudness(unittest.TestCase):
    def test_synthetic_sine_hits_target(self):
        sine = [0.1 * math.sin(2 * math.pi * 1000 * i / SR)
                for i in range(SR * 3)]
        result = normalize(sine, SR, target_lufs=-14.0)
        self.assertAlmostEqual(result.lufs_after, -14.0, delta=0.5)
        self.assertTrue(result.target_reached)
        self.assertLessEqual(result.peak_dbfs_after, -1.0 + 1e-6)

    def test_configurable_target_and_peak_ceiling(self):
        # Loud, peaky signal: ceiling must win over an unreachable target.
        peaky = [0.99 if i % 1000 == 0 else 0.001 for i in range(SR * 2)]
        result = normalize(peaky, SR, target_lufs=-6.0)
        self.assertLessEqual(result.peak_dbfs_after, -1.0 + 1e-6)
        quiet = [0.05 * math.sin(2 * math.pi * 440 * i / SR)
                 for i in range(SR * 2)]
        self.assertAlmostEqual(
            normalize(quiet, SR, target_lufs=-23.0).lufs_after, -23.0, delta=0.5)

    def test_silence_rejected(self):
        with self.assertRaises(ValueError):
            normalize([0.0] * SR, SR)
        self.assertEqual(integrated_lufs([0.0] * SR, SR), float("-inf"))


class TestMockPipelines(unittest.TestCase):
    def test_deterministic_per_seed(self):
        a = synth.mock_music("calm piano", 42, SR, 8.0)
        b = synth.mock_music("calm piano", 42, SR, 8.0)
        c = synth.mock_music("calm piano", 43, SR, 8.0)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_music_loops_seamlessly(self):
        loop = synth.mock_music("calm ambient pad", 42, SR, 20.0)
        self.assertGreater(len(loop) / SR, 15)
        self.assertLess(abs(loop[0] - loop[-1]), 0.05)

    def test_manifest_fields_and_loudness(self):
        with tempfile.TemporaryDirectory() as d:
            items = [BatchItem("tts", "Hello world", "hello.wav", 42),
                     BatchItem("music", "calm lofi", "loop.wav", 42, 16.0),
                     BatchItem("sfx", "gentle rain", "rain.wav", 42, 2.0)]
            entries = run_items(items, d)
            manifest = json.loads((Path(d) / "manifest.json").read_text())
            self.assertEqual(len(manifest["items"]), 3)
            for e in entries:
                for field in ("input", "model", "seed", "duration_sec",
                              "license", "lufs_before", "lufs_after"):
                    self.assertIn(field, e)
                self.assertAlmostEqual(e["lufs_after"], -14.0, delta=0.5)
                samples, rate = read_wav(Path(d) / e["output"])
                self.assertAlmostEqual(
                    integrated_lufs(samples, rate), -14.0, delta=0.5)


class TestErrorsAndConsent(unittest.TestCase):
    def test_missing_model_is_clear(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(MissingModelError) as ctx:
                run_items([BatchItem("tts", "hi")], d, model="kokoro-82m")
            self.assertIn("official source", str(ctx.exception))
            with self.assertRaises(MissingModelError):
                run_items([BatchItem("tts", "hi")], d, model="nope")
            with self.assertRaises(MissingModelError):  # wrong pipeline
                run_items([BatchItem("sfx", "rain")], d, model="kokoro-82m")

    def test_voice_clone_requires_consent(self):
        with tempfile.TemporaryDirectory() as d:
            item = BatchItem("tts", "hi", voice_clone=True)
            with self.assertRaises(ConsentError):
                run_items([item], d)
            entries = run_items([item], d, consent_confirmed=True)
            self.assertIn("documented consent", entries[0]["consent_warning"])

    def test_cli_smoke_and_bad_input_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            out = str(Path(d) / "x.wav")
            self.assertEqual(main(["sfx", "--prompt", "doorbell chime",
                                   "--duration", "2", "--out", out]), 0)
            self.assertTrue(Path(out).is_file())
            self.assertEqual(main(["tts", "--out", out]), 2)  # no text
            self.assertEqual(main(["models"]), 0)


if __name__ == "__main__":
    unittest.main()
