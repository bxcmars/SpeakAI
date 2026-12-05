import hashlib
import io
import subprocess
import sys
import unittest
import wave
from pathlib import Path
from uuid import uuid4

from benchmark import ROOT, benchmark_voice
from fetch_models import download


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.output = ROOT / "local" / "cache" / "tts-tests" / uuid4().hex
        self.output.mkdir(parents=True)
        self.addCleanup(self.clean_output)

    def clean_output(self):
        for file in self.output.iterdir():
            file.unlink()
        self.output.rmdir()

    def test_preserves_each_speed_and_measures_against_wav_duration(self):
        def synthesize(text, speed):
            self.assertEqual(text, "Read aloud.")
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as audio:
                audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                frames = 4000 if speed == 1.0 else 5000
                audio.writeframes(b"\x01\x00" * frames)
            return buffer.getvalue()

        result = benchmark_voice(
            "demo", synthesize, {"short": "Read aloud."}, (1.0, 0.8), 2, self.output
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(len(list(self.output.glob("*.wav"))), 2)
        for row, speed, duration in zip(result, (1.0, 0.8), (0.5, 0.625)):
            self.assertEqual(row["speed"], speed)
            self.assertEqual(row["audio_seconds"], duration)
            self.assertEqual(len(row["synthesis_seconds"]), 2)
            with wave.open(str(self.output / row["wav"]), "rb") as audio:
                self.assertEqual(audio.getframerate(), 8000)
                self.assertEqual(audio.getnframes() / 8000, duration)
            self.assertAlmostEqual(
                row["real_time_factor"], row["median_seconds"] / duration
            )

    def test_missing_model_is_reported_before_importing_inference_package(self):
        script = Path(__file__).with_name("benchmark.py")
        result = subprocess.run(
            [sys.executable, str(script), "kokoro", "--models", str(self.output)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("kokoro-v1.0.onnx", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_redownloads_corrupted_cached_weight(self):
        source = self.output / "upstream.onnx"
        source.write_bytes(b"verified weight bytes")
        cached = self.output / "cached.onnx"
        cached.write_bytes(b"damaged cached weight")
        asset = {
            "file": cached.name,
            "url": source.as_uri(),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }

        download(asset, self.output)

        self.assertEqual(cached.read_bytes(), b"verified weight bytes")
        self.assertEqual(list(self.output.glob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
