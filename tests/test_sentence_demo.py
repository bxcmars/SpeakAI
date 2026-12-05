from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class SentenceDemoTests(unittest.TestCase):
    def setUp(self):
        from server.demo import DemoAudio

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.kokoro_dir = root / "models"
        self.kokoro_dir.mkdir()
        (self.kokoro_dir / "kokoro-v1.0.onnx").write_bytes(b"test model")
        (self.kokoro_dir / "voices-v1.0.bin").write_bytes(b"test voices")
        self.audio_dir = root / "audio"
        self.demo = DemoAudio(self.kokoro_dir, self.audio_dir)
        self.demo_class = DemoAudio

    def test_same_sentence_reuses_cache_after_service_restart(self):
        with patch.object(self.demo_class, "_synthesize", return_value=b"demo") as synthesize:
            first = self.demo.wav_for("I usually read aloud after class.")
            restarted = self.demo_class(self.kokoro_dir, self.audio_dir)
            second = restarted.wav_for("I usually read aloud after class. ")
        self.assertEqual(first, second)
        self.assertEqual(first.read_bytes(), b"demo")
        synthesize.assert_called_once_with("I usually read aloud after class.")

    def test_text_and_voice_file_changes_use_different_cache_entries(self):
        with patch.object(self.demo_class, "_synthesize", return_value=b"demo"):
            first = self.demo.wav_for("I read after class.")
            edit = self.demo.wav_for("I read after school.")
            (self.kokoro_dir / "voices-v1.0.bin").write_bytes(b"updated voices")
            upgraded = self.demo.wav_for("I read after class.")
            restarted = self.demo_class(self.kokoro_dir, self.audio_dir)
            self.assertEqual(upgraded, restarted.wav_for("I read after class."))
        self.assertEqual(len({first, edit, upgraded}), 3)

    def test_synthesis_failure_leaves_no_cache_entry_and_can_be_retried(self):
        with patch.object(self.demo_class, "_synthesize", side_effect=[RuntimeError("failure"), b"demo"]):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                self.demo.wav_for("I read after class.")
            self.assertEqual(list(self.audio_dir.glob("*")), [])
            self.assertEqual(self.demo.wav_for("I read after class.").read_bytes(), b"demo")
