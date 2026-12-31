import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from server.edit_review import review


class ReviewTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.audio = self.root / "reading.wav"
        self.audio.write_bytes(b"recording")

    def analyze(self, text="dog", version=1):
        return review(self.root, self.audio, text, dict(version_id=version, word_timings=[{}]))

    @patch("server.edit_review.subprocess.run")
    def test_selection(self, run):
        run.return_value.stdout = b'[{"start":0,"end":3,"seconds":[1,2]}]'
        report = dict(start_offset=4, end_offset=7, word_timings=[{}])
        items = review(self.root, self.audio, "the dog ran", report)
        self.assertEqual(review(self.root, self.audio, "the dog ran", report), items)
        run.assert_called_once()
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), "dog")
        self.assertEqual(items, [dict(start=4, end=7, seconds=[1, 2])])

    @patch("server.edit_review.subprocess.run")
    def test_missing_alignment(self, run):
        self.assertEqual(review(self.root, self.audio, "dog", {}), [])
        run.assert_not_called()

    @patch("server.edit_review._busy")
    def test_contention_waits_without_releasing_another_job(self, busy):
        busy.acquire.return_value = False
        with self.assertRaisesRegex(RuntimeError, "busy"):
            review(self.root, self.audio, "dog", dict(word_timings=[{}]))
        busy.acquire.assert_called_once_with(timeout=125)
        busy.release.assert_not_called()

    @patch("server.edit_review.subprocess.run")
    def test_empty_result_and_invalidation(self, run):
        run.return_value.stdout = b"[]"
        self.assertEqual(self.analyze(), [])
        self.assertEqual(self.analyze(), [])
        run.assert_called_once()
        self.audio.write_bytes(b"changed")
        self.analyze()
        self.analyze("cat")
        self.analyze("cat", 2)
        with patch("server.edit_review._key", return_value="updated-model"):
            self.analyze("cat", 2)
        self.assertEqual(run.call_count, 5)

    @patch("server.edit_review.subprocess.run")
    def test_failure_and_corruption_retry(self, run):
        path = self.root / "huper.json"
        run.side_effect = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            self.analyze()
        self.assertFalse(path.exists())
        run.side_effect = None
        run.return_value.stdout = b"[{}]"
        with self.assertRaises(ValueError):
            self.analyze()
        self.assertFalse(path.exists())
        run.return_value.stdout = b"[]"
        self.analyze()
        path.write_bytes(b"{")
        self.analyze()
        self.assertEqual(run.call_count, 4)

    @patch("server.edit_review.subprocess.run")
    def test_opening_report_never_runs_model(self, run):
        def saved():
            return review(self.root, self.audio, "dog", dict(version_id=1, word_timings=[{}]), cache_only=True)

        self.assertIsNone(saved())
        run.assert_not_called()
        run.return_value.stdout = b"[]"
        self.analyze()
        self.assertEqual(saved(), [])
        self.audio.write_bytes(b"changed")
        self.assertIsNone(saved())
        run.assert_called_once()
