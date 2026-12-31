import json
from pathlib import Path
import unittest
from unittest.mock import patch

from server.edit_review import review


class ReviewTests(unittest.TestCase):
    @patch("server.edit_review.subprocess.run")
    def test_selection(self, run):
        run.return_value.stdout = b'[{"start":0,"end":3,"seconds":[1,2]}]'
        report = dict(start_offset=4, end_offset=7, word_timings=[{}])
        items = review(Path("."), Path("a.wav"), "the dog ran", report)
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), "dog")
        self.assertEqual(items, [dict(start=4, end=7, seconds=[1, 2])])

    @patch("server.edit_review.subprocess.run")
    def test_missing_alignment(self, run):
        self.assertEqual(review(Path("."), Path("a.wav"), "dog", {}), [])
        run.assert_not_called()

    @patch("server.edit_review._busy")
    def test_contention_waits_without_releasing_another_job(self, busy):
        busy.acquire.return_value = False
        with self.assertRaisesRegex(RuntimeError, "busy"):
            review(Path("."), Path("a.wav"), "dog", dict(word_timings=[{}]))
        busy.acquire.assert_called_once_with(timeout=125)
        busy.release.assert_not_called()
