from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from server.asr import AsrUnavailable, Word
from server.comparison import _incompatible
from server.parakeet import ParakeetAsr, word_times


class ParakeetTests(unittest.TestCase):
    def test_join_pieces_and_clip_last_word(self):
        words = word_times(["▁Hel", "lo", ",", "▁world", "."], [0, .1, .2, .5, .8], .9)
        self.assertEqual(words, [Word("hello", 0, .5), Word("world", .5, .9)])

    def test_ambiguous_pieces_do_not_invent_word_boundaries(self):
        self.assertEqual(word_times(["▁one-two"], [0], 1), [Word("one"), Word("two")])
        self.assertEqual(word_times(["▁one"], [], 1), [])

    def test_bad_token_times_fall_back_to_text_only(self):
        for times in ([0, float("nan")], [.4, .3], [0, 1], [-.1, .5]):
            self.assertEqual(word_times(["▁one", "▁two"], times, 1), [])

    def test_missing_and_modified_assets_fail_closed(self):
        with TemporaryDirectory() as folder:
            model = ParakeetAsr(Path(folder))
            with self.assertRaises(AsrUnavailable):
                model._load()
            (Path(folder) / "inventory.json").write_text("{}")
            with self.assertRaises(AsrUnavailable):
                model._load()

    def test_comparison_requires_matching_model(self):
        model = dict(engine="parakeet", version="2.0.4", model="para", device="cpu", language="en",
                     word_timing="tdt", weights_sha256="a"*64, decoding="greedy_search", compute_type="int8", threads=4)
        report = dict(scope="article", mode="independent", version_id=2, assessment_version=1, asr=model)
        self.assertIsNone(_incompatible(report, report))
        self.assertEqual(_incompatible(report, dict(report, asr=dict(model, version="other"))), "model")
