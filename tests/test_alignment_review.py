import unittest
from unittest.mock import Mock

from server.asr import Word
from server.pronunciation import _Observation, _unsupported_anchor
from server.reading import (_reference, _trace_alignment, _word_timings, review_alignment,
                            retry_comparison)
from server.text import article_segments


class AnchorReviewTests(unittest.TestCase):
    def setUp(self):
        self.text = "We packed fresh fruit today."
        self.reference = _reference({"segments": [
            {"id": i, "kind": kind, "start": start, "text": self.text[start:stop]}
            for i, (kind, start, stop) in enumerate(article_segments(self.text))]})
        self.words = tuple(Word(token, i * .5, (i + 1) * .5)
                           for i, token in enumerate("we pack the fresh fruit today".split()))
        self.alignment = _trace_alignment(self.reference, self.words)
        self.report = {"scope": "article", "article_id": 4, "version_id": 10, "attempt_id": "first",
                       "assessment_version": 1, "asr": {"engine": "faster-whisper"}, "duration_seconds": 3,
                       "findings": [], "word_timings": _word_timings(
                           self.text, self.reference, self.words, self.alignment.stable_matches, 3, "/first")}

    def review(self, reviewer):
        review_alignment(self.report, self.reference, self.words, self.alignment, "audio", reviewer)

    def test_only_ambiguous_adjacent_match_is_rechecked_and_not_counted_as_a_certain_omission(self):
        reviewer = Mock(return_value={2: {"observed_phones": []}})
        self.review(reviewer)
        self.assertEqual(reviewer.call_args.args[1], [(2, self.words[3], .5, 2.5)])
        finding, = self.report["findings"]
        self.assertEqual((finding["expected"], finding["kind"]), ("fresh", "alignment_review"))
        self.assertEqual(finding["context"], {"text": "packed … fruit", "start_seconds": .2, "end_seconds": 2.8})
        self.assertNotIn("fresh", [w["text"] for w in self.report["word_timings"]])
        self.assertIn("fruit", [w["text"] for w in self.report["word_timings"]])
        self.assertEqual(self.alignment.omitted, [])

    def test_unambiguous_content_and_unavailable_backend_do_not_invent_omissions(self):
        reviewer = Mock(side_effect=OSError("offline"))
        with self.assertLogs("server.reading", "WARNING"):
            self.review(reviewer)
        self.assertEqual(self.report["anchor_review"], "unavailable")
        self.assertFalse(self.report["findings"])
        words = tuple(Word(w.text.lower(), i * .5, (i + 1) * .5) for i, w in enumerate(self.reference))
        review_alignment(self.report, self.reference, words, _trace_alignment(self.reference, words), "audio", reviewer)
        self.assertEqual(reviewer.call_count, 1)

    def test_phonetic_counterevidence_requires_flanks_and_checks_nearby_vowels(self):
        def check(labels):
            observations = [_Observation(phone, int(t*16000), int(t*16000)+320, .95, .1) for phone, t in labels]
            return _unsupported_anchor(self.words[3], [("F", "R", "EH", "SH")], .5, 2.5, observations)
        sides = [("K", 1.1), ("T", 2.4)]
        self.assertIsNone(check([]))
        self.assertIsNone(check(sides[:1]))
        self.assertIsNone(check(sides + [("R", 1.8)]))
        self.assertIsNone(check(sides + [("EH", 2.1)]))
        self.assertIsNotNone(check(sides + [("AH", 1.55)]))

    def test_pair_requires_same_parent_version_offsets_engine_and_stable_timing(self):
        retry = self.report | {"scope": "sentence", "attempt_id": "second", "first_attempt_id": "first",
                               "start_offset": 0, "end_offset": len(self.text), "findings": []}
        self.review(Mock(return_value={2: {}}))
        item, = retry_comparison(self.report, retry)
        self.assertEqual(item["retry_status"], "matched")
        self.assertEqual(item["retry_word_time"], {"start_seconds": 1.5, "end_seconds": 2.0})
        self.assertTrue(item["first_context_audio_url"].endswith("/findings/1/audio"))
        for change in ({"version_id": 11}, {"first_attempt_id": "someone-else"}, {"end_offset": 10}):
            self.assertEqual(retry_comparison(self.report, retry | change), [])
        for change in ({"word_timings": []}, {"asr": {"engine": "different"}},
                       {"word_timings": [dict(w, start_offset=100) for w in retry["word_timings"]]},
                       {"anchor_review": "unavailable"}):
            uncertain, = retry_comparison(self.report, retry | change)
            self.assertEqual(uncertain["retry_status"], "unconfirmed")
            self.assertIsNone(uncertain["retry_word_time"])
