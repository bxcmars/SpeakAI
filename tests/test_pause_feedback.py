import unittest

from server.asr import Word
from server.pauses import summarize_pauses


class PauseFeedbackTests(unittest.TestCase):
    def test_internal_pause_ignores_silent_ends_and_keeps_context(self):
        speech = [(16_000, 64_000), (70_400, 128_000)]
        anchors = [(5, 2, Word("class", 3.48, 3.91)), (6, 3, Word("it", 4.43, 4.50))]

        report = summarize_pauses(speech, 160_000, anchors, "/api/attempts/example")

        self.assertEqual(report["speech_seconds"], 6.6)
        self.assertEqual(report["pauses"], [{
            "id": 1, "kind": "between_sentences", "start_seconds": 4.0, "end_seconds": 4.4,
            "duration_seconds": 0.4, "left_sentence_id": 2, "right_sentence_id": 3,
            "context": {"start_seconds": 3.65, "end_seconds": 4.75, "start_sample": 58_400, "end_sample": 76_000},
            "audio_url": "/api/attempts/example/pauses/1/audio",
        }])

    def test_preserves_the_pause_when_the_sentence_boundary_is_uncertain(self):
        speech = [(0, 9_600), (16_000, 17_600)]
        anchors = [(3, 2, Word("read", 0.24, 0.55)), (8, 4, Word("helps", 1.0, 1.09))]

        report = summarize_pauses(speech, 18_000, anchors, "/api/attempts/example")
        pause, = report["pauses"]

        self.assertEqual(pause["kind"], "unclassified")
        self.assertIsNone(pause["left_sentence_id"])
        self.assertIsNone(pause["right_sentence_id"])
        self.assertEqual(pause["context"], {"start_seconds": 0.25, "end_seconds": 1.125,
                                            "start_sample": 4_000, "end_sample": 18_000})

    def test_far_word_or_closer_unmatched_speech_does_not_label_a_sentence_boundary(self):
        speech = [(0, 48_000), (64_000, 72_000)]
        after = (1, 3, Word("it", 4.1, 4.3))
        far = (0, 2, Word("class", 0.3, 0.6))
        close = (0, 2, Word("class", 2.5, 2.8))
        filler = (None, None, Word("uh", 2.8, 2.98))
        for anchors in ([far, after], [close, filler, after]):
            with self.subTest(anchors=anchors):
                result = summarize_pauses(speech, 80_000, anchors, "/api/attempts/example")
                self.assertEqual(result["pauses"][0]["kind"], "unclassified")

    def test_context_expands_to_include_nearby_words_and_keeps_exact_samples(self):
        speech = [(17_408, 67_584), (73_728, 136_192)]
        anchors = [(5, 2, Word("class", 3.24, 3.70)), (6, 3, Word("it", 4.64, 4.74))]
        result = summarize_pauses(speech, 160_000, anchors, "/api/attempts/example")
        pause = result["pauses"][0]
        self.assertEqual(pause["kind"], "between_sentences")
        self.assertEqual(pause["context"]["start_sample"], 57_280)

        fractions = summarize_pauses([(0, 37_824), (44_224, 49_000)], 50_000, [], "/api/attempts/example")
        self.assertEqual(fractions["pauses"][0]["context"]["start_sample"], 32_224)

    def test_distinguishes_sentence_interiors_short_gaps_and_missing_speech(self):
        anchors = [(0, 2, Word("read", 0.2, 0.50)), (1, 2, Word("after", 1.01, 1.19))]
        report = summarize_pauses([(0, 9_600), (16_000, 19_200)], 20_000, anchors, "/api/attempts/example")
        self.assertEqual(report["pauses"][0]["kind"], "within_sentence")

        short_gap = summarize_pauses([(0, 9_600), (14_400, 19_200)], 20_000, [], "/api/attempts/example")
        self.assertEqual(short_gap["status"], "measured")
        self.assertEqual(short_gap["pauses"], [])

        missing_speech = summarize_pauses([], 20_000, [], "/api/attempts/example")
        self.assertEqual(missing_speech["status"], "no_reliable_speech")
        self.assertEqual(missing_speech["pauses"], [])
