import array
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from experiments.pronunciation import pronunciada_robustness as robustness


class RobustnessCasesTests(unittest.TestCase):
    def setUp(self):
        self.words = []
        for index, word in enumerate(robustness.TOKEN.findall(robustness.PROMPT)):
            self.words.append({"text": word, "start": .2 + index * .4, "end": .5 + index * .4})
        self.samples = array.array("h", ((index % 700) - 350 for index in range(robustness.RATE * 7)))

    def test_constructed_edits_preserve_regions_and_add_no_ratings(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            result = robustness.build_cases(self.samples.tobytes(), self.words, directory)
            result = {row["id"]: row for row in result}
            expected = {"intact", "omit_word", "repeat_word", "insert_word", "replace_word",
                        "wrong_reference", "skip_sentence", "partial_content", "extended_pause",
                        "background_noise", "silence", "low_volume", "truncated", "very_short", "invalid_format"}
            self.assertEqual(set(result), expected)
            self.assertEqual(result["omit_word"]["expected"]["text"], "notice")
            self.assertEqual(result["replace_word"]["expected"]["spoken"], "class")
            self.assertEqual(result["repeat_word"]["expected"]["event"], "suspected_repetition")
            self.assertEqual(result["omit_word"]["expected"]["source_region_seconds"],
                             result["repeat_word"]["expected"]["source_region_seconds"])
            self.assertNotEqual(result["wrong_reference"]["reference"], robustness.PROMPT)
            self.assertEqual(result["intact"]["sha256"], result["wrong_reference"]["sha256"])
            self.assertEqual(result["extended_pause"]["seconds"], 9.5)
            for row in result.values():
                self.assertNotIn("ratings", row)
                self.assertTrue((directory / row["wav"]).is_file())
            with wave.open(str(directory / result["silence"]["wav"])) as source:
                self.assertEqual(set(source.readframes(source.getnframes())), {0})

    def test_seeded_noise_is_deterministic_and_source_audio_unchanged(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            first = directory / "first"
            second = directory / "second"
            one = {row["id"]: row for row in robustness.build_cases(self.samples.tobytes(), self.words, first)}
            two = {row["id"]: row for row in robustness.build_cases(self.samples.tobytes(), self.words, second)}
            self.assertEqual(one["background_noise"]["sha256"], two["background_noise"]["sha256"])
            self.assertNotEqual(one["background_noise"]["sha256"], one["intact"]["sha256"])
            with wave.open(str(first / one["intact"]["wav"])) as source:
                self.assertEqual(source.readframes(source.getnframes()), self.samples.tobytes())

    def test_audio_upload_requires_local_service(self):
        for value in ("https://127.0.0.1:8765", "http://example.com", "http://127.0.0.1:8123/api"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                robustness._service(value)
        self.assertEqual(robustness._service("http://127.0.0.1:8123"), ("127.0.0.1", 8123))

    def test_scoring_abstention_requires_matching_reason_and_no_candidate_grade(self):
        expected = {"action": "withhold", "reasons": ["reference_mismatch"]}
        receipt = {"status": "complete", "scoring": {"status": "withheld", "issues": ["reference_mismatch"], "scores": {}}}
        checks, _ = robustness.assess(expected, 200, {}, receipt)
        self.assertTrue(all(checks.values()))
        receipt["scoring"]["scores"]["accuracy"] = 80
        checks, _ = robustness.assess(expected, 200, {}, receipt)
        self.assertFalse(checks["withheld"])

    def test_silence_succeeds_when_intake_rejects_or_shadow_abstains(self):
        expected = {"action": "silence", "reasons": ["no_reliable_speech"]}
        checks, _ = robustness.assess(expected, 422, {"detail": "录音没有声音，请检查麦克风后重录。"}, {})
        self.assertTrue(all(checks.values()))
        checks, _ = robustness.assess(expected, 422, {"detail": "文件太大。"}, {})
        self.assertFalse(checks["silence_rejected"])
        receipt = {"status": "complete", "scoring": {"status": "withheld", "issues": ["no_reliable_speech"]}}
        checks, _ = robustness.assess(expected, 201, {}, receipt)
        self.assertTrue(all(checks.values()))

    def test_mistargeted_repetition_does_not_count_as_located(self):
        expected = {"action": "localize", "event": "suspected_repetition", "spoken": "notice notice",
                    "reference_offsets": [4, 10], "output_region_seconds": [2.3, 2.6]}
        receipt = {"status": "complete"}
        mismatch = {"kind": "suspected_repetition", "spoken": "notice notice", "start_offset": 5, "end_offset": 11,
                    "context": {"start_seconds": 2.2, "end_seconds": 2.9}, "audio_url": "/api/attempts/test/findings/1/audio"}
        checks, _ = robustness.assess(expected, 200, {"findings": [mismatch]}, receipt)
        self.assertFalse(checks["event_localized"])
        correct = mismatch | {"start_offset": 4, "end_offset": 10}
        checks, _ = robustness.assess(expected, 200, {"findings": [correct]}, receipt)
        self.assertTrue(checks["event_localized"])
        self.assertTrue(checks["original_audio_window"])
