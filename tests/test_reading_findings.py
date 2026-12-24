from io import BytesIO
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from test_article_api import SAMPLE, raw_request, request, running_server
from test_first_reading_api import post_recording, recording_fixture


def create_findings_test_app():
    from server.asr import Transcription, Word
    from server.parakeet import ParakeetAsr
    from server.main import app

    def transcribe(_engine, recording):
        with wave.open(str(recording)) as audio:
            seconds = audio.getnframes() // audio.getframerate()
        text = {
            8: SAMPLE.replace("notice", "count"),
            9: SAMPLE.replace("notice", "notice notice"),
            10: SAMPLE.replace("notice", "quickly notice"),
            11: SAMPLE.replace("aloud ", "").replace("notice", "count"),
            12: SAMPLE.replace("notice", "notice notice"),
            13: "We huh um there.",
            14: SAMPLE.replace(". It", ". Well it"),
            15: "We go go home.",
            16: "I usually read a lot after class. It helps me notice notice what I mean.",
            17: "I want water.",
            18: "I want I want to go.",
        }[seconds]
        tokens = text.lower().replace(".", "").split()
        words = [Word(token, position * 0.5, position * 0.5 + 0.4) for position, token in enumerate(tokens)]
        if seconds == 11:
            words[tokens.index("count")] = Word("count")
        if seconds == 12:
            words[10] = Word("notice", 4.8, 5.4)
        return Transcription(text, tuple(words), {"engine": "fixture"})

    ParakeetAsr.transcribe = transcribe
    return app


class ReadingFindingsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        local = Path(temporary.name)
        self.port = self.enterContext(running_server(local / "test.sqlite3", local_directory=local,
                                                      factory="test_reading_findings:create_findings_test_app"))

    def attempt(self, seconds, body=SAMPLE):
        status, article = request(self.port, "POST", "/api/articles", {"title": "Reading", "body": body})
        self.assertEqual(status, 201)
        status, report = post_recording(self.port, article, recording_fixture(seconds))
        self.assertEqual(status, 201)
        return article, report

    def test_substitution_repetition_and_addition_replay_their_spoken_evidence(self):
        cases = (
            (8, "suspected_substitution", "notice", "count", (46, 52), (4.5, 4.9)),
            (9, "suspected_repetition", "notice", "notice notice", (46, 52), (4.5, 5.4)),
            (10, "suspected_addition", None, "quickly", (46, 46), (4.5, 4.9)),
        )
        for seconds, kind, expected, spoken, offsets, bounds in cases:
            with self.subTest(kind=kind):
                article, report = self.attempt(seconds)
                self.assertEqual(len(report["findings"]), 1)
                finding = report["findings"][0]
                notice = next(part for part in article["segments"] if part["text"] == "notice")
                sentence = next(part for part in article["segments"] if part["text"].startswith("It helps"))
                self.assertEqual((finding["id"], finding["basis"]), (1, "asr_alignment"))
                self.assertEqual((finding["kind"], finding["expected"], finding["spoken"]), (kind, expected, spoken))
                self.assertEqual((finding["start_offset"], finding["end_offset"]), offsets)
                self.assertEqual(finding["word_id"], notice["id"] if expected else None)
                self.assertEqual(finding["sentence_id"], sentence["id"])
                context = finding["context"]
                self.assertEqual(context["text"], spoken)
                self.assertLessEqual(context["start_seconds"], bounds[0])
                self.assertGreaterEqual(context["end_seconds"], bounds[1])

                status, headers, clip = raw_request(self.port, "GET", finding["audio_url"])
                self.assertEqual((status, headers["Content-Type"]), (200, "audio/wav"))
                _, _, full = raw_request(self.port, "GET", report["audio_url"])
                with wave.open(BytesIO(full)) as original, wave.open(BytesIO(clip)) as replay:
                    rate = original.getframerate()
                    start = floor(context["start_seconds"] * rate)
                    end = ceil(context["end_seconds"] * rate)
                    original.setpos(start)
                    self.assertEqual(replay.getnframes(), end - start)
                    self.assertEqual(replay.readframes(end - start), original.readframes(end - start))

    def test_untimed_substitution_has_no_clip_and_keeps_existing_omission_id(self):
        _, report = self.attempt(11)
        self.assertEqual([(item["id"], item["kind"], item["expected"]) for item in report["findings"]],
                         [(1, "suspected_omission", "aloud"), (2, "suspected_substitution", "notice")])
        finding = report["findings"][1]
        self.assertEqual(finding["spoken"], "count")
        self.assertIsNone(finding["context"])
        self.assertIsNone(finding["audio_url"])
        self.assertEqual(raw_request(self.port, "GET", f"/api/attempts/{report['attempt_id']}/findings/2/audio")[0], 404)

    def test_ambiguous_placements_and_unusable_duplicate_times_are_not_reported(self):
        for seconds, body in ((12, SAMPLE), (13, "We are there."), (15, "We go go home.")):
            with self.subTest(seconds=seconds):
                _, report = self.attempt(seconds, body)
                self.assertEqual(report["findings"], [])

    def test_addition_between_sentences_does_not_assign_an_unrelated_word_or_sentence(self):
        _, report = self.attempt(14)
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual((finding["kind"], finding["spoken"]), ("suspected_addition", "well"))
        self.assertEqual((finding["start_offset"], finding["end_offset"]), (34, 34))
        self.assertIsNone(finding["word_id"])
        self.assertIsNone(finding["sentence_id"])

    def test_repetition_retains_both_copies_when_asr_also_misrecognizes_the_following_word(self):
        _, report = self.attempt(16)
        notice = [item for item in report["findings"] if "notice" in (item["expected"] or "", item.get("spoken", ""))
                  or item.get("spoken") == "notice notice"]
        self.assertEqual([(item["kind"], item["expected"], item["spoken"]) for item in notice],
                         [("suspected_repetition", "notice", "notice notice")])
        self.assertIsNotNone(notice[0]["audio_url"])

    def test_omission_requires_all_optimal_alignments_to_delete_the_same_original_word(self):
        _, report = self.attempt(17, "I want tea coffee.")
        self.assertEqual(report["transcript"], "I want water.")
        self.assertEqual(report["findings"], [])

    def test_exact_phrase_repetition_uses_the_original_span_and_replays_both_copies(self):
        _, report = self.attempt(18, "I want to go.")
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual((finding["kind"], finding["expected"], finding["spoken"]),
                         ("suspected_repetition", "I want", "i want i want"))
        self.assertEqual((finding["start_offset"], finding["end_offset"]), (0, 6))
        self.assertIsNone(finding["word_id"])
        self.assertEqual(finding["context"]["start_seconds"], 0.0)
        self.assertGreaterEqual(finding["context"]["end_seconds"], 1.9)
        self.assertEqual(raw_request(self.port, "GET", finding["audio_url"])[0], 200)

        _, accurate = self.attempt(18, "I want I want to go.")
        self.assertEqual(accurate["findings"], [])
