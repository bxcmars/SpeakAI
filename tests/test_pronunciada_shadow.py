import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from server.pronunciada_shadow import assess, plan_probes


def _report(words, text, *, findings=None):
    timings = []
    cursor = 0
    for index, word in enumerate(words):
        offset = text.index(word, cursor)
        cursor = offset + len(word)
        timings.append({"start_offset": offset, "end_offset": cursor,
                        "start_seconds": index * .45 + .2, "end_seconds": index * .45 + .55})
    return {"scope": "article", "duration_seconds": 6, "recognized_words": [{"text": word} for word in words],
            "word_timings": timings, "findings": findings or [],
            "pause_analysis": {"status": "measured", "speech_seconds": 2.6, "pauses": []}}


def _native(words):
    native_words = []
    for index, word in enumerate(words):
        start = index * .45 + .2
        native_words.append({"text": word, "start": start, "end": start + .3, "phones": [
            {"ipa": ipa, "start": start + j * .06, "end": start + (j + 1) * .06, "score": .9, "n_frames": 2}
            for j, ipa in enumerate(("s", "ə", "n"))]})
    return {"scores": {"accuracy": .82, "total": .8}, "completeness": 1, "audio": {}, "words": native_words}


class ShadowAssessmentTests(unittest.TestCase):
    def setUp(self):
        self.words = "we can read this page again".split()
        self.text = "we can read this page again."
        self.report = _report(self.words, self.text)

    def check(self, report=None, native=None, amplitude=-24):
        probe = plan_probes(report or self.report, self.text)[0]
        result = _native(self.words) if native is None else native
        return assess(probe, report or self.report, result, {"rms_dbfs": amplitude})

    def test_good_evidence_preserves_candidate_scale(self):
        result = self.check()
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["scores"]["pronunciation_accuracy"], 82)

    def test_full_prompt_mismatch_withholds_native_grade(self):
        report = _report([], self.text)
        report["recognized_words"] = [{"text": "elephant"}, {"text": "dances"}]
        result = self.check(report=report)
        self.assertIn("reference_mismatch", result["issues"])
        self.assertEqual(result["scores"], {})

    def test_addition_withholds_broad_score_without_regrading_audio(self):
        report = _report(self.words, self.text, findings=[{"kind": "suspected_insertion", "start_offset": 4}])
        result = self.check(report=report)
        self.assertIn("content_difference_detected", result["issues"])
        self.assertEqual(result["scores"], {})

    def test_ambiguous_word_order_withholds_even_without_asr_findings(self):
        self.report["recognized_words"][1:3] = reversed(self.report["recognized_words"][1:3])
        result = self.check()
        self.assertIn("content_alignment_ambiguous", result["issues"])
        self.assertEqual(result["scores"], {})

    def test_zero_length_phones_and_quiet_audio_cannot_qualify(self):
        native = _native(self.words)
        for word in native["words"]:
            for phone in word["phones"]:
                phone["end"] = phone["start"]
        result = self.check(native=native, amplitude=-60)
        self.assertIn("insufficient_phone_evidence", result["issues"])
        self.assertIn("low_recording_level", result["issues"])

    def test_long_article_probes_keep_offsets_and_skip_missing_sentence(self):
        text = self.text + " birds return in the spring."
        report = _report(self.words, text)
        report["duration_seconds"] = 70
        probes = plan_probes(report, text)
        self.assertEqual([item["text"] for item in probes], [self.text])
        self.assertEqual(probes[0]["start_offset"], 0)
        self.assertLess(probes[0]["end_sample"] / 16000, 70)

    def test_long_unpunctuated_sentence_is_split_without_overlapping_audio(self):
        words = [f"word{i:02d}" for i in range(55)]
        text = " ".join(words) + "."
        report = _report(words, text)
        report["duration_seconds"] = 55
        probes = plan_probes(report, text)
        self.assertEqual([item["strategy"] for item in probes], ["sentence_window", "sentence_window"])
        self.assertEqual(sum(len(item["text"].split()) for item in probes), len(words))
        self.assertLessEqual(probes[0]["end_sample"], probes[1]["start_sample"])


class ShadowLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_reopening_the_app_recreates_the_closed_queue(self):
        from server.main import create_app

        with TemporaryDirectory() as folder, patch.dict(os.environ, {"SPEAKAI_PRONUNCIADA_SHADOW": "1"}):
            local = Path(folder)
            app = create_app(local / "test.sqlite3", local_directory=local)
            async with app.router.lifespan_context(app):
                first = app.state.shadow
            async with app.router.lifespan_context(app):
                self.assertIsNot(app.state.shadow, first)
                self.assertEqual(app.state.shadow._runner.submit(lambda: 7).result(), 7)
