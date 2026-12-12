import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from server.asr import RATE, TOKEN
from server.pronunciada_shadow import assess, evaluate, plan_probes


def _report(words, text, *, findings=None):
    timings = []
    cursor = 0
    for index, word in enumerate(words):
        offset = text.index(word, cursor)
        cursor = offset + len(word)
        timings.append({"start_offset": offset, "end_offset": cursor,
                        "start_seconds": index * .45 + .2, "end_seconds": index * .45 + .55})
    spoken = [{"text": word, "start": item["start_seconds"], "end": item["end_seconds"]}
              for word, item in zip(words, timings, strict=True)]
    return {"scope": "article", "duration_seconds": 6, "recognized_words": spoken,
            "word_timings": timings, "findings": findings or [],
            "pause_analysis": {"status": "measured", "speech_seconds": 2.6, "pauses": []}}


def _native(words, *, offset=.2):
    native_words = []
    for index, word in enumerate(words):
        start = index * .45 + offset
        native_words.append({"text": word, "score": .82, "start": start, "end": start + .3, "phones": [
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

    def test_long_article_fragments_preserve_clear_words_around_an_insertion(self):
        words = "we can read this small page again today".split()
        text = " ".join(words) + "."
        report = _report(words, text, findings=[{"kind": "suspected_addition", "start_offset": text.index("this")}])
        report["duration_seconds"] = 60
        report["recognized_words"].insert(3, {"text": "extra", "start": 1.46, "end": 1.54})
        probes = plan_probes(report, text)
        self.assertEqual([probe["text"] for probe in probes], ["we can read", "this small page again today"])
        self.assertLessEqual(probes[0]["end_sample"] / RATE, 1.46)
        self.assertGreaterEqual(probes[1]["start_sample"] / RATE, 1.54)
        self.assertEqual([assess(probe, report, _native(TOKEN.findall(probe["text"]), offset=.1), {"rms_dbfs": -24})["status"]
                          for probe in probes], ["eligible", "eligible"])

    def test_article_coverage_weights_only_eligible_windows(self):
        words = "we can read this small page again today quietly now".split()
        text = " ".join(words) + "."
        report = _report(words, text, findings=[{"kind": "suspected_substitution", "start_offset": text.index("this"),
                                                "end_offset": text.index("this") + len("this")}])
        report["duration_seconds"] = 60
        report["word_timings"].pop(3)
        report["recognized_words"][3]["text"] = "our"
        provider = Mock()
        first, second = _native(words[:3]), _native(words[4:])
        first["scores"]["accuracy"] = .6
        second["scores"]["accuracy"] = .9
        for native in (first, second):
            for word in native["words"]:
                word["score"] = native["scores"]["accuracy"]
        provider.score.return_value = {"model_load_seconds": 1, "probes": [
            {"raw": first, "audio": {"rms_dbfs": -26}}, {"raw": second, "audio": {"rms_dbfs": -26}}]}
        receipt = evaluate(provider, Path("unused.wav"), text, report)
        article = receipt["article"]
        self.assertEqual(receipt["scoring"]["scores"], {})
        self.assertEqual((article["scored_windows"], article["target_windows"]), (2, 3))
        self.assertEqual((article["covered_words"], article["target_words"], article["coverage_ratio"]), (9, 10, .9))
        self.assertEqual(article["reference_candidates"], {"pronunciation_accuracy": 80.0})
        self.assertEqual([(window["status"], window["covered_words"], window["valid_phones"])
                          for window in article["windows"]], [("scored", 3, 9), ("unavailable", 0, 0), ("scored", 6, 18)])

    def test_article_summary_does_not_count_an_overlapping_whole_probe(self):
        words = "we can read this page again".split()
        text = "we can read. this page again."
        report = _report(words, text)
        provider = Mock()
        whole, first, second = _native(words), _native(words[:3], offset=.1), _native(words[3:], offset=.1)
        whole["scores"]["accuracy"] = .35
        provider.score.return_value = {"model_load_seconds": 1, "probes": [
            {"raw": native, "audio": {"rms_dbfs": -24}} for native in (whole, first, second)]}
        receipt = evaluate(provider, Path("unused.wav"), text, report)
        article = receipt["article"]
        self.assertEqual(receipt["scoring"]["scores"]["pronunciation_accuracy"], 35)
        self.assertEqual((article["target_windows"], article["scored_windows"]), (2, 2))
        self.assertEqual((article["covered_words"], article["target_words"], article["coverage_ratio"]), (6, 6, 1))
        self.assertEqual(article["reference_candidates"], {"pronunciation_accuracy": 82})

    def test_sentence_retry_keeps_whole_content_gate(self):
        text = self.text
        report = self.report | {"scope": "sentence", "start_offset": 0, "end_offset": len(text)}
        report["recognized_words"][2]["text"] = "write"
        report["word_timings"].pop(2)
        probes = plan_probes(report, text)
        self.assertEqual([probe["strategy"] for probe in probes], ["whole"])
        result = assess(probes[0], report, _native(self.words), {"rms_dbfs": -24})
        self.assertIn("content_alignment_ambiguous", result["issues"])
        self.assertEqual(result["scores"], {})

    def test_unsupported_word_contributes_neither_coverage_nor_grade(self):
        report = self.report | {"duration_seconds": 60}
        for changes in ({"omitted": True}, {"phones": []}, {"score": None}):
            native = _native(self.words, offset=.1)
            native["words"][2].update({"score": 0} | changes)
            provider = Mock()
            provider.score.return_value = {"model_load_seconds": 1, "probes": [
                {"raw": native, "audio": {"rms_dbfs": -28}}]}
            summary = evaluate(provider, Path("unused"), self.text, report)["article"]
            self.assertEqual(summary["covered_words"], 5)
            self.assertEqual(summary["windows"][0]["covered_indices"], [0, 1, 3, 4, 5])
            self.assertEqual(summary["reference_candidates"]["pronunciation_accuracy"], 82)

    def test_short_edge_join_never_crosses_an_unstable_token_or_unaligned_audio(self):
        text = "we can read clearly. this page is new today."
        words = TOKEN.findall(text)
        report = _report(words, text) | {"duration_seconds": 60}
        report["word_timings"].pop(5)
        report["recognized_words"][5]["text"] = "book"
        probes = plan_probes(report, text)
        self.assertEqual([p["text"] for p in probes], ["we can read clearly. this", "is new today"])
        report["recognized_words"].insert(4, {"text": "extra", "start": 1.91, "end": 1.99})
        self.assertEqual([p["text"] for p in plan_probes(report, text)], ["we can read clearly.", "is new today"])

    def test_missing_audio_level_is_not_sufficient_evidence(self):
        self.assertIn("low_recording_level", self.check(amplitude=None)["issues"])

    def test_wrong_long_reference_does_not_score_a_coincidental_fragment(self):
        words = "we can read this small page again today quietly at home with someone new".split()
        text = " ".join(words) + "."
        report = _report(words[:3], text)
        report["duration_seconds"] = 60
        provider = Mock()
        receipt = evaluate(provider, Path("unused.wav"), text, report)
        provider.score.assert_not_called()
        self.assertEqual(receipt["article"]["coverage_ratio"], 0)
        self.assertEqual(receipt["article"]["reference_candidates"], {})
        self.assertEqual(receipt["article"]["windows"][0]["issues"], ["reference_mismatch"])

    def test_budget_covers_both_ends_and_all_spans_count_toward_targets(self):
        words = [f"word{i:03d}" for i in range(120)]
        text = " ".join(" ".join(words[start:start + 3]) + "." for start in range(0, len(words), 3))
        report = _report(words, text)
        report["duration_seconds"] = 60
        provider = Mock()
        provider.score.side_effect = lambda _path, probes: {"model_load_seconds": 1, "probes": [
            {"error": "test"} for _ in probes]}
        receipt = evaluate(provider, Path("unused.wav"), text, report)
        probes = [row["probe"] for row in receipt["probes"]]
        self.assertEqual(len(probes), 30)
        self.assertEqual((probes[0]["start_offset"], probes[-1]["end_offset"]), (0, len(text)))
        self.assertTrue(all(probe["end_sample"] - probe["start_sample"] <= 18 * RATE for probe in probes))
        self.assertTrue(all(a["end_sample"] <= b["start_sample"] for a, b in zip(probes, probes[1:])))
        article = receipt["article"]
        self.assertEqual((article["target_windows"], article["scored_windows"], article["coverage_ratio"]), (40, 0, 0))
        self.assertEqual(sum(window["issues"] == ["window_budget"] for window in article["windows"]), 10)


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
