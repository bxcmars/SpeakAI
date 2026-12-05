import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from server.storage import ArticleStore
from test_article_api import SAMPLE, request, running_server


MODEL = {
    "engine": "faster-whisper", "version": "1.2.1", "model": "base.en", "device": "cpu", "language": "en",
    "word_timing": "faster_whisper_word_timestamps", "weights_sha256": "a" * 64,
    "beam_size": 5, "threads": 4, "compute_type": "float32", "ctranslate2": "4.9.1",
    "assets_sha256": {"model.bin": "a" * 64, "config.json": "b" * 64,
                      "tokenizer.json": "c" * 64, "vocabulary.txt": "d" * 64},
}


def finding(expected, word_id, offset, audio_url=None):
    return {"kind": "suspected_omission", "expected": expected, "word_id": word_id,
            "start_offset": offset, "end_offset": offset + len(expected), "audio_url": audio_url}


class ReadingComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.local = Path(temporary.name)
        self.database = self.local / "comparison.sqlite3"
        self.store = ArticleStore(self.database)
        self.article = self.store.create("Reading", SAMPLE)
        self.url = f"/api/articles/{self.article['article_id']}/history/compare"

    def save(self, attempt_id, *, article=None, parent=None, **changes):
        article = article or self.article
        fields = {"attempt_id": attempt_id, "article_id": article["article_id"], "version_id": article["version_id"],
                  "scope": "article", "mode": "independent", "asr": MODEL, "assessment_version": 1,
                  "created_at": "2026-12-05T08:00:00+00:00", "duration_seconds": 6.0,
                  "recognized_words": [{"text": "read"}, {"text": "after"}, {"text": "class"}],
                  "findings": [], "audio_url": f"/api/attempts/{attempt_id}/audio"}
        fields.update(changes)
        self.store.save_attempt(attempt_id, article["version_id"], json.dumps(fields), first_attempt_id=parent)

    def compare(self, port, baseline, candidate):
        return request(port, "GET", f"{self.url}?baseline_id={baseline}&candidate_id={candidate}")

    def test_compares_estimates_and_omissions_by_original_position(self):
        self.save("baseline", findings=[finding("read", 4, 10, "/api/attempts/baseline/findings/1/audio"),
                                        finding("it", 8, 36), finding("it", 11, 48),
                                        {"kind": "substitution"}])
        self.save("candidate", duration_seconds=4.0, recognized_words=[{"text": "read"}, {"text": "after"}],
                  findings=[finding("it", 11, 48), finding("it", 15, 62, "/api/attempts/candidate/findings/2/audio")],
                  word_timings=[{"word_id": 4, "start_offset": 10, "end_offset": 14,
                                 "audio_url": "/api/attempts/candidate/words/4/audio"},
                                {"word_id": 8, "start_offset": 35, "end_offset": 37,
                                 "audio_url": "/api/attempts/candidate/words/8/audio"}])
        with running_server(self.database, local_directory=self.local) as port:
            status, comparison = self.compare(port, "baseline", "candidate")
        self.assertEqual(status, 200)
        self.assertTrue(comparison["comparable"])
        self.assertEqual(comparison["baseline"]["duration_seconds"], 6.0)
        self.assertEqual(comparison["candidate"]["recognized_words"], 2)
        self.assertEqual(comparison["baseline"]["recognized_wpm"], 30.0)
        self.assertEqual(comparison["candidate"]["recognized_wpm"], 30.0)
        self.assertEqual(comparison["baseline"]["omission_count"], 3)
        self.assertEqual(comparison["candidate"]["omission_count"], 2)
        self.assertEqual([(item["expected"], item["start_offset"], item["status"]) for item in comparison["omissions"]],
                         [("read", 10, "baseline_only"), ("it", 36, "baseline_only"),
                          ("it", 48, "both"), ("it", 62, "candidate_only")])
        self.assertEqual(comparison["omissions"][0]["baseline_audio_url"], "/api/attempts/baseline/findings/1/audio")
        self.assertEqual(comparison["omissions"][0]["candidate_audio_url"], "/api/attempts/candidate/words/4/audio")
        self.assertIsNone(comparison["omissions"][1]["candidate_audio_url"])
        self.assertEqual(comparison["omissions"][-1]["candidate_audio_url"], "/api/attempts/candidate/findings/2/audio")

    def test_explains_when_saved_recordings_use_different_inputs_or_models(self):
        self.save("baseline")
        revision = self.store.add_version(self.article["article_id"], "Later", SAMPLE.replace("class", "school"))
        other = self.store.create("Other", SAMPLE)
        self.save("other", article=other)
        self.save("different-text", article=revision)
        self.save("different-model", asr={**MODEL, "weights_sha256": "b" * 64,
                                        "assets_sha256": {**MODEL["assets_sha256"], "model.bin": "b" * 64}})
        self.save("different-settings", asr={**MODEL, "beam_size": 3})
        self.save("unknown-model", asr={"engine": "faster-whisper"})
        self.save("different-assessment", assessment_version=2)
        self.save("retry", scope="sentence", parent="baseline")
        with running_server(self.database, local_directory=self.local) as port:
            self.assertEqual(self.compare(port, "baseline", "other")[0], 404)
            self.assertEqual(self.compare(port, "baseline", "baseline")[0], 422)
            for attempt, reason in [("different-text", "version"), ("different-model", "model"),
                                    ("different-settings", "model"), ("unknown-model", "model_unknown"),
                                    ("different-assessment", "assessment"), ("retry", "scope")]:
                with self.subTest(attempt=attempt):
                    self.assertEqual(self.compare(port, "baseline", attempt),
                                     (200, {"comparable": False, "reason": reason}))

    def test_identical_legacy_profiles_cannot_establish_comparability(self):
        legacy = {key: MODEL[key] for key in ("engine", "version", "model", "weights_sha256", "beam_size")}
        self.save("first-old", asr=legacy)
        self.save("second-old", asr=legacy)
        with running_server(self.database, local_directory=self.local) as port:
            self.assertEqual(self.compare(port, "first-old", "second-old"),
                             (200, {"comparable": False, "reason": "model_unknown"}))

    def test_whisper_cpp_requires_the_same_recorded_runtime(self):
        cpp = {key: MODEL[key] for key in ("model", "device", "language", "weights_sha256", "beam_size", "threads")}
        cpp.update(engine="whisper.cpp", version="1.9.6", word_timing="whisper_cpp_experimental_word_split",
                   cli_sha256="f" * 64, runtime_sha256={"whisper.dll": "a" * 64})
        self.save("cpp-first", asr=cpp)
        self.save("cpp-second", asr=cpp)
        self.save("cpp-changed", asr={**cpp, "runtime_sha256": {"whisper.dll": "b" * 64}})
        with running_server(self.database, local_directory=self.local) as port:
            status, comparison = self.compare(port, "cpp-first", "cpp-second")
            self.assertEqual(status, 200)
            self.assertTrue(comparison["comparable"])
            self.assertEqual(self.compare(port, "cpp-first", "cpp-changed"),
                             (200, {"comparable": False, "reason": "model"}))

    def test_preserves_missing_legacy_metrics_as_unknown(self):
        self.save("baseline", duration_seconds=None, recognized_words=None, findings=None)
        self.save("candidate")
        with running_server(self.database, local_directory=self.local) as port:
            status, comparison = self.compare(port, "baseline", "candidate")
        self.assertEqual(status, 200)
        self.assertTrue(comparison["comparable"])
        self.assertIsNone(comparison["baseline"]["recognized_wpm"])
        self.assertIsNone(comparison["baseline"]["omission_count"])
        self.assertIsNone(comparison["omissions"])
