import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from server.progress import progress_series, recommended_practice
from server.storage import ArticleStore
from test_article_api import request, running_server
from test_reading_comparison import MODEL


class PracticeInsightTests(unittest.TestCase):
    def test_unresolved_insertion_points_link_to_the_smallest_relevant_segment(self):
        article = {"article_id": 2, "version_id": 5, "title": "Practice", "retry_segments": [
            {"id": 0, "start": 0, "end": 11, "text": "Read aloud."},
            {"id": 12, "start": 12, "end": 22, "text": "Try again."},
        ]}
        first = {"attempt_id": "old", "asr": MODEL, "assessment_version": 1, "findings_version": 2, "findings": [
            {"kind": "suspected_addition", "start_offset": 11, "end_offset": 11, "spoken": "very"},
        ]}
        result = recommended_practice(article, first, [])
        self.assertEqual(result[0]["segment_id"], 0)
        self.assertEqual(result[0]["attempt_id"], "old")
        self.assertEqual(result[0]["issues"][0]["spoken"], "very")
        resolved = {"retry_segment_id": 0, "asr": MODEL, "assessment_version": 1, "findings_version": 2,
                    "findings": [], "recognized_words": [{"text": "read"}]}
        self.assertEqual(recommended_practice(article, first, [resolved]), [])
        self.assertEqual(len(recommended_practice(article, first, [dict(resolved, findings_version=1)])), 1)

    def test_trend_excludes_incompatible_and_unmeasured_points(self):
        report = {"attempt_id": "new", "version_id": 2, "assessment_version": 1, "scope": "article",
                  "mode": "independent", "asr": MODEL, "created_at": "2026-12-07T12:00:00Z",
                  "duration_seconds": 10, "recognized_words": [{}] * 5, "findings": [], "findings_version": 2,
                  "pause_analysis": {"status": "measured", "basis": "silero_vad_v6", "minimum_seconds": 0.35,
                                     "pauses": [{"duration_seconds": .41}]}}
        old = dict(report, attempt_id="old", created_at="2026-12-06T12:00:00Z", findings_version=1,
                   pause_analysis={"status": "unavailable"})
        result = progress_series([report, dict(old, assessment_version=0), old], {})
        self.assertEqual(result["excluded"], 1)
        self.assertEqual([point["attempt_id"] for point in result["points"]], ["old", "new"])
        self.assertEqual(result["points"][1]["recognized_wpm"], 30)
        self.assertEqual(result["points"][1]["pause_seconds"], .41)
        self.assertIsNone(result["points"][0]["pause_seconds"])
        self.assertIsNone(result["points"][0]["issue_count"])
        self.assertEqual(result["points"][0]["omission_count"], 0)
        self.assertEqual(result["points"][1]["issue_count"], 0)

        scored = progress_series([report, old], {
            "new": {"scores": {"calibration_id": "current", "pronunciation_accuracy": 81, "dimensions": {"vowels": 85}}},
            "old": {"scores": {"calibration_id": "previous", "pronunciation_accuracy": 74}},
        })["points"]
        self.assertIsNone(scored[0]["pronunciation_accuracy"])
        self.assertEqual(scored[1]["pronunciation_accuracy"], 81)
        self.assertEqual(scored[1]["vowels"], 85)

        changed_model = dict(report, attempt_id="newer-model", asr=dict(MODEL, threads=MODEL["threads"] + 1))
        split = progress_series([changed_model, report, old], {})
        self.assertEqual([point["attempt_id"] for point in split["points"]], ["old", "new"])


class ArticleTrashTests(unittest.TestCase):
    def test_delete_and_restore_preserve_existing_readings_after_restart(self):
        with TemporaryDirectory() as temp:
            db = Path(temp) / "practice.sqlite3"
            store = ArticleStore(db)
            article = store.create("Reading practice", "Read aloud. Try again.")
            id = article["article_id"]
            version = article["version_id"]
            endpoint = f"/api/articles/{id}"
            store.save_attempt("old", version, json.dumps({"attempt_id": "old", "article_id": id,
                                                          "version_id": version, "scope": "article"}))
            with running_server(db) as port:
                self.assertEqual(request(port, "DELETE", endpoint), (200, {"article_id": id, "deleted": True}))
                self.assertEqual(request(port, "GET", "/api/articles"), (200, []))
                status, archived = request(port, "GET", "/api/articles?deleted=true")
                self.assertEqual(status, 200)
                self.assertEqual(archived[0]["article_id"], id)
                self.assertTrue(archived[0]["deleted"])
                self.assertEqual(request(port, "POST", endpoint + "/versions",
                                         {"title": "Change", "body": "Changed."})[0], 409)
            with running_server(db) as port:
                self.assertTrue(request(port, "GET", endpoint)[1]["deleted"])
                self.assertEqual(request(port, "GET", "/api/attempts/old")[0], 200)
                self.assertEqual(request(port, "POST", endpoint + "/restore"), (200, {"article_id": id, "deleted": False}))
                self.assertEqual(request(port, "GET", endpoint)[1], article)
                self.assertEqual(request(port, "GET", endpoint + "/history")[1]["attempts"][0]["attempt_id"], "old")
