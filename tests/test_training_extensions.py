import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from server.progress import progress_series, recommended_practice
from server.pronunciation_calibration import fit_calibration
from server.storage import ArticleStore
from test_article_api import request, running_server
from test_reading_comparison import MODEL


class HistoryClearTests(unittest.TestCase):
    def test_purge_only_confirmed_trash_preserves_history(self):
        with TemporaryDirectory() as folder:
            store = ArticleStore(Path(folder) / "test.sqlite3")
            a, b, c = [store.create(title, "Read aloud.") for title in "ABC"]
            store.save_attempt("first", a["version_id"], "{}")
            x, y, z = [item["article_id"] for item in (a, b, c)]
            store.set_deleted(x, True)
            store.set_deleted(y, True)
            self.assertFalse(store.purge_articles([z]))
            self.assertFalse(store.purge_articles([x], all_deleted=True))
            self.assertTrue(store.purge_articles([x]))
            self.assertFalse(store.set_deleted(x, False))
            self.assertTrue(store.get(x)["purged"])
            self.assertTrue(store.purge_articles([y], all_deleted=True))
            self.assertIsNone(store.get(y))
            self.assertEqual(store.list_articles(True), [])
            self.assertEqual(len(store.list_articles(True, include_history=True)), 1)
            self.assertEqual(len(store.learning_activity()), 1)
            self.assertEqual(store.get(z), c)
            store.clear_history(["first"])
            self.assertIsNone(store.get(x))


    def test_clear_snapshots_history_and_keeps_articles(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            store = ArticleStore(path)
            article = store.create("Sample", "Read aloud.")
            store.favorites(update=(article["article_id"], True))
            store.save_attempt("first", article["version_id"], "{}")
            store.save_attempt("retry", article["version_id"], "{}", first_attempt_id="first")
            ids = ["first", "retry"]
            self.assertIsNone(store.clear_history(["first"]))
            self.assertEqual(len(store.learning_activity()), 2)
            name = store.clear_history(ids)
            self.assertEqual(store.learning_activity(), [])
            self.assertEqual(store.favorites(), [article["article_id"]])
            self.assertEqual(store.get(article["article_id"]), article)
            backup = ArticleStore(path.parent / "backups" / name)
            self.assertEqual(len(backup.learning_activity()), 2)
            self.assertEqual(backup.list_retries("first"), [backup.get_attempt("retry")])

    def test_delete_one_requires_exact_retry_set_and_preserves_other_attempts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "test.sqlite3"
            store = ArticleStore(path)
            article = store.create("Sample", "Read aloud.")
            for name, parent in [("first", None), ("other", None), ("r1", "first"), ("r2", "first")]:
                store.save_attempt(name, article["version_id"], "{}", first_attempt_id=parent)
                store.save_pronunciation(name, "{}")
            with running_server(path, local_directory=root) as port:
                def remove(name, retries):
                    return request(port, "DELETE", "/api/attempts/" + name, json.dumps(retries), "application/json")
                self.assertEqual(remove("first", ["r1"])[0], 409)
                self.assertEqual(remove("r1", ["other"])[0], 409)
                self.assertEqual(len(store.learning_activity()), 4)
                status, result = remove("r1", [])
                self.assertEqual(status, 200, result)
                snapshot = ArticleStore(root / "backups" / result["backup"])
                self.assertEqual(len(snapshot.list_retries("first")), 2)
                self.assertEqual(len(store.list_retries("first")), 1)
                self.assertIsNone(store.get_pronunciation("r1"))
                self.assertEqual(remove("first", ["r2"])[0], 200)
                self.assertEqual(remove("first", [])[0], 409)
                self.assertIsNone(store.get_attempt("r2"))
                self.assertEqual(store.get_attempt("other"), "{}")
                self.assertEqual(store.get_pronunciation("other"), "{}")
                self.assertEqual(store.get(article["article_id"]), article)

    def test_backup_failure_retains_history(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            store = ArticleStore(path)
            article = store.create("Sample", "Read aloud.")
            store.save_attempt("first", article["version_id"], "{}")
            (path.parent / "backups").touch()
            with self.assertRaises(OSError):
                store.clear_history(["first"])
            self.assertEqual(store.get_attempt("first"), "{}")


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

    def test_review_is_practice_only_until_confirmed_at_same_position(self):
        article = {"article_id": 2, "version_id": 5, "title": "Test",
                   "retry_segments": [{"id": 0, "start": 0, "end": 13, "text": "Fresh fruit."}]}
        item = {"kind": "alignment_review", "start_offset": 0, "end_offset": 5,
                "word_id": 5, "expected": "Fresh", "audio_url": "/first.wav"}
        first = {"attempt_id": "first", "asr": MODEL, "assessment_version": 1, "findings": [item]}
        retry = dict(first, first_attempt_id="first", retry_segment_id=0, attempt_id="retry",
                     findings=[], recognized_words=[{"text": "fresh"}])
        self.assertEqual(recommended_practice(article, first, [retry])[0]["issues"][0]["kind"], "alignment_review")
        match = dict(item, retry_status="matched")
        self.assertTrue(recommended_practice(article, first, [dict(retry, comparison=[dict(match, word_id=6)])]))
        self.assertFalse(recommended_practice(article, first, [dict(retry, comparison=[match])]))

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

        basis = {"source": "independent_human_ratings"}
        scores = {"scope": "article", "calibration_id": "current", "pronunciation_accuracy": 81,
                  "dimensions": {"vowels": 85, "consonants": 92}, "overall": 90,
                  "basis": {"pronunciation_accuracy": basis, "vowels": basis, "overall": {"source": "reference"}}}
        formal = {"score_scope": "article", "score_status": "validated", "scores": scores}
        scored = progress_series([report, old], {
            "new": formal, "old": formal | {"scores": scores | {"calibration_id": "previous"}},
        })["points"]
        self.assertIsNone(scored[0]["pronunciation_accuracy"])
        self.assertEqual(scored[1]["pronunciation_accuracy"], 81)
        self.assertEqual(scored[1]["vowels"], 85)
        self.assertIsNone(scored[1]["overall"])
        self.assertIsNone(scored[1]["consonants"])
        for changed in ({"score_status": "reference"}, {"score_scope": "short_sentence"},
                        {"score_axis_reasons": {"pronunciation_accuracy": "invalid"}}):
            preview = progress_series([report], {"new": formal | changed})["points"][0]
            self.assertIsNone(preview["pronunciation_accuracy"])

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


class PronunciationCacheTests(unittest.TestCase):
    def test_saved_score_is_removed_if_the_current_scope_calibration_is_removed(self):
        with TemporaryDirectory() as temp:
            local = Path(temp)
            db = local / "practice.sqlite3"
            store = ArticleStore(db)
            article = store.create("Practice", "We read these short sentences aloud.")
            report = {"attempt_id": "retry", "article_id": article["article_id"],
                      "version_id": article["version_id"], "scope": "sentence"}
            store.save_attempt("retry", article["version_id"], json.dumps(report))
            pipeline = "a" * 64
            cached = {"status": "evidence", "score_status": "validated", "scores": {"scope": "short_sentence"},
                      "score_scope": "short_sentence", "calibration_pipeline": pipeline,
                      "calibration_features": {"phone_agreement": .6}, "phones": [{"id": 1}]}
            store.save_pronunciation("retry", json.dumps(cached))
            rows = []
            for speaker in range(12):
                for agreement in (.25, .35, .45, .55, .65, .75):
                    rows.append({"speaker": str(speaker), "split": "train" if speaker < 8 else "holdout",
                                 "features": {"phone_agreement": agreement},
                                 "ratings": [{"rater": name, "pronunciation_accuracy": 10 + 80 * agreement}
                                             for name in ("one", "two")]})
            calibration_file = local / "data/pronunciation/short-sentence-calibration.json"
            calibration_file.parent.mkdir(parents=True)
            artifact = fit_calibration(rows, pipeline, "b" * 64, scope="short_sentence", dataset="speechocean762")
            calibration_file.write_text(json.dumps(artifact), encoding="utf-8")
            with running_server(db, local_directory=local) as port:
                endpoint = "/api/attempts/retry/pronunciation"
                self.assertEqual(request(port, "GET", endpoint)[1]["scores"]["pronunciation_accuracy"], 58)
                calibration_file.unlink()
                new = request(port, "GET", endpoint)[1]
                self.assertIsNone(new["scores"])
                self.assertEqual(new["score_reason"], "short_sentence_calibration_required")
                self.assertEqual(new["phones"], [{"id": 1}])
