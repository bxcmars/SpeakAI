import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from server.storage import ArticleStore
from test_article_api import request, running_server
from test_reading_comparison import MODEL, finding


class LearningTests(unittest.TestCase):
    def test_personal_state_and_latest_change_survive_restart(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "progress.db"
            store = ArticleStore(path)
            for n, word in enumerate(("Fresh", "fresh")):
                article = store.create(str(n), word + " air is nice.")
                item = finding(word, 1, 0)
                first = dict(scope="article", version_id=article["version_id"], article_id=article["article_id"],
                             attempt_id=f"a{n}", created_at="2026-12-05T08:00:00+00:00", duration_seconds=3,
                             findings=[item], mode="independent", asr=MODEL, assessment_version=1,
                             recognized_words=[{"text": "air"}])
                store.save_attempt(first["attempt_id"], first["version_id"], json.dumps(first))
            store.task_marks("a1", [0])
            store.task_marks("a1", (), (0, "focus", True))
            for i, status in enumerate(("suspected_omission", "matched")):
                retry = first | dict(scope="sentence", first_attempt_id="a1", attempt_id=f"r{i}",
                                     start_offset=0, end_offset=18, retry_segment_id=0, findings=[] if i else [item],
                                     comparison=[item | dict(retry_status=status)])
                store.save_attempt(retry["attempt_id"], retry["version_id"], json.dumps(retry), first_attempt_id="a1")
            url = "/api/articles/1/insights"
            with running_server(path) as port:
                data = request(port, "POST", "/api/review-words")[1]
                self.assertEqual(data["tasks"], [])
                store.task_marks("a1", (), (0, "focus", False))
                old = request(port, "PUT", "/api/tasks/a1/0/focus?legacy=true", {"selected": True})[1]
                self.assertFalse(old["focus"])
                self.assertEqual(data["changes"], {"matched": 1, "pending": 1})
                self.assertEqual(data["counts"], {"suspected_omission": 2})
                self.assertEqual(len(data["words"]), 1)
                self.assertEqual(len(data["words"][0]["examples"]), 2)
                self.assertEqual(request(port, "PUT", "/api/review-words/fresh", {"status": "focus"})[0], 200)
                self.assertEqual(request(port, "POST", "/api/favorites", b"[1,2]", "application/json")[1], [1, 2])
                self.assertEqual(request(port, "PUT", "/api/articles/1/favorite", {"selected": False})[1], [2])
                self.assertEqual(request(port, "GET", url)[0], 200)
                for field in ("focus", "skipped"):
                    self.assertEqual(request(port, "PUT", "/api/tasks/a0/0/" + field, {"selected": True})[0], 200)
                self.assertEqual(request(port, "PUT", "/api/tasks/a0/9/focus", {"selected": True})[0], 404)
            retry.update(attempt_id="r2", assessment_version=2)
            store.save_attempt("r2", retry["version_id"], json.dumps(retry), first_attempt_id="a1")
            with running_server(path) as port:
                self.assertEqual(request(port, "POST", "/api/favorites", b"[1]", "application/json")[1], [2])
                task = request(port, "GET", url)[1]["recommendations"][0]
                self.assertTrue(task["focus"] and task["skipped"])
                data = request(port, "POST", "/api/review-words")[1]
                self.assertEqual(data["changes"], {"unconfirmed": 1, "pending": 1})
                self.assertEqual(data["words"][0]["status"], "focus")
                self.assertEqual(data["mastery_daily"], [])
                for status in ("mastered", "mastered", "review"):
                    self.assertEqual(request(port, "PUT", "/api/review-words/fresh", {"status": status})[0], 200)
                events = request(port, "POST", "/api/review-words")[1]["mastery_daily"]
                self.assertEqual(sum(row["gained"] for row in events), 1)
                self.assertEqual(sum(row["removed"] for row in events), 1)
                self.assertEqual(data["tasks"][0]["attempt_id"], "a0")
                request(port, "DELETE", "/api/articles/1")
                hidden = request(port, "POST", "/api/review-words")[1]
                activity = request(port, "GET", "/api/learning-activity")[1]
                self.assertEqual(len(activity), 5)
                self.assertEqual(activity[0]["first_attempt_id"], "a1")
                self.assertEqual(activity[0]["segment_id"], 0)
                self.assertTrue(activity[-1]["deleted"])
                self.assertNotIn("report", activity[0])
                self.assertFalse(hidden["tasks"])
                self.assertEqual(hidden["counts"], {"suspected_omission": 1})

    def test_review_marks_are_reversible_scoped_and_never_change_raw_evidence(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "reviews.db"
            store = ArticleStore(path)
            article = store.create("Reading", "Fresh air.")
            for key in ("one", "two"):
                raw = json.dumps(dict(attempt_id=key, version_id=article["version_id"], article_id=article["article_id"],
                                      created_at="2026-12-05T08:00:00+00:00", duration_seconds=3, scope="article",
                                      findings=[finding("Fresh", 1, 0) | {"id": 1}], mode="independent",
                                      asr=MODEL, assessment_version=1, recognized_words=[{"text": "air"}]))
                store.save_attempt(key, article["version_id"], raw)
            mark = "/api/attempts/two/findings/1/misrecognition"
            url = "/api/articles/1/insights?first_attempt_id=two"
            with running_server(path) as port:
                self.assertEqual(request(port, "GET", "/api/phone-examples/unknown/demo")[0], 404)
                self.assertEqual(request(port, "PUT", mark.replace("/1/", "/9/"), {"selected": True})[0], 404)
                self.assertEqual(request(port, "PUT", mark, {"selected": True})[0], 200)
            with running_server(path) as port:
                self.assertTrue(request(port, "GET", "/api/attempts/two")[1]["findings"][0]["user_disputed"])
                self.assertNotIn("user_disputed", request(port, "GET", "/api/attempts/one")[1]["findings"][0])
                self.assertEqual(store.get_attempt("two"), raw)
                self.assertFalse(request(port, "GET", url)[1]["recommendations"])
                self.assertEqual(request(port, "POST", "/api/review-words")[1]["counts"]["suspected_omission"], 1)
                self.assertEqual(request(port, "PUT", mark, {"selected": False})[0], 200)
                self.assertTrue(request(port, "GET", url)[1]["recommendations"])
                self.assertEqual(request(port, "POST", "/api/review-words")[1]["counts"]["suspected_omission"], 2)
