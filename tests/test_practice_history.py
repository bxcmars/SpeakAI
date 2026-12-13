import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from server.storage import ArticleStore
from test_article_api import SAMPLE, raw_request, request, running_server
from test_first_reading_api import post_audio, post_recording, recording_fixture


class PracticeHistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.local = Path(temporary.name)
        self.database = self.local / "history.sqlite3"

    def test_history_recovers_old_article_versions_and_linked_retries_after_restart(self):
        factory = "test_first_reading_api:create_asr_test_app"
        with running_server(self.database, local_directory=self.local, factory=factory) as port:
            _, original = request(port, "POST", "/api/articles", {"title": "First title", "body": SAMPLE})
            _, other = request(port, "POST", "/api/articles", {"title": "Other", "body": SAMPLE})
            article_url = f"/api/articles/{original['article_id']}"
            history_url = f"{article_url}/history"
            self.assertEqual(request(port, "GET", history_url), (200, {"attempts": [], "next_before": None}))
            self.assertEqual(request(port, "GET", "/api/articles/999/history")[0], 404)
            status, first = post_recording(port, original, recording_fixture())
            self.assertEqual(status, 201)
            status, latest = request(port, "POST", f"{article_url}/versions",
                                     {"title": "New title", "body": SAMPLE.replace("class", "school")})
            self.assertEqual(status, 201)
            status, newer = post_recording(port, latest, recording_fixture())
            self.assertEqual(status, 201)
            self.assertEqual(post_recording(port, other, recording_fixture())[0], 201)
            retries_url = f"/api/attempts/{first['attempt_id']}/retries"
            status, retry = post_audio(port, f"{retries_url}?retry_segment_id=0", {}, recording_fixture(3))
            self.assertEqual(status, 201)

        with running_server(self.database, local_directory=self.local, factory=factory) as port:
            status, pages = request(port, "GET", history_url)
            self.assertEqual((status, pages["next_before"]), (200, None))
            self.assertEqual(pages["attempts"], [
                {"attempt_id": reading["attempt_id"], "version_id": version["version_id"],
                 "version": version["version"], "title": version["title"], "created_at": reading["created_at"],
                 "duration_seconds": reading["duration_seconds"], "retry_count": retry_count}
                for reading, version, retry_count in [(newer, latest, 0), (first, original, 1)]
            ])
            self.assertEqual(request(port, "GET", f"{article_url}?version_id={pages['attempts'][1]['version_id']}"),
                             (200, original))
            self.assertEqual(request(port, "GET", retries_url), (200, [retry]))
            expanded = request(port, "GET", history_url + "?include_retries=true")[1]["attempts"]
            self.assertEqual(expanded[0]["retries"], [])
            self.assertEqual(expanded[1]["retries"], [{key: retry[key] for key in (
                "first_attempt_id", "attempt_id", "created_at", "duration_seconds", "sentence_text")}])
            endpoint = f"{article_url}/insights?version_id={original['version_id']}&first_attempt_id="
            self.assertEqual(request(port, "GET", endpoint + first["attempt_id"])[0], 200)
            for invalid in (newer, retry):
                self.assertEqual(request(port, "GET", endpoint + invalid["attempt_id"])[0], 404)
            self.assertEqual(raw_request(port, "GET", first["audio_url"])[0], 200)
            self.assertEqual(raw_request(port, "GET", retry["audio_url"])[0], 200)

    def test_pagination_keeps_older_entries_stable_when_a_new_attempt_is_saved(self):
        store = ArticleStore(self.database)
        article = store.create("Practice", SAMPLE)
        history_url = f"/api/articles/{article['article_id']}/history"
        # These summaries deliberately share a timestamp. The save order is the tie breaker.
        report = json.dumps({"created_at": "2026-12-05T08:00:00+00:00", "duration_seconds": 4.0})
        for index in range(23):
            store.save_attempt(f"reading-{index}", article["version_id"], report)
        with running_server(self.database, local_directory=self.local) as port:
            status, page = request(port, "GET", history_url)
            self.assertEqual(status, 200)
            self.assertEqual([attempt["attempt_id"] for attempt in page["attempts"]],
                             [f"reading-{index}" for index in range(22, 2, -1)])
            self.assertIsInstance(page["next_before"], int)

            store.save_attempt("next-reading", article["version_id"], report)
            status, more = request(port, "GET", f"{history_url}?before={page['next_before']}")
            self.assertEqual((status, more["next_before"]), (200, None))
            self.assertEqual([attempt["attempt_id"] for attempt in more["attempts"]],
                             ["reading-2", "reading-1", "reading-0"])
            self.assertEqual(request(port, "GET", f"{history_url}?before=0")[0], 422)
