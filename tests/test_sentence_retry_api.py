from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from test_article_api import SAMPLE, raw_request, request, running_server
from test_first_reading_api import post_audio, post_recording, recording_fixture


class SentenceRetryTests(unittest.TestCase):
    def test_links_independent_recordings_to_the_first_reading_and_its_sentence(self):
        with TemporaryDirectory() as folder:
            local = Path(folder)
            database = local / "reading.sqlite3"
            factory = "test_first_reading_api:create_asr_test_app"
            with running_server(database, local_directory=local, factory=factory) as port:
                _, article = request(port, "POST", "/api/articles", {"title": "Reading", "body": SAMPLE})
                _, original = post_recording(port, article, recording_fixture())
                first_url = f"/api/attempts/{original['attempt_id']}"
                retries = f"{first_url}/retries"
                status, _, first_pcm = raw_request(port, "GET", original["audio_url"])
                self.assertEqual(status, 200)

            # Simulate the previous release, which has first readings but no retry relation table.
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("DROP TABLE attempt_retries")

            with running_server(database, local_directory=local, factory=factory) as port:
                self.assertEqual(request(port, "GET", first_url), (200, original))
                _, revised = request(port, "POST", f"/api/articles/{article['article_id']}/versions",
                                     {"title": "Edited", "body": SAMPLE.replace("class", "school")})
                first_sentence = next(word for word in article["segments"] if word["kind"] == "sentence")
                revised_sentence = next(word for word in revised["segments"] if word["kind"] == "sentence")
                self.assertEqual(post_audio(port, retries, {"sentence_id": revised_sentence["id"]}, recording_fixture(3))[0], 404)
                self.assertEqual(request(port, "GET", retries), (200, []))

                fields = {"sentence_id": first_sentence["id"]}
                status, retry = post_audio(port, retries, fields, recording_fixture(3))
                self.assertEqual(status, 201)
                self.assertEqual(retry["first_attempt_id"], original["attempt_id"])
                self.assertEqual(retry["first_audio_url"], original["audio_url"])
                self.assertEqual(retry["version_id"], article["version_id"])
                self.assertEqual(retry["sentence_id"], first_sentence["id"])
                self.assertEqual(retry["scope"], "sentence")
                self.assertEqual(retry["findings"], [])
                self.assertEqual(retry["comparison"][0]["first_status"], "suspected_omission")
                self.assertEqual(retry["comparison"][0]["retry_status"], "matched")
                self.assertEqual(retry["comparison"][0]["retry_word_time"], {"start_seconds": 1.5, "end_seconds": 1.9})

                wrong_parent = f"/api/attempts/{retry['attempt_id']}/retries"
                self.assertEqual(post_audio(port, wrong_parent, fields, recording_fixture(3))[0], 409)
                status, repeated = post_audio(port, retries, fields, recording_fixture(4))
                self.assertEqual(status, 201)
                self.assertEqual(repeated["comparison"][0]["retry_status"], "suspected_omission")
                self.assertEqual(len({original["attempt_id"], retry["attempt_id"], repeated["attempt_id"]}), 3)

            with running_server(database, local_directory=local, factory=factory) as port:
                self.assertEqual(request(port, "GET", first_url), (200, original))
                self.assertEqual(request(port, "GET", retries), (200, [retry, repeated]))
                self.assertEqual(request(port, "GET", f"/api/attempts/{retry['attempt_id']}"), (200, retry))
                status, _, reopened = raw_request(port, "GET", original["audio_url"])
                self.assertEqual((status, reopened), (200, first_pcm))
                status, _, retry_pcm = raw_request(port, "GET", retry["audio_url"])
                self.assertEqual(status, 200)
                self.assertNotEqual(first_pcm, retry_pcm)
