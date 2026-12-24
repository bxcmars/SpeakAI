import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from server.storage import ArticleStore
from test_article_api import request, running_server


class ReferenceEntryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "data.sqlite3"
        store = ArticleStore(self.db)
        article = store.create("Practice", "We packed fresh fruit for the morning walk.")
        self.first = {"attempt_id": "a" * 32, "article_id": article["article_id"],
                      "version_id": article["version_id"], "scope": "article", "created_at": "2026-12-13"}
        store.save_attempt(self.first["attempt_id"], article["version_id"], json.dumps(self.first))
        self.path = "/api/attempts/" + self.first["attempt_id"] + "/pronunciada"
        self.base = self.root / "reports/pronunciada"
        self.filename = self.first["attempt_id"] + ".json"

    def test_retired_entry_does_not_read_or_change_private_receipts(self):
        from test_first_reading_api import post_recording, recording_fixture
        from test_article_api import SAMPLE

        self.base.mkdir(parents=True)
        receipt = self.base / "historical.json"
        receipt.write_bytes(b"{}")
        with patch.dict(os.environ, {"SPEAKAI_PRONUNCIADA_SHADOW": "1", "SPEAKAI_PRONUNCIADA_REFERENCE": "1"}):
            with running_server(self.db, local_directory=self.root,
                                factory="test_first_reading_api:create_asr_test_app") as port:
                for method in ("GET", "POST"):
                    self.assertEqual(request(port, method, self.path)[0], 404)
                _, article = request(port, "POST", "/api/articles", {"title": "Read", "body": SAMPLE})
                status, report = post_recording(port, article, recording_fixture())
                self.assertEqual(status, 201)
                url = "/api/attempts/" + report["attempt_id"]
                self.assertEqual(request(port, "GET", url + "/r003")[1]["status"], "idle")
                self.assertEqual(request(port, "GET", url + "/pronunciation")[0], 200)
        self.assertEqual(list(self.base.iterdir()), [receipt])
        self.assertEqual(receipt.read_bytes(), b"{}")
