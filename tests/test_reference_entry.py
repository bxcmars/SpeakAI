import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from server.pronunciada_provider import IDENTITY
from server.pronunciada_shadow import POLICY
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
        env = patch.dict(os.environ, {"SPEAKAI_PRONUNCIADA_CACHE": str(self.root / "models")})
        env.start()
        self.addCleanup(env.stop)
        for key in ("SPEAKAI_PRONUNCIADA_SHADOW", "SPEAKAI_PRONUNCIADA_REFERENCE"):
            os.environ.pop(key, None)

    def test_request_is_explicit_and_shadow_result_stays_private(self):
        (self.base / "shadow").mkdir(parents=True)
        (self.base / "shadow" / self.filename).write_text('{"raw":"private"}', encoding="utf-8")
        with running_server(self.db, local_directory=self.root) as port:
            status, preview = request(port, "GET", self.path)
            self.assertEqual((status, preview["reason"], preview["can_request"]), (200, "no_receipt", True))
            self.assertEqual(request(port, "POST", self.path)[1]["reason"], "missing_cache")
            self.assertFalse((self.base / "practice" / self.filename).exists())
            (self.base / "practice").mkdir(exist_ok=True)
            for code, reason in [("weight_hash_mismatch", "invalid_cache"), ("worker_timeout", "worker_timeout"),
                                 ("queue_full", "queue_full"), ("private", "analysis_unavailable")]:
                receipt = dict(self.first, policy=POLICY, mode="shadow", model=IDENTITY, status="failed",
                               scoring={"issues": [code]}, raw="private")
                (self.base / "practice" / self.filename).write_text(json.dumps(receipt), encoding="utf-8")
                result = request(port, "GET", self.path)[1]
                self.assertEqual(result["reason"], reason)
                self.assertNotIn("private", json.dumps(result))
                self.assertTrue(result["can_request"])

    def test_disabled_or_shadow_only_never_runs_the_public_action(self):
        for setting in [{"SPEAKAI_PRONUNCIADA_SHADOW": "1"}, {"SPEAKAI_PRONUNCIADA_REFERENCE": "0"}]:
            with patch.dict(os.environ, setting), running_server(self.db, local_directory=self.root) as port:
                for method in ("GET", "POST"):
                    self.assertEqual(request(port, method, self.path), (200, {"status": "disabled"}))
                self.assertFalse((self.base / "practice").exists())
