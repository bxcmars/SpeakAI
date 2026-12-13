import json
from pathlib import Path
import sqlite3
import unittest

from experiments.pronunciation import pronunciada_acceptance as acceptance


class ReceiptCollectionTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE article_versions(id INTEGER PRIMARY KEY, title TEXT, body TEXT);
            CREATE TABLE attempts(id TEXT PRIMARY KEY, version_id INTEGER, report TEXT);
        """)
        for version, name in enumerate(("short", "article"), 1):
            self.db.execute("INSERT INTO article_versions VALUES (?, ?, ?)", (version,
                f"Pronunciada E2E {name.title()}", (acceptance.MATERIALS / f"{name}.txt").read_text(encoding="utf-8")))

    def insert(self, number, version, scope="article", **fields):
        key = f"{number:032x}"
        self.db.execute("INSERT INTO attempts VALUES (?, ?, ?)", (key, version, json.dumps({"scope": scope, **fields})))
        return key

    def test_six_in_order_check_both_retry_parents_without_claiming_manual_result(self):
        self.insert(1, 1)
        short_parent = self.insert(2, 1, findings=[{"expected": "fresh", "kind": "suspected_omission"}])
        self.insert(3, 1, scope="sentence", first_attempt_id=short_parent,
                    sentence_text="We packed fresh fruit for the morning walk.")
        self.insert(4, 1)
        long_parent = self.insert(5, 2)
        self.insert(6, 2, scope="sentence", first_attempt_id=long_parent,
                    sentence_text="I copied two facts into my notebook and checked their dates.")
        result = acceptance.collect(self.db, Path("not-present-local"))
        self.assertEqual(list(result["cases"]), [f"P{i:02}" for i in range(1, 7)])
        self.assertEqual(result["cases"]["P02"]["fresh_finding"]["kind"], "suspected_omission")
        self.assertTrue(result["cases"]["P03"]["linked_to_expected_first_read"])
        self.assertTrue(result["cases"]["P06"]["linked_to_expected_first_read"])
        self.assertFalse(result["cases"]["P04"]["shadow_available"])

    def test_partial_or_misordered_groups_are_not_assigned_to_cases(self):
        self.insert(1, 1)
        self.insert(2, 2, scope="sentence")
        self.insert(3, 2)
        result = acceptance.collect(self.db, Path("not-present-local"))
        self.assertEqual(result["cases"], {})
        self.assertEqual(result["groups"]["short"]["issue"], "attempt_count")
        self.assertEqual(result["groups"]["article"]["issue"], "scope_order")
