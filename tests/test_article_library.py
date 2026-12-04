from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from server.storage import ArticleStore


SAMPLE = "I usually read aloud after class. It helps me notice the words I miss."


class ArticleStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "db" / "library.sqlite3"
        self.store = ArticleStore(self.database)

    def test_update_keeps_the_original_version_and_segments_after_reopen(self):
        first = self.store.create("Reading", SAMPLE)
        corrected = SAMPLE.replace("class", "school")
        second = self.store.add_version(first["article_id"], "Reading after school", corrected)

        reopened = ArticleStore(self.database)
        self.assertEqual(reopened.get(first["article_id"], first["version_id"]), first)
        self.assertEqual(reopened.get(first["article_id"]), second)
        self.assertEqual((first["version"], second["version"]), (1, 2))
        self.assertNotEqual(first["version_id"], second["version_id"])
        self.assertEqual(second["body"], corrected)
        self.assertEqual(first["body_sha256"], sha256(SAMPLE.encode("utf-8")).hexdigest())
        sentences = [s["text"] for s in first["segments"] if s["kind"] == "sentence"]
        self.assertEqual(sentences, ["I usually read aloud after class.", "It helps me notice the words I miss."])
        words = [s["text"] for s in first["segments"] if s["kind"] == "word"]
        self.assertEqual(words[2:5], ["read", "aloud", "after"])
        for segment in first["segments"]:
            self.assertEqual(SAMPLE[segment["start"]:segment["end"]], segment["text"])
        self.assertEqual(reopened.list_articles(), [{
            "article_id": first["article_id"], "version_id": second["version_id"],
            "version": 2, "title": "Reading after school",
        }])

    def test_version_lookup_is_scoped_to_its_article(self):
        one = self.store.create("One", SAMPLE)
        two = self.store.create("Two", "Another article.")

        self.assertIsNone(self.store.get(one["article_id"], two["version_id"]))
        self.assertIsNone(self.store.get(999))
        self.assertIsNone(self.store.add_version(999, "Missing", SAMPLE))

    def test_empty_fields_do_not_create_a_version(self):
        with self.assertRaisesRegex(ValueError, "title"):
            self.store.create("  ", SAMPLE)
        with self.assertRaisesRegex(ValueError, "body"):
            self.store.create("Reading", "  \r\n\t")
        self.assertEqual(self.store.list_articles(), [])

        first = self.store.create("Reading", SAMPLE)
        with self.assertRaisesRegex(ValueError, "body"):
            self.store.add_version(first["article_id"], "New title", "\n")
        self.assertEqual(self.store.get(first["article_id"]), first)

    def test_parallel_edits_get_distinct_versions(self):
        first = self.store.create("Reading", SAMPLE)

        def edit(text):
            return self.store.add_version(first["article_id"], "Reading", text)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(edit, ("Edit one.", "Edit two.")))

        self.assertEqual(sorted(result["version"] for result in results), [2, 3])
        for result in results:
            self.assertEqual(self.store.get(first["article_id"], result["version_id"]), result)

    def test_text_positions_preserve_punctuation_and_normalize_line_endings(self):
        text = "Dr. Lee read “Read aloud!”\r\nShe paid 3.14 dollars.\r\n\r\nThe end."
        saved = self.store.create("Paragraphs", text)
        self.assertEqual(saved["body"], text.replace("\r\n", "\n"))
        paragraphs = [s["text"] for s in saved["segments"] if s["kind"] == "paragraph"]
        sentences = [s["text"] for s in saved["segments"] if s["kind"] == "sentence"]
        self.assertEqual(paragraphs, ["Dr. Lee read “Read aloud!”\nShe paid 3.14 dollars.", "The end."])
        self.assertEqual(sentences, ["Dr. Lee read “Read aloud!”", "She paid 3.14 dollars.", "The end."])
        for segment in saved["segments"]:
            self.assertEqual(saved["body"][segment["start"]:segment["end"]], segment["text"])

    def test_dotted_abbreviations_at_sentence_and_non_sentence_boundaries(self):
        text = "Class ends at 3 p.m. We read together. We meet at 3 p.m. today. The U.S. Army marched."
        saved = self.store.create("Reading timetable", text)
        sentences = [s["text"] for s in saved["segments"] if s["kind"] == "sentence"]
        self.assertEqual(sentences, [
            "Class ends at 3 p.m.",
            "We read together.",
            "We meet at 3 p.m. today.",
            "The U.S. Army marched.",
        ])
