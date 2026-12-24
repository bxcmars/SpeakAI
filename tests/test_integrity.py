from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from server import integrity, r003


class IntegrityTests(unittest.TestCase):
    def test_short_omission_and_selection_cache_do_not_change_scores(self):
        def predict(*args, review):
            review.update(content={"issues": [dict(kind="possible_omission", reference_index=3,
                                                  replay_seconds=[.2, 1.8])]})
        with TemporaryDirectory() as folder, patch.object(r003, "predict", side_effect=predict) as run:
            root = Path(folder)
            audio = root / "reading.wav"
            audio.write_bytes(b"fixture")
            score = root / "r003.json"
            score.write_bytes(b"unchanged")
            body = "Before. I usually read aloud after class."
            report = dict(scope="selection", start_offset=7, end_offset=len(body), attempt_id="a", version_id=3)
            for _ in range(2):
                result = r003.assessment(root, audio, report, body, review=True)
                item = result["events"][0]
                self.assertEqual(item["start"], body.index("aloud"))
                self.assertEqual(item["expected"], "aloud")
            self.assertEqual(run.call_count, 1)
            audio.write_bytes(b"another")
            r003.assessment(root, audio, report, body, review=True)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(score.read_bytes(), b"unchanged")

    def test_skip_evidence_is_joined_by_id_with_windows_offsets(self):
        doc = dict(text_sha256=sha256(b"Go.\r\nGo.").hexdigest(),
                   words=[dict(start_char=0, end_char=2, spelling="Go"),
                          dict(start_char=5, end_char=7, spelling="Go")])
        event = dict(kind="possible_sentence_skip", id="second", reference_indices=[1], replay_seconds=[1, 2])
        raw = dict(document=doc, content=dict(events=[event]), independent_skip_cues=[
            dict(id="first", cue="phones_sparse"), dict(id="second", cue="conflicting_phones")])
        result = integrity.extract(raw, "Go.\nGo.", 12, False)["events"][0]
        self.assertEqual((result["start"], result["end"], result["phone"]), (16, 18, "conflicting_phones"))
        event["replay_seconds"] = [2, 1]
        self.assertIsNone(integrity.extract(raw, "Go.\nGo.", 12, False))
