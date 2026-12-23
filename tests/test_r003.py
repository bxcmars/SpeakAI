import json
from hashlib import sha256
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from server import r003
from test_article_api import running_server, request, SAMPLE
from test_first_reading_api import post_recording, recording_fixture


class R003Tests(unittest.TestCase):
    def test_replay_requires_timed_acoustic_cue(self):
        word = dict(word="read", suggest_replay=True, replay_seconds=[.1, .7])
        self.assertEqual(r003.replay_cues([dict(word, index=0)])[0]["reference_index"], 0)
        self.assertEqual(r003.replay_cues([word, dict(word, suggest_replay=False),
                                           dict(word, replay_seconds=[2, 1])]),
                         [{"word": "read", "seconds": [.1, .7]}])

    def test_legacy_passage_replay_requires_same_recording_text_and_version(self):
        with TemporaryDirectory() as folder:
            lab = Path(folder)
            receipt = lab / "passage34/runs/test/receipt.json"
            receipt.parent.mkdir(parents=True)
            word = dict(word="read", suggest_replay=True, replay_seconds=[.1, .7])
            measurement = dict(model="speakai-en-article-R003.40", acoustic_version="speakai-en-R003.9",
                               wave_sha256="abc", audio={"seconds": .8}, segments=[dict(word_evidence=[word])])
            receipt.write_text(json.dumps(dict(article_version="2", measurement=measurement,
                                               text_sha256=sha256(SAMPLE.encode()).hexdigest())))
            for path in (receipt, None):
                self.assertEqual(r003.passage_replay(lab, "abc", SAMPLE, 2, path),
                                 [{"word": "read", "seconds": [0, .8]}])
            for args in [("abc", SAMPLE, 3), ("abc", SAMPLE + " more", 2), ("xyz", SAMPLE, 2)]:
                self.assertIsNone(r003.passage_replay(lab, *args))
            record = json.loads(receipt.read_bytes())
            record["text_sha256"] = sha256(b"Read.\r\nAgain.").hexdigest()
            receipt.write_text(json.dumps(record))
            self.assertTrue(r003.passage_replay(lab, "abc", "Read.\nAgain.", 2))
            self.assertIsNone(r003.passage_replay(lab, "abc", "Read. Again.", 2))


    def test_api_defaults_to_reference_and_handles_missing_resources(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with running_server(root/"test.db", local_directory=root,
                                factory="test_first_reading_api:create_asr_test_app") as port:
                _, article = request(port, "POST", "/api/articles", {"title": "Reading", "body": SAMPLE})
                _, report = post_recording(port, article, recording_fixture())
                url = "/api/attempts/" + report["attempt_id"] + "/r003"
                _, data = request(port, "GET", url + "?official=true")
                self.assertEqual(data["engine"], "R003.44")
                self.assertIsNone(data["official_score"])
                self.assertEqual(request(port, "POST", url + "?official=true")[1]["status"], "missing_model")
                self.assertEqual(request(port, "GET", url)[1]["status"], "idle")

    def test_history_accepts_only_matching_opt_ins(self):
        with TemporaryDirectory() as folder, patch.object(r003, "predict") as predict:
            root = Path(folder)
            path = lambda name: root / name / "reading.wav"
            reports = []
            predict.return_value = dict(status="ready", reference_score=80, params=r003.PASSAGE_PARAMS,
                                        dimensions=dict(accuracy=78, completion=96, fluency=81, prosody=79))
            for name in ["first", "second", "reference"]:
                report = dict(attempt_id=name, version_id=2, scope="article", created_at="2026-12-21T12:00:00Z")
                reports.append(report)
                path(name).parent.mkdir()
                path(name).write_bytes(name.encode())
                r003.assessment(root, path(name), report, SAMPLE, name != "reference")
            points = r003.history_points(reports, SAMPLE, path)
            self.assertEqual([p["attempt_id"] for p in points], ["first", "second"])
            self.assertEqual(points[0]["accuracy"], 78)
            self.assertEqual(r003.history_points(reports, SAMPLE + " More.", path), [])
            r003.assessment(root, path("first"), reports[0], SAMPLE, False)
            self.assertEqual(len(r003.history_points(reports, SAMPLE, path)), 1)
            path("second").with_name("r003.json").write_text("{")
            self.assertEqual(r003.history_points(reports, SAMPLE, path), [])
            self.assertEqual(predict.call_count, 3)

    def test_switch_and_scope(self):
        with TemporaryDirectory() as folder, patch.object(r003, "predict") as predict:
            root = Path(folder)
            audio = root / "reading.wav"
            audio.write_bytes(b"test")
            report = dict(attempt_id="a", version_id="v", scope="sentence", start_offset=4, end_offset=19)
            def get(mode=None):
                return r003.assessment(root, audio, report, "One.I like reading. More.", mode)
            predict.return_value = dict(status="ready", reference_score=81.3)
            self.assertIsNone(get(False)["official_score"])
            predict.assert_called_once_with(root, audio, "I like reading.", "R003.9", "v")
            self.assertEqual(get(True)["official_score"], 81.3)
            self.assertEqual(get()["official_score"], 81.3)
            self.assertIsNone(get(False)["official_score"])
            self.assertEqual(get()["reference_score"], 81.3)
            self.assertEqual(predict.call_count, 1)
            audio.write_bytes(b"changed")
            predict.return_value = dict(status="withheld")
            self.assertIsNone(get(True)["official_score"])
            self.assertEqual(get()["status"], "idle")
