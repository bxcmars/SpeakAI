from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from server import r003
from test_article_api import running_server, request, SAMPLE
from test_first_reading_api import post_recording, recording_fixture


class R003Tests(unittest.TestCase):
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
