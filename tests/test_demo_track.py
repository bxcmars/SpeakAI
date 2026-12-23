import hashlib
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from test_article_api import raw_request, request, running_server


def create_demo_track_test_app():
    from server.asr import AsrUnavailable, Transcription, Word
    from server.main import create_app
    from server.speech import SpeechProviders

    local = Path(os.environ["SPEAKAI_LOCAL_DIR"])

    class Demo:
        def wav_for(self, text):
            path = local / (hashlib.sha256(text.encode("utf-8")).hexdigest() + ".wav")
            if not path.exists():
                with wave.open(str(path), "wb") as output:
                    output.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                    output.writeframes(b"\x80\x01" * (24_000 if "offline" in text else 48_000))
            return path

    class Asr:
        def transcribe(self, path):
            with wave.open(str(path)) as audio:
                assert audio.getframerate() == 16_000
                if audio.getnframes() <= 16_000:
                    raise AsrUnavailable("Missing timing model")
            words = (Word("read", 0.14, 0.43), Word("aloud", 0.45, 0.78), Word("class", 1.3, 1.6))
            return Transcription("Read aloud class.", words, {})

    return create_app(Path(os.environ["SPEAKAI_DB_PATH"]), local_directory=local,
                      providers=SpeechProviders(Asr(), Demo(), lambda *_: {}))


class DemoTrackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def endpoint(self, port, text):
        status, article = request(port, "POST", "/api/articles", {"title": "Demo", "body": text})
        self.assertEqual(status, 201)
        key = article["retry_segments"][0]["id"]
        return f"/api/articles/{article['article_id']}/versions/{article['version_id']}/retry-segments/{key}"

    def test_timing_uses_the_selected_wav_with_original_unicode_offsets(self):
        app = "test_demo_track:create_demo_track_test_app"
        with running_server(self.root / "db.sqlite3", local_directory=self.root, factory=app) as port:
            path = self.endpoint(port, "📘 Read aloud after class. Read alone.")
            status, source = request(port, "GET", path + "/demo-track?timings=false")
            self.assertEqual(status, 200)
            self.assertEqual(source["words"], [])
            status, track = request(port, "GET", path + "/demo-track")
            self.assertEqual(status, 200)
            self.assertEqual(source["audio_url"], track["audio_url"])
            self.assertEqual(track["words"], [
                {"text": "Read", "start_offset": 2, "end_offset": 6, "start_seconds": 0.14, "end_seconds": 0.43},
                {"text": "aloud", "start_offset": 7, "end_offset": 12, "start_seconds": 0.45, "end_seconds": 0.78},
                {"text": "class", "start_offset": 19, "end_offset": 24, "start_seconds": 1.3, "end_seconds": 1.6},
            ])
            self.assertTrue(track["audio_url"].startswith(path + "/demo?track="))
            self.assertEqual(raw_request(port, "GET", track["audio_url"])[2],
                             raw_request(port, "GET", path + "/demo")[2])
            self.assertEqual(request(port, "GET", path + "/demo?track=other")[0], 409)
            self.assertEqual(request(port, "GET", path.replace("/0", "/999") + "/demo-track")[0], 404)

    def test_missing_timing_model_still_returns_a_playable_demo(self):
        app = "test_demo_track:create_demo_track_test_app"
        with running_server(self.root / "db.sqlite3", local_directory=self.root, factory=app) as port:
            path = self.endpoint(port, "Read offline.")
            status, track = request(port, "GET", path + "/demo-track")
            self.assertEqual(status, 200)
            self.assertEqual(track["words"], [])
            self.assertEqual(raw_request(port, "GET", track["audio_url"])[0], 200)


class ContinuousDemoTests(unittest.TestCase):
    def test_only_extra_silent_tail_is_removed(self):
        from server.demo import continuous_wav

        with TemporaryDirectory() as folder:
            path = Path(folder) / "sentence.wav"
            for silence, removed in [(0, 0), (50, 0), (300, 215)]:
                samples = b"\0\0" * 100 + b"\x80\x01" * 500 + b"\0\0" * silence
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
                    out.writeframes(samples)
                original = path.read_bytes()
                with wave.open(BytesIO(continuous_wav(path))) as result:
                    self.assertEqual(result.readframes(1000), samples[:len(samples) - 2 * removed])
                self.assertEqual(path.read_bytes(), original)
