from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from test_article_api import raw_request, request, running_server


def create_demo_options_test_app():
    from server.asr import Transcription, Word
    from server.demo import DemoAudio
    from server.main import create_app
    from server.speech import SpeechProviders

    local = Path(os.environ["SPEAKAI_LOCAL_DIR"])

    class Demo(DemoAudio):
        def _synthesize(self, text, *, voice="american"):
            marker = text.encode("utf-8")
            frames = 24_000 if voice == "american" else 48_000
            buffer = BytesIO()
            with wave.open(buffer, "wb") as output:
                output.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                output.writeframes(marker.ljust(frames * 2, b"\x00"))
            return buffer.getvalue()

    class Asr:
        def transcribe(self, path):
            with wave.open(str(path)) as audio:
                start = 0.15 if audio.getnframes() <= audio.getframerate() else 0.65
            words = (Word("read", start, start + 0.1), Word("aloud", start + 0.1, start + 0.2))
            return Transcription("Read aloud.", words, {})

    models = local / "models"
    models.mkdir(exist_ok=True)
    (models / "kokoro-v1.0.onnx").write_bytes(b"test model")
    (models / "voices-v1.0.bin").write_bytes(b"test voices")
    return create_app(Path(os.environ["SPEAKAI_DB_PATH"]), local_directory=local,
                      providers=SpeechProviders(Asr(), Demo(models, local / "demo"), lambda *_: {}))


class DemoOptionsTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        local = Path(temporary)
        self.port = self.enterContext(running_server(local / "library.sqlite3", local_directory=local,
                                      factory="test_demo_options:create_demo_options_test_app"))
        status, self.article = request(self.port, "POST", "/api/articles", {"title": "Demo", "body": "Read aloud."})
        self.assertEqual(status, 201)
        self.versions = f"/api/articles/{self.article['article_id']}/versions"
        self.version = f"{self.versions}/{self.article['version_id']}"
        self.segment = self.version + "/retry-segments/0"

    def test_accent_uses_distinct_wav_and_timings_for_that_wav(self):
        american_status, american = request(self.port, "GET", self.segment + "/demo-track")
        british_status, british = request(self.port, "GET", self.segment + "/demo-track?voice=british")
        self.assertEqual((american_status, british_status), (200, 200))
        self.assertEqual(american["words"][0]["start_seconds"], 0.15)
        self.assertEqual(british["words"][0]["start_seconds"], 0.65)
        american_audio = raw_request(self.port, "GET", american["audio_url"])
        british_audio = raw_request(self.port, "GET", british["audio_url"])
        self.assertEqual((american_audio[0], british_audio[0]), (200, 200))
        self.assertNotEqual(american_audio[2], british_audio[2])
        self.assertEqual(american_audio[2], raw_request(self.port, "GET", self.segment + "/demo?voice=american")[2])
        self.assertEqual(british_audio[2], raw_request(self.port, "GET", self.segment + "/demo?voice=british")[2])
        self.assertEqual(raw_request(self.port, "GET", american["audio_url"] + "&voice=british")[0], 409)
        self.assertEqual(request(self.port, "GET", self.segment + "/demo-track?voice=british&timings=false"),
                         (200, {"audio_url": british["audio_url"], "words": []}))

    def test_word_demo_uses_the_word_text_from_the_requested_version(self):
        word = next(item for item in self.article["segments"] if item["text"] == "aloud")
        word_path = f"/words/{word['id']}/demo"
        for voice, expected_frames in (("american", 24_000), ("british", 48_000)):
            status, headers, body = raw_request(self.port, "GET", self.version + word_path + f"?voice={voice}")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "audio/wav")
            with wave.open(BytesIO(body)) as audio:
                self.assertEqual(audio.getnframes(), expected_frames)
                self.assertEqual(audio.readframes(3), b"aloud\x00")
        _, updated = request(self.port, "POST", self.versions, {"title": "Demo", "body": "Only revised text."})
        self.assertEqual(request(self.port, "GET", f"{self.versions}/{updated['version_id']}" + word_path)[0], 404)
        self.assertEqual(raw_request(self.port, "GET", self.version + word_path)[0], 200)
        sentence = next(item for item in self.article["segments"] if item["kind"] == "sentence")
        self.assertEqual(request(self.port, "GET", self.version + f"/words/{sentence['id']}/demo")[0], 404)

    def test_sentence_track_preserves_text_across_a_clause_break(self):
        text = "After class, read aloud."
        _, version = request(self.port, "POST", self.versions, {"title": "Demo", "body": text + " Try again."})
        sentence = next(item for item in version["segments"] if item["kind"] == "sentence")
        endpoint = f"{self.versions}/{version['version_id']}/sentences/{sentence['id']}/demo"
        self.assertEqual(sentence["text"], text)
        status, track = request(self.port, "GET", endpoint + "-track?voice=british")
        self.assertEqual(status, 200)
        self.assertEqual([word["text"] for word in track["words"]], ["read", "aloud"])
        self.assertEqual(track["words"][0]["start_offset"], text.index("read"))
        status, _, wav = raw_request(self.port, "GET", track["audio_url"])
        self.assertEqual(status, 200)
        with wave.open(BytesIO(wav)) as audio:
            self.assertEqual(audio.getnframes(), 48_000)
            self.assertEqual(audio.readframes(len(text) // 2), text.encode("ascii"))

    def test_invalid_voice_is_rejected(self):
        word = next(item for item in self.article["segments"] if item["kind"] == "word")
        for endpoint in (self.segment + "/demo", self.segment + "/demo-track", self.version + f"/words/{word['id']}/demo"):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(raw_request(self.port, "GET", endpoint + "?voice=unknown")[0], 422)
