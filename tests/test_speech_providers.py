from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from test_article_api import SAMPLE, raw_request, request, running_server
from test_first_reading_api import post_recording, recording_fixture


def create_injected_speech_app():
    from server.asr import Transcription, Word
    from server.main import create_app
    from server.speech import SpeechProviders

    directory = Path(os.environ["SPEAKAI_LOCAL_DIR"])

    class ReplacementAsr:
        def transcribe(self, wav):
            if wav.name != "reading.wav" or not wav.is_file():
                raise RuntimeError("Expected the application PCM WAV")
            return Transcription("I read.", (Word("i", 0.1, 0.3), Word("read", 0.3, 0.6)),
                                 {"engine": "replacement-asr", "model": "fixture"})

    class ReplacementDemo:
        def wav_for(self, sentence):
            path = directory / "fixture-demo.wav"
            path.write_bytes(recording_fixture(1))
            return path

    def replacement_pauses(wav, anchors, attempt_url):
        return {"basis": "replacement-vad", "status": "measured", "pauses": []}

    return create_app(Path(os.environ["SPEAKAI_DB_PATH"]), local_directory=directory,
                      providers=SpeechProviders(ReplacementAsr(), ReplacementDemo(), replacement_pauses))


class SpeechProviderTests(unittest.TestCase):
    def test_configures_default_and_alternative_locally_without_loading_models(self):
        from server.asr import LocalAsr
        from server.speech import configured_providers
        from server.whisper_cpp import WhisperCppAsr

        local = Path("local")
        default = configured_providers(local, {})
        from server.parakeet import ParakeetAsr
        self.assertIsInstance(default.asr, ParakeetAsr)
        self.assertEqual(default.asr.directory, local / "acoustic-research/R003/runtime9/reference-asr")
        backup = configured_providers(local, {"SPEAKAI_ASR_ENGINE": "faster-whisper"})
        self.assertIsInstance(backup.asr, LocalAsr)
        self.assertEqual(backup.asr.directory, local / "models/asr/faster-whisper-base.en")
        alternate = configured_providers(local, {
            "SPEAKAI_ASR_ENGINE": "whisper.cpp",
            "SPEAKAI_ASR_MODEL": "alternate/ggml-new.en.bin",
            "SPEAKAI_ASR_CLI": "alternate/whisper-cli.exe",
            "SPEAKAI_KOKORO_DIR": "alternate/kokoro",
        })
        self.assertIsInstance(alternate.asr, WhisperCppAsr)
        self.assertEqual(alternate.asr.weights, Path("alternate/ggml-new.en.bin"))
        self.assertEqual(alternate.asr.executable, Path("alternate/whisper-cli.exe"))
        self.assertEqual(alternate.demo._model_files[0].parent, Path("alternate/kokoro"))
        self.assertIs(alternate.pauses, default.pauses)
        with self.assertRaisesRegex(ValueError, "SPEAKAI_ASR_ENGINE"):
            configured_providers(local, {"SPEAKAI_ASR_ENGINE": "unknown"})

    def test_alternative_transcription_only_assigns_valid_single_word_times(self):
        from server.asr import Word
        from server.whisper_cpp import parse_cpp_transcription

        payload = {"transcription": [
            {"text": " Read", "offsets": {"from": 125, "to": 640}},
            {"text": " a lot", "offsets": {"from": 640, "to": 900}},
            {"text": " after", "offsets": {"from": 950, "to": 1100}},
            {"text": " class.", "offsets": {"from": 970, "to": 1000}},
        ]}
        text, words = parse_cpp_transcription(payload, duration=1.0)
        self.assertEqual(text, "Read a lot after class.")
        self.assertEqual(words, (Word("read", 0.125, 0.64), Word("a"), Word("lot"), Word("after"),
                                 Word("class", 0.97, 1.0)))
        final = {"transcription": [{"text": "class", "offsets": {"from": 970, "to": 1003}}]}
        self.assertEqual(parse_cpp_transcription(final, 1.003)[1], (Word("class", 0.97, 1.003),))

    def test_normal_routes_use_injected_engines(self):
        with TemporaryDirectory() as temporary:
            local = Path(temporary)
            with running_server(local / "test.sqlite3", local_directory=local,
                                factory="test_speech_providers:create_injected_speech_app") as port:
                _, article = request(port, "POST", "/api/articles", {"title": "Injected", "body": SAMPLE})
                status, report = post_recording(port, article, recording_fixture(3))
                self.assertEqual(status, 201)
                self.assertEqual(report["asr"]["engine"], "replacement-asr")
                self.assertEqual(report["pause_analysis"]["basis"], "replacement-vad")
                demo = f"/api/articles/{article['article_id']}/versions/{article['version_id']}/retry-segments/0/demo"
                self.assertEqual(raw_request(port, "GET", demo)[2], recording_fixture(1))

    def test_faster_whisper_discards_a_model_changed_during_loading(self):
        from server.asr import AsrUnavailable, LocalAsr

        with TemporaryDirectory() as temporary:
            weights = Path(temporary)
            for filename in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json"):
                (weights / filename).write_bytes(b"initial")
            engine = LocalAsr(weights)

            def changing_model(*args, **kwargs):
                (weights / "model.bin").write_bytes(b"updated model")
                return object()

            with patch("faster_whisper.WhisperModel", side_effect=changing_model):
                with self.assertRaisesRegex(AsrUnavailable, "加载期间"):
                    engine._load()
            self.assertIsNone(engine._model)
            with patch("faster_whisper.WhisperModel", return_value=object()):
                engine._load()
            self.assertEqual(engine._identity["weights_sha256"], sha256(b"updated model").hexdigest())

    def test_whisper_cpp_refreshes_provenance_after_a_runtime_dll_change(self):
        from server.whisper_cpp import WhisperCppAsr

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            executable = folder / "whisper-cli.exe"
            weights = folder / "ggml-fixture.bin"
            runtime = folder / "ggml-cpu-x64.dll"
            wav = folder / "reading.wav"
            wav.write_bytes(recording_fixture(1))
            for path in (executable, weights, runtime):
                path.write_bytes(b"initial")
            configured_path = Mock(spec=Path)
            configured_path.resolve.return_value = executable
            configured_path.parent = folder / "unrelated-path"
            engine = WhisperCppAsr(configured_path, weights)

            def run(path, *arguments, timeout):
                self.assertEqual(path, executable)
                if arguments == ("--version",):
                    return "whisper.cpp mock version"
                result = {"transcription": [{"text": "read", "offsets": {"from": 100, "to": 300}}]}
                Path(arguments[-1]).with_suffix(".json").write_text(json.dumps(result), encoding="utf-8")
                return ""

            with patch.object(engine, "_run", side_effect=run):
                first = engine.transcribe(wav)
                runtime.write_bytes(b"updated runtime")
                second = engine.transcribe(wav)
            self.assertEqual(first.engine["runtime_sha256"], {runtime.name: sha256(b"initial").hexdigest()})
            self.assertEqual(second.engine["runtime_sha256"], {runtime.name: sha256(b"updated runtime").hexdigest()})
