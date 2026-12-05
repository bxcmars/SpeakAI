"""Generate and cache sentence demonstrations with the local Kokoro model."""

from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import wave


_VOICE = "af_heart"
_LANGUAGE = "en-us"
_SPEED = 1.0


class DemoUnavailable(RuntimeError):
    """The local model files are unavailable or changed during a request."""


class DemoAudio:
    def __init__(self, kokoro_dir: Path, audio_dir: Path):
        self._model_files = (kokoro_dir / "kokoro-v1.0.onnx", kokoro_dir / "voices-v1.0.bin")
        self._audio_dir = audio_dir
        self._lock = Lock()
        self._asset_state = None
        self._signature = None
        self._model = None

    def _asset_stamp(self) -> tuple:
        stamp = []
        for path in self._model_files:
            try:
                info = path.stat()
            except FileNotFoundError as error:
                message = f"缺少本机示范模型文件 {path.name}。请检查 {path.parent}。"
                raise DemoUnavailable(message) from error
            stamp.append((info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        return tuple(stamp)

    def _verify_assets(self, expected: tuple) -> None:
        if self._asset_stamp() != expected:
            self._asset_state = None
            raise DemoUnavailable("示范模型文件在请求期间有变动。请等待文件准备完成后重试。")

    def _identify_engine(self) -> dict:
        assets = {}
        for path in self._model_files:
            with path.open("rb") as source:
                assets[path.name] = file_digest(source, "sha256").hexdigest()
        return {
            "packages": {
                name: version(name)
                for name in ("kokoro-onnx", "onnxruntime", "phonemizer", "espeakng-loader")
            },
            "assets": assets,
            "device": "cpu",
            "voice": _VOICE,
            "language": _LANGUAGE,
            "speed": _SPEED,
            "format_version": 1,
        }

    def wav_for(self, sentence: str) -> Path:
        text = sentence.strip()
        with self._lock:
            stamp = self._asset_stamp()
            if stamp != self._asset_state:
                self._signature = self._identify_engine()
                self._verify_assets(stamp)
                self._model = None
                self._asset_state = stamp
            cache_key = json.dumps([self._signature, text], sort_keys=True, ensure_ascii=False)
            path = self._audio_dir / f"{sha256(cache_key.encode('utf-8')).hexdigest()}.wav"
            if not path.is_file():
                wav = self._synthesize(text)
                self._verify_assets(stamp)
                self._save_wav(path, wav)
            return path

    def _synthesize(self, text: str) -> bytes:
        import numpy as np
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        if self._model is None:
            weights, voices = map(str, self._model_files)
            session = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
            self._model = Kokoro.from_session(session, voices)
        samples, rate = self._model.create(text, voice=_VOICE, speed=_SPEED, lang=_LANGUAGE)
        if not samples.size:
            raise ValueError("句子未生成可播放的音频。")
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        buffer = BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            audio.writeframes(pcm)
        return buffer.getvalue()

    def _save_wav(self, destination: Path, wav: bytes) -> None:
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        output = NamedTemporaryFile(dir=self._audio_dir, suffix=".tmp", delete=False)
        temporary_path = Path(output.name)
        try:
            with output:
                output.write(wav)
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
