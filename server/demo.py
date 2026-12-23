"""Generate and cache demonstrations with the local Kokoro model."""

from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal
import wave


DemoVoice = Literal["american", "british"]
DEFAULT_DEMO_VOICE: DemoVoice = "american"
_VOICES = {
    "american": ("af_heart", "en-us"),
    "british": ("bf_emma", "en-gb"),
}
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
            "speed": _SPEED,
            "format_version": 1,
        }

    def wav_for(self, text: str, *, voice: DemoVoice = DEFAULT_DEMO_VOICE) -> Path:
        text = text.strip()
        speaker, language = _VOICES[voice]
        with self._lock:
            stamp = self._asset_stamp()
            if stamp != self._asset_state:
                self._signature = self._identify_engine()
                self._verify_assets(stamp)
                self._model = None
                self._asset_state = stamp
            signature = {**self._signature, "voice": speaker, "language": language}
            cache_key = json.dumps([signature, text], sort_keys=True, ensure_ascii=False)
            path = self._audio_dir / f"{sha256(cache_key.encode('utf-8')).hexdigest()}.wav"
            if not path.is_file():
                wav = self._synthesize(text) if voice == DEFAULT_DEMO_VOICE else self._synthesize(text, voice=voice)
                self._verify_assets(stamp)
                self._save_wav(path, wav)
            return path

    def _synthesize(self, text: str, *, voice: DemoVoice = DEFAULT_DEMO_VOICE) -> bytes:
        import numpy as np
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        if self._model is None:
            weights, voices = map(str, self._model_files)
            session = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
            self._model = Kokoro.from_session(session, voices)
        speaker, language = _VOICES[voice]
        samples, rate = self._model.create(text, voice=speaker, speed=_SPEED, lang=language)
        if not samples.size:
            raise ValueError("文本未生成可播放的音频。")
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


def continuous_wav(path: Path) -> bytes:
    """Shorten only quiet trailing padding. Keep the original word time origin."""
    import numpy as np

    raw = path.read_bytes()
    with wave.open(BytesIO(raw), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            return raw
        rate = wav.getframerate()
        pcm = wav.readframes(wav.getnframes())
    samples = np.frombuffer(pcm, dtype="<i2")
    tail = samples[-int(rate * .35):]
    audible = np.flatnonzero((tail > 100) | (tail < -100))
    if not audible.size:
        return raw
    padding = len(tail) - int(audible[-1]) - 1
    trim = min(int(rate * .215), padding - int(rate * .055))
    if trim < int(rate * .03):
        return raw
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm[:-2 * trim])
    return output.getvalue()
