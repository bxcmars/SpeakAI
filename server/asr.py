"""Offline audio decoding and English transcription for saved readings."""

from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import version
from io import BytesIO
from itertools import chain
from math import ceil, floor
from pathlib import Path
import re
from stat import S_ISREG
from threading import Lock
from typing import BinaryIO
from unicodedata import normalize
import wave


RATE = 16_000
MAX_SECONDS = 120
MAX_BYTES = 25 * 1024 * 1024
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


class RecordingError(ValueError):
    """The submitted recording or reading scope cannot be assessed."""


class AsrUnavailable(RuntimeError):
    """The configured offline ASR engine cannot run."""


@dataclass(frozen=True)
class Word:
    text: str
    start: float | None = None
    end: float | None = None

    def has_interval(self, duration: float) -> bool:
        return self.start is not None and self.end is not None and 0 <= self.start < self.end <= duration


@dataclass(frozen=True)
class Transcription:
    text: str
    words: tuple[Word, ...]
    engine: dict


def normalize_token(text: str) -> str:
    return normalize("NFKC", text).casefold().replace("’", "'")


def timed_tokens(text: str, start: float | None = None, end: float | None = None) -> list[Word]:
    tokens = TOKEN.findall(text)
    if len(tokens) == 1:
        return [Word(normalize_token(tokens[0]), start, end)]
    return [Word(normalize_token(token)) for token in tokens]


def model_asset_stamp(paths: tuple[Path, ...]) -> tuple:
    stamp = []
    for path in paths:
        try:
            info = path.stat()
        except OSError as error:
            raise AsrUnavailable(f"无法读取本机转写文件 {path}。") from error
        if not S_ISREG(info.st_mode) or info.st_size == 0:
            raise AsrUnavailable(f"本机转写文件不可用：{path}。")
        stamp.append((path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(stamp)


def model_asset_hash(path: Path) -> str:
    try:
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()
    except OSError as error:
        raise AsrUnavailable(f"无法读取本机转写文件 {path}。") from error


def _container(header: bytes) -> tuple[str, str]:
    if header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE":
        return "wav", "wav"
    if header[4:8] == b"ftyp":
        return "mov", "m4a"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska", "webm"
    if header.startswith(b"OggS"):
        return "ogg", "ogg"
    raise RecordingError("无法识别录音格式。请提交 WAV、M4A、WebM 或 Ogg 录音。")


def save_recording(source: BinaryIO, directory: Path) -> float:
    import av

    container_format, suffix = _container(source.read(12))
    source.seek(0)
    original = directory / f"original.{suffix}"
    total = 0
    with original.open("wb") as output:
        while chunk := source.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_BYTES:
                raise RecordingError("录音文件超过 25 MiB，请缩短录音后再提交。")
            output.write(chunk)

    samples = 0
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    try:
        with av.open(str(original), mode="r", format=container_format) as container:
            if len(container.streams.audio) != 1 or container.streams.video:
                raise RecordingError("请提交只有一条音轨的录音。")
            with wave.open(str(directory / "reading.wav"), "wb") as pcm:
                pcm.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                for frame in chain(container.decode(audio=0), (None,)):
                    if frame is not None:
                        frame.pts = None
                    for converted in resampler.resample(frame):
                        samples += converted.samples
                        if samples > MAX_SECONDS * RATE:
                            raise RecordingError(f"首读录音最多 {MAX_SECONDS} 秒，请缩短后再提交。")
                        pcm.writeframesraw(converted.to_ndarray().astype("<i2", copy=False).tobytes())
    except av.error.FFmpegError as error:
        raise RecordingError("录音无法解码，请重新录制后提交。") from error
    if samples == 0:
        raise RecordingError("录音没有可播放的采样，请重新录制。")
    return samples / RATE


def _clip_samples(full: wave.Wave_read, first: int, last: int) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as clip:
        full.setpos(first)
        clip.setparams(full.getparams())
        clip.writeframes(full.readframes(min(full.getnframes(), last) - first))
    return output.getvalue()


def clip_recording(path: Path, start_seconds: float, end_seconds: float) -> bytes:
    with wave.open(str(path), "rb") as full:
        rate = full.getframerate()
        return _clip_samples(full, floor(start_seconds * rate), ceil(end_seconds * rate))


def clip_recording_samples(path: Path, start_sample: int, end_sample: int) -> bytes:
    with wave.open(str(path), "rb") as full:
        return _clip_samples(full, start_sample, end_sample)


def read_pcm_samples(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


class LocalAsr:
    def __init__(self, directory: Path):
        self.directory = directory
        self._lock = Lock()
        self._model = None
        self._identity = None

    def _assets(self) -> tuple[Path, ...]:
        required = ("model.bin", "config.json", "tokenizer.json")
        optional = ("vocabulary.txt", "vocabulary.json", "preprocessor_config.json")
        available = tuple(name for name in optional if (self.directory / name).is_file())
        if not any(name.startswith("vocabulary.") for name in available):
            raise AsrUnavailable(f"缺少本机转写词表 vocabulary.txt 或 vocabulary.json。请检查 {self.directory}。")
        return tuple(self.directory / name for name in (*required, *available))

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        files = self._assets()
        before = model_asset_stamp(files)
        assets = {path.name: model_asset_hash(path) for path in files}
        try:
            model = WhisperModel(str(self.directory), device="cpu", compute_type="float32",
                                 cpu_threads=4, local_files_only=True)
        except (OSError, ValueError, RuntimeError) as error:
            raise AsrUnavailable(f"无法加载 faster-whisper 模型，请检查 {self.directory} 中的 CTranslate2 文件。") from error
        if model_asset_stamp(self._assets()) != before:
            raise AsrUnavailable("faster-whisper 文件在加载期间发生变动，请等待文件准备完成后重试。")
        self._identity = {
            "engine": "faster-whisper", "version": version("faster-whisper"),
            "ctranslate2": version("ctranslate2"), "weights_sha256": assets["model.bin"], "assets_sha256": assets,
            "model": self.directory.name.removeprefix("faster-whisper-"),
            "device": "cpu", "compute_type": "float32", "beam_size": 5, "threads": 4,
            "language": "en", "word_timing": "faster_whisper_word_timestamps",
        }
        self._model = model

    def transcribe(self, wav: Path) -> Transcription:
        samples = read_pcm_samples(wav)
        if not samples.any():
            raise RecordingError("录音没有声音，请检查麦克风后重录。")
        with self._lock:
            if self._model is None:
                self._load()
            stream, _ = self._model.transcribe(samples, language="en", beam_size=5, temperature=0.0,
                                               word_timestamps=True, vad_filter=False,
                                               condition_on_previous_text=False)
            segments = list(stream)
        words = []
        for segment in segments:
            if segment.words:
                for word in segment.words:
                    words.extend(timed_tokens(word.word, float(word.start), float(word.end)))
            else:
                words.extend(timed_tokens(segment.text))
        if not words:
            raise RecordingError("未检测到可转写的英语，请回听原录音后重录。")
        text = " ".join(segment.text.strip() for segment in segments)
        return Transcription(text, tuple(words), self._identity)
