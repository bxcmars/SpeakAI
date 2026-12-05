"""Offline audio decoding and English transcription for saved readings."""

from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import version
from io import BytesIO
from itertools import chain
from math import ceil, floor
from pathlib import Path
import re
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
    """The offline ASR files are missing."""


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


def _timed_tokens(text: str, start: float | None = None, end: float | None = None) -> list[Word]:
    tokens = TOKEN.findall(text)
    if len(tokens) == 1:
        return [Word(normalize_token(tokens[0]), start, end)]
    return [Word(normalize_token(token)) for token in tokens]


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

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
            if not (self.directory / name).is_file():
                raise AsrUnavailable(f"缺少本机转写文件 {name}。请检查 {self.directory}。")
        with (self.directory / "model.bin").open("rb") as weights:
            digest = file_digest(weights, "sha256").hexdigest()
        self._identity = {
            "engine": "faster-whisper", "version": version("faster-whisper"),
            "ctranslate2": version("ctranslate2"), "weights_sha256": digest,
            "model": "base.en", "device": "cpu", "compute_type": "float32", "beam_size": 5,
        }
        self._model = WhisperModel(str(self.directory), device="cpu", compute_type="float32",
                                   cpu_threads=4, local_files_only=True)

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
                    words.extend(_timed_tokens(word.word, float(word.start), float(word.end)))
            else:
                words.extend(_timed_tokens(segment.text))
        if not words:
            raise RecordingError("未检测到可转写的英语，请回听原录音后重录。")
        text = " ".join(segment.text.strip() for segment in segments)
        return Transcription(text, tuple(words), self._identity)
