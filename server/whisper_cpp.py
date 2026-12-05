"""Adapter for the locally installed whisper.cpp CPU command-line engine."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

from .asr import (AsrUnavailable, RATE, RecordingError, Transcription, Word, model_asset_hash,
                  model_asset_stamp, read_pcm_samples, timed_tokens)


def parse_cpp_transcription(payload: dict, duration: float) -> tuple[str, tuple[Word, ...]]:
    sections, words = [], []
    for chunk in payload["transcription"]:
        text = chunk["text"].strip()
        if not text:
            continue
        sections.append(text)
        offsets = chunk.get("offsets") or {}
        start, end = offsets.get("from"), offsets.get("to")
        if type(start) is int and type(end) is int and 0 <= start < end and end / 1000 <= duration:
            words.extend(timed_tokens(text, start / 1000, end / 1000))
        else:
            words.extend(timed_tokens(text))
    return " ".join(sections), tuple(words)


class WhisperCppAsr:
    def __init__(self, executable: Path, weights: Path):
        self.executable = executable
        self.weights = weights
        self._lock = Lock()
        self._stamp = None
        self._identity = None

    def _assets(self) -> tuple[Path, ...]:
        executable = self.executable.resolve()
        runtime = sorted(path for path in executable.parent.glob("*.dll")
                         if path.name.lower() in {"whisper.dll", "ggml.dll"} or path.name.lower().startswith("ggml-"))
        return executable, self.weights.resolve(), *runtime

    def _run(self, executable: Path, *arguments: str, timeout: int) -> str:
        try:
            process = subprocess.run([str(executable), *arguments], capture_output=True,
                                     encoding="utf-8", errors="replace", timeout=timeout, check=True,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as error:
            raise AsrUnavailable("本机 whisper.cpp 转写超时，请缩短录音后重试。") from error
        except (OSError, subprocess.CalledProcessError) as error:
            raise AsrUnavailable("本机 whisper.cpp 无法运行，请核对 CLI、DLL 和模型文件。") from error
        return (process.stdout or process.stderr).strip()

    def _identify(self, executable: Path, weights: Path, runtime: tuple[Path, ...]) -> dict:
        reported_version = self._run(executable, "--version", timeout=10)
        if not reported_version:
            raise AsrUnavailable("本机 whisper.cpp CLI 没有返回版本信息。")
        return {
            "engine": "whisper.cpp", "version": reported_version.splitlines()[0],
            "model": weights.stem.removeprefix("ggml-"), "weights_sha256": model_asset_hash(weights),
            "cli_sha256": model_asset_hash(executable),
            "runtime_sha256": {path.name: model_asset_hash(path) for path in runtime},
            "device": "cpu", "language": "en", "beam_size": 5, "threads": 4,
            "word_timing": "whisper_cpp_experimental_word_split",
        }

    def transcribe(self, wav: Path) -> Transcription:
        samples = read_pcm_samples(wav)
        if not samples.any():
            raise RecordingError("录音没有声音，请检查麦克风后重录。")
        with self._lock, TemporaryDirectory(prefix=".whisper-cpp-", dir=wav.parent) as directory:
            assets = self._assets()
            executable, weights, *runtime = assets
            stamp = model_asset_stamp(assets)
            try:
                identity = self._identify(executable, weights, tuple(runtime)) if stamp != self._stamp else self._identity
                output = Path(directory) / "transcription"
                self._run(executable, "-m", str(weights), "-f", str(wav.resolve()), "-l", "en", "-t", "4",
                          "-bs", "5", "-ng", "-nf", "-mc", "0", "-ml", "1", "-sow", "-oj", "-of",
                          str(output.resolve()), timeout=180)
                if model_asset_stamp(self._assets()) != stamp:
                    raise AsrUnavailable("whisper.cpp 文件在转写期间发生变动，请等待文件准备完成后重试。")
                payload = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
                text, words = parse_cpp_transcription(payload, len(samples) / RATE)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                raise AsrUnavailable("无法读取 whisper.cpp 转写结果，请核对本机 CLI 与模型版本。") from error
            self._stamp, self._identity = stamp, identity
        if not words:
            raise RecordingError("未检测到可转写的英语，请回听原录音后重录。")
        return Transcription(text, words, identity)
