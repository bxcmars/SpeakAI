"""Offline Parakeet TDT English transcription using the verified R003 int8 bundle."""
import json
import math
import sys
from pathlib import Path
from threading import Lock

from .asr import (RATE, AsrUnavailable, RecordingError, Transcription, model_asset_hash,
                  model_asset_stamp, read_pcm_samples, timed_tokens)

INVENTORY = "3063c0bac631441ac6c6de4948971a52645a39c99d3d842ee6331411b94b4a34"
MODEL = "parakeet-tdt-0.6b-v2"
_import_lock = Lock()


def word_times(pieces, starts, duration):
    """Join SentencePiece fragments. TDT supplies starts, not measured word ends."""
    if (len(pieces) != len(starts)
            or any(not math.isfinite(t) or not 0 <= t < duration for t in starts)
            or any(b < a for a, b in zip(starts, starts[1:]))):
        return []
    words = []
    current = ""
    first = end = None
    for i, (piece, start) in enumerate(zip(pieces, starts)):
        if current and piece.startswith(("▁", " ", "|")):
            words.extend(timed_tokens(current, first, end))
            current = ""
        part = piece.lstrip("▁ |")
        if not part:
            continue
        if not current:
            first = max(0., start)
        current += part
        following = starts[i+1] if i+1 < len(starts) else start + .30
        end = min(duration, max(start + .02, min(start + .46, following)))
    if current:
        words.extend(timed_tokens(current, first, end))
    return words


class ParakeetAsr:
    def __init__(self, directory: Path):
        self.directory = directory
        self._lock = Lock()
        self._model = None

    def _load(self):
        directory = self.directory.resolve()
        manifest = directory / "inventory.json"
        if model_asset_hash(manifest) != INVENTORY:
            raise AsrUnavailable("Parakeet 本机资源清单不匹配。")
        assets = json.loads(manifest.read_bytes())
        files = tuple(directory / name for name in assets)
        before = model_asset_stamp(files)
        for name, digest in assets.items():
            if model_asset_hash(directory / name) != digest:
                raise AsrUnavailable("Parakeet 本机文件校验失败 " + name)
        with _import_lock:
            sys.path.insert(0, str(directory))
            try:
                import sherpa_onnx as so
            finally:
                sys.path.remove(str(directory))
        if Path(so.__file__).resolve().parent != directory / "sherpa_onnx":
            raise AsrUnavailable("已加载其他版本的 sherpa-onnx，请重启服务。")
        model = so.OfflineRecognizer.from_transducer(
            encoder=str(directory / "encoder.int8.onnx"), decoder=str(directory / "decoder.int8.onnx"),
            joiner=str(directory / "joiner.int8.onnx"), tokens=str(directory / "tokens.txt"),
            model_type="nemo_transducer", num_threads=4, decoding_method="greedy_search")
        if model_asset_stamp(files) != before:
            raise AsrUnavailable("Parakeet 加载期间文件发生变化。")
        self._identity = dict(engine="parakeet", version=so.__version__, model=MODEL, device="cpu",
                              compute_type="int8", language="en", threads=4, decoding="greedy_search",
                              weights_sha256=INVENTORY, word_timing="tdt_token_start_estimated_end_v1")
        self._model = model

    def transcribe(self, wav: Path) -> Transcription:
        samples = read_pcm_samples(wav)
        if not samples.any():
            raise RecordingError("录音没有声音，请检查麦克风后重录。")
        with self._lock:
            try:
                if self._model is None:
                    self._load()
                stream = self._model.create_stream()
                stream.accept_waveform(RATE, samples)
                self._model.decode_stream(stream)
                result = stream.result
                text = result.text.strip()
                words = word_times(result.tokens, result.timestamps, len(samples) / RATE)
            except AsrUnavailable:
                raise
            except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
                raise AsrUnavailable("Parakeet 转写失败，请检查本机模型和运行库。") from exc
        if not words:
            words = timed_tokens(text)
        if not words:
            raise RecordingError("未检测到可转写的英语，请回听原录音后重录。")
        return Transcription(text, tuple(words), self._identity)
