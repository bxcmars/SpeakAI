"""The pinned, offline Pronunciada process used by shadow assessment."""

from hashlib import file_digest
from importlib.metadata import version
import json
from math import inf, log10
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from threading import Thread
from time import perf_counter, process_time

from .asr import RATE, read_pcm_samples


MODEL = "zipa-small-crctc-500k"
PRECISION = "fp16"
RELEASE = "1.3.0"
SHA256 = "d45770f69fe348cb60ffd3a6ce797d041ffeed83b939c480e0585ed8e3e4474d"
IDENTITY = {"engine": "pronunciada", "engine_version": RELEASE, "backbone": MODEL, "sha256": SHA256,
            "precision": PRECISION, "device": "cpu", "threads": 2, "strictness": .5}


def native_interval(item):
    if not isinstance(item, dict):
        return None
    start, stop = item.get("start"), item.get("end")
    if all(type(value) in (int, float) for value in (start, stop)) and 0 <= start <= stop < inf:
        return [start, stop]
    return None


def valid_native_timing(words, duration):
    """Check that the frame-aligned report fits the recorded duration and word windows."""
    if not isinstance(words, list) or not words or type(duration) not in (int, float) or not 0 < duration < inf:
        return None
    previous = 0
    for word in words:
        span = native_interval(word)
        if span is None or span[0] < previous - .021 or span[1] > duration + .021:
            return False
        previous = span[1]
        phones = word.get("phones", [])
        if not isinstance(phones, list):
            return False
        for candidate in phones:
            phone = native_interval(candidate)
            if phone is None or phone[0] < max(0, span[0] - .021) or phone[1] > min(duration, span[1]) + .021:
                return False
    return True


class ModelUnavailable(RuntimeError):
    pass


class PronunciadaProvider:
    """Exchange JSON lines with one process. The owning task queue serializes requests."""

    def __init__(self, cache: Path, timeout=120):
        self.cache = cache.resolve()
        self.timeout = timeout
        self._process = None
        self._lines = None

    def _start(self):
        environment = {name: value for name, value in os.environ.items() if not name.startswith("PRONUNCIADA_")}
        overlay = self.cache / "site"
        if overlay.is_dir():
            environment["PYTHONPATH"] = str(overlay)
        environment.update(PRONUNCIADA_CACHE=str(self.cache), PRONUNCIADA_KEEP_DOWNLOAD="1", PYTHONIOENCODING="utf-8")
        self._process = subprocess.Popen([sys.executable, "-B", "-u", "-m", __name__],
                                         cwd=Path(__file__).resolve().parents[1], env=environment,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._lines = SimpleQueue()
        Thread(target=_read_lines, args=(self._process.stdout, self._lines), daemon=True).start()

    def score(self, path: Path, probes: list[dict]) -> dict:
        try:
            if self._process is None or self._process.poll() is not None:
                self.close()
                self._start()
            request = {"path": str(path.resolve()), "probes": probes}
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
            line = self._lines.get(timeout=self.timeout)
            if line is None:
                raise ModelUnavailable("worker_exited")
            response = json.loads(line)
        except (OSError, Empty, ValueError) as error:
            self.close()
            raise ModelUnavailable("worker_timeout" if isinstance(error, Empty) else "worker_io_error") from error
        except ModelUnavailable:
            self.close()
            raise
        if "error" in response:
            self.close()
            raise ModelUnavailable(response["error"])
        return response

    def close(self):
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


def _read_lines(source, target):
    try:
        for line in source:
            target.put(line)
    except (OSError, ValueError):
        pass
    finally:
        target.put(None)


def _block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
        raise RuntimeError("Pronunciada worker requires a prepared local cache")


def _scorer():
    if version("pronunciada") != RELEASE:
        raise ValueError("unsupported_version")
    asset = Path(os.environ["PRONUNCIADA_CACHE"]) / "models" / MODEL / "model.fp16.onnx"
    with asset.open("rb") as content:
        if file_digest(content, "sha256").hexdigest() != SHA256:
            raise ValueError("weight_hash_mismatch")
    from pronunciada import Scorer

    return Scorer("en", model=MODEL, precision=PRECISION, threads=IDENTITY["threads"],
                  strictness=IDENTITY["strictness"], cache_size=0)


def _resource_snapshot():
    try:
        import psutil
    except ImportError:
        return {}
    memory = psutil.Process().memory_info()
    return {"rss_bytes": memory.rss, "peak_rss_bytes": getattr(memory, "peak_wset", memory.rss)}


def _model_response(scorer, request):
    import numpy as np

    samples = read_pcm_samples(Path(request["path"]))
    results = []
    for probe in request["probes"]:
        clip = samples[probe["start_sample"]:probe["end_sample"]]
        if not len(clip):
            results.append({"error": "empty_audio_window"})
            continue
        started, cpu_started = perf_counter(), process_time()
        level = float(np.sqrt(np.mean(clip ** 2)))
        try:
            raw = scorer.score((clip, RATE), probe["text"]).to_dict()
            results.append({"raw": raw, "timings": {"elapsed_seconds": perf_counter() - started,
                            "cpu_seconds": process_time() - cpu_started, **_resource_snapshot()},
                            "audio": {"rms_dbfs": 20 * log10(level) if level else None,
                                      "duration_seconds": len(clip) / RATE}})
        except Exception as error:
            print(f"Pronunciada probe failed: {type(error).__name__}", file=sys.stderr)
            results.append({"error": type(error).__name__})
    return results


def _json_scalar(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Unsupported model output: {type(value).__name__}")


def _worker():
    sys.addaudithook(_block_network)
    scorer = None
    for line in sys.stdin:
        try:
            load_seconds = None
            if scorer is None:
                started = perf_counter()
                scorer = _scorer()
                load_seconds = perf_counter() - started
            response = {"probes": _model_response(scorer, json.loads(line)), "model_load_seconds": load_seconds}
            print(json.dumps(response, default=_json_scalar, allow_nan=False), flush=True)
        except Exception as error:
            print(f"Pronunciada request failed: {type(error).__name__}", file=sys.stderr)
            reason = str(error) if str(error) in {"unsupported_version", "weight_hash_mismatch"} else type(error).__name__
            print(json.dumps({"error": reason}), flush=True)


if __name__ == "__main__":
    _worker()
