"""Run the HuPER review path and persist successful results outside the scoring process."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from threading import Lock

_busy = Lock()


def _key(local, audio, text, version, start, end):
    # Worker source includes the pinned model and lexicon hashes. Avoid reading
    # the 1.26 GB weights on cache hits, including after a system restart.
    model = local / "acoustic-research/HuPER-20261224/huper_recognizer"
    digest = sha256(Path(__file__).with_name("edit_worker.py").read_bytes())
    for asset in (model / "model.safetensors", local / "models/pronunciation/mfa/english_us_arpa.dict"):
        if asset.is_file():
            stat = asset.stat()
            digest.update(f"{stat.st_size}:{stat.st_mtime_ns};".encode())
    for config in sorted(model.glob("*.json")):
        digest.update(config.name.encode())
        digest.update(sha256(config.read_bytes()).digest())
    digest.update(sha256(audio.read_bytes()).digest())
    digest.update(json.dumps([1, version, start, end, text]).encode())
    return digest.hexdigest()


def _valid(items, length):
    if not isinstance(items, list) or len(items) > 3:
        return False
    for item in items:
        if not isinstance(item, dict) or set(item) != {"start", "end", "seconds"}:
            return False
        a, b, times = item["start"], item["end"], item["seconds"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= length:
            return False
        if not (isinstance(times, list) and len(times) == 2
                and all(type(t) in (float, int) and 0 <= t <= 90 for t in times)
                and times[0] < times[1]):
            return False
    return True


def _cached(path, key, length):
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if isinstance(record, dict) and record.get("key") == key and _valid(record.get("items"), length):
        return record["items"]
    return None


def review(local, audio, text, report, *, cache_only=False):
    start = report.get("start_offset") or 0
    end = report.get("end_offset") if report.get("end_offset") is not None else len(text)
    if not 0 <= start < end <= len(text) or not report.get("word_timings"):
        return []
    key = _key(local, audio, text, report.get("version_id"), start, end)
    path = audio.with_name("huper.json")
    items = _cached(path, key, end - start)
    if items is None and cache_only:
        return None
    if items is None:
        items = _analyze(local, audio, text[start:end], path, key)
    return [dict(item, start=item["start"] + start, end=item["end"] + start) for item in items]


def _analyze(local, audio, selection, path, key):
    python = local / "cache/E032/venv/Scripts/python.exe"
    # Another tab may already be analyzing a recording. Serialize GPU use.
    if not _busy.acquire(timeout=125):
        raise RuntimeError("review busy")
    try:
        # A concurrent request may have finished while we waited.
        items = _cached(path, key, len(selection))
        if items is not None:
            return items
        env = dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1", PYTHONUTF8="1",
                   NUMBA_CACHE_DIR=str(local / "cache/edit-review"), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        result = subprocess.run(
            [str(python), "-B", "-m", "server.edit_worker", str(local.resolve()), str(audio.resolve())],
            cwd=Path(__file__).resolve().parents[1], env=env, timeout=120, check=True,
            input=json.dumps(selection).encode(), stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        items = json.loads(result.stdout)
        if not _valid(items, len(selection)):
            raise ValueError("invalid HuPER review")
        temp = path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps({"key": key, "items": items}), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return items
    finally:
        _busy.release()
