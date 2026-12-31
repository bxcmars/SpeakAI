"""Run the frozen, optional review path outside the scoring process."""
import json
import os
from pathlib import Path
import subprocess
from threading import Lock

_busy = Lock()


def review(local, audio, text, report):
    start = report.get("start_offset") or 0
    end = report.get("end_offset") if report.get("end_offset") is not None else len(text)
    if not 0 <= start < end <= len(text) or not report.get("word_timings"):
        return []
    python = local / "cache/E032/venv/Scripts/python.exe"
    # Another tab may already be analyzing a recording. Serialize GPU use.
    if not _busy.acquire(timeout=125):
        raise RuntimeError("review busy")
    try:
        env = dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1", PYTHONUTF8="1",
                   NUMBA_CACHE_DIR=str(local / "cache/edit-review"), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        result = subprocess.run(
            [str(python), "-B", "-m", "server.edit_worker", str(local.resolve()), str(audio.resolve())],
            cwd=Path(__file__).resolve().parents[1], env=env, timeout=120, check=True,
            input=json.dumps(text[start:end]).encode(), stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        items = json.loads(result.stdout)
        for item in items:
            item["start"] += start
            item["end"] += start
        return items
    finally:
        _busy.release()
