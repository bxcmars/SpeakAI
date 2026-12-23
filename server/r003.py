"""Local R003 adapters. Keep model outputs separate from user-selected app scores."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

from .asr import TOKEN
from .text import article_segments

_lock = Lock()
SHORT = "R003.9"
PASSAGE = "R003.44"


def predict(root, audio, text, engine, version):
    lab = root / "acoustic-research/R003"
    python = root / "cache/E032/venv/Scripts/python.exe"
    script = lab / ("runtime9/coach.py" if engine == SHORT else "passage44.py")
    if not python.is_file() or not script.is_file():
        return {"status": "missing_model"}
    with TemporaryDirectory(dir=root) as tmp:
        ref = Path(tmp) / "reference.txt"
        ref.write_text(text, encoding="utf-8")
        args = (["--wav", audio, "--text=" + text] if engine == SHORT else
                ["assess", "--wav", audio, "--text-file", ref, "--version", str(version)])
        run = subprocess.run([python, "-B", "-X", "utf8", script, *args], cwd=root.parent,
                             capture_output=True, timeout=1800, check=True,
                             env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"})
    raw = json.loads(run.stdout)
    if engine == SHORT:
        if raw.get("model") != "speakai-en-" + SHORT or raw.get("state") != "research_only":
            return {"status": "withheld", "reason": raw.get("reason")}
        score = raw["research_score"]
        details = {"replay": [{"word": w["word"], "seconds": w["replay_seconds"]}
                              for w in raw["word_evidence"] if w["suggest_replay"]]}
    else:
        data = raw["estimate"]
        if data["version"] != PASSAGE or data["state"] != "estimated_research_only":
            return {"status": "withheld", "reason": data["state"]}
        score = data["experimental_estimate"]
        details = {"coverage": [data["scope"]["modeled"], data["scope"]["reference"]],
                   "warnings": data["warnings"], "params": data["params_sha256"],
                   "dimensions": {k: data["dimensions"][k] for k in
                                  ("accuracy", "completion", "fluency", "prosody")}}
    if type(score) not in (int, float) or not 0 <= score <= 100:
        return {"status": "withheld"}
    return {"status": "ready", "reference_score": score, **details}


def assessment(root, audio, report, body, official=None):
    if not audio.is_file():
        return {"status": "missing_audio"}
    if report["scope"] == "sentence":
        start, end = report["start_offset"], report["end_offset"]
        if not 0 <= start < end <= len(body):
            return {"status": "withheld"}
    elif report["scope"] == "article":
        start, end = 0, len(body)
    else:
        return {"status": "withheld"}
    text = body[start:end].strip()
    single = sum(kind == "sentence" for kind, *_ in article_segments(text)) == 1
    engine = SHORT if single and 3 <= len(TOKEN.findall(text)) <= 10 else PASSAGE
    meta = {"engine": engine, "attempt_id": report["attempt_id"], "version_id": report["version_id"],
            "range": [start, end], "rubric": "r003-user-v1", "official_score": None}
    path = audio.with_name("r003.json")
    if not _lock.acquire(blocking=False):
        return meta | {"status": "busy"}
    try:
        if official is None and not path.exists():
            return meta | {"status": "idle"}
        key = sha256(audio.read_bytes() + text.encode() + json.dumps(meta).encode()).hexdigest()
        saved = json.loads(path.read_bytes()) if path.exists() else {}
        if saved.get("key") != key:
            if official is None:
                return meta | {"status": "idle"}
            result = predict(root, audio, text, engine, report["version_id"])
            if result["status"] != "ready":
                return meta | result
            saved = meta | result | {"key": key}
        if official is not None:
            saved["official_score"] = saved["reference_score"] if official else None
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(saved, allow_nan=False), encoding="utf-8")
            temp.replace(path)
        return saved
    finally:
        _lock.release()
