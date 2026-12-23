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


def replay_cues(words, duration=None):
    cues = []
    for word in words:
        if not isinstance(word, dict) or word.get("suggest_replay") is not True:
            continue
        seconds = word.get("replay_seconds")
        if not (isinstance(word.get("word"), str) and word["word"].strip()
                and isinstance(seconds, list) and len(seconds) == 2
                and all(type(t) in (float, int) for t in seconds)
                and 0 <= seconds[0] < seconds[1] < float("inf")):
            continue
        a, b = seconds
        if duration is not None:
            if b > duration:
                continue
            # Match the passage reader's contextual word window.
            a, b = round(max(0, a - .12), 4), round(min(duration, b + .12), 4)
        cue = {"word": word["word"], "seconds": [a, b]}
        if type(word.get("index")) is int and word["index"] >= 0:
            cue["reference_index"] = word["index"]
        cues.append(cue)
    return cues


def passage_replay(lab, audio_hash, text, version, receipt=None, *, review=None):
    # Older app scores omitted the receipt path. Only look them up on report
    # open, never while enumerating history or rerunning the model.
    runs = lab / "passage34/runs"
    paths = [Path(receipt)] if receipt else runs.glob("*/receipt.json")
    # Path.write_text in predict translates LF to CRLF on Windows. The
    # reader hashes the UTF-8 bytes as written, including those line endings.
    text_hashes = {sha256(value.encode()).hexdigest() for value in (text, text.replace("\n", "\r\n"))}
    for path in paths:
        try:
            raw = path.read_bytes()
            if audio_hash.encode() not in raw:
                continue
            record = json.loads(raw)
            measurement = record["measurement"]
            if (record["article_version"] == str(version) and record["text_sha256"] in text_hashes
                    and measurement["wave_sha256"] == audio_hash
                    and measurement["acoustic_version"] == "speakai-en-" + SHORT
                    and measurement["model"] == "speakai-en-article-R003.40"):
                if review is not None:
                    review.update(measurement)
                words = (w for g in measurement["segments"] for w in g["word_evidence"])
                return replay_cues(words, measurement["audio"]["seconds"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def predict(root, audio, text, engine, version, *, review=None):
    lab = root / "acoustic-research/R003"
    python = root / "cache/E032/venv/Scripts/python.exe"
    passage_script = "passage.py" if review is not None else "passage44.py"
    script = lab / ("runtime9/coach.py" if engine == SHORT else passage_script)
    if not python.is_file() or not script.is_file():
        return {"status": "missing_model"}
    with TemporaryDirectory(dir=root) as tmp:
        ref = Path(tmp) / "reference.txt"
        ref.write_text(text, encoding="utf-8")
        args = (["--wav", audio, "--text=" + text] if engine == SHORT else
                ["assess", "--wav", audio, "--text-file", ref, "--version", str(version)])
        command = [python, "-B", "-X", "utf8", script, *args]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"}
        run = subprocess.run(command, cwd=root.parent, capture_output=True, timeout=1800, env=env)
        if review is not None and run.returncode and b"CUDA out of memory" in run.stderr:
            run = subprocess.run([*command, "--device", "cpu"], cwd=root.parent,
                                 capture_output=True, timeout=1800, env=env)
        run.check_returncode()
    raw = json.loads(run.stdout)
    if review is not None:
        if engine == SHORT and raw.get("model") == "speakai-en-" + SHORT:
            review.update(raw)
        elif engine == PASSAGE and raw.get("receipt"):
            passage_replay(lab, sha256(audio.read_bytes()).hexdigest(), text, version, raw["receipt"], review=review)
        return {"status": "reviewed" if review else "withheld"}
    if engine == SHORT:
        if raw.get("model") != "speakai-en-" + SHORT or raw.get("state") != "research_only":
            return {"status": "withheld", "reason": raw.get("reason")}
        score = raw["research_score"]
        details = {"replay": replay_cues(raw["word_evidence"])}
    else:
        data = raw["estimate"]
        if data["version"] != PASSAGE or data["state"] != "estimated_research_only":
            return {"status": "withheld", "reason": data["state"]}
        score = data["experimental_estimate"]
        details = {"replay": passage_replay(lab, sha256(audio.read_bytes()).hexdigest(), text,
                                            version, raw.get("receipt")),
                   "coverage": [data["scope"]["modeled"], data["scope"]["reference"]],
                   "warnings": data["warnings"], "params": data["params_sha256"],
                   "dimensions": {k: data["dimensions"][k] for k in
                                  ("accuracy", "completion", "fluency", "prosody")}}
    if not valid_score(score):
        return {"status": "withheld"}
    return {"status": "ready", "reference_score": score, **details}


def assessment(root, audio, report, body, official=None, *, history=False, review=False):
    if not audio.is_file():
        return {"status": "missing_audio"}
    if report["scope"] in ("sentence", "selection"):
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
    # Atomic replacement lets history read the last committed receipt during inference.
    if not history and not _lock.acquire(blocking=False):
        return meta | {"status": "busy"}
    try:
        if not review and official is None and not path.exists():
            return meta | {"status": "idle"}
        audio_bytes = audio.read_bytes()
        key = sha256(audio_bytes + text.encode() + json.dumps(meta).encode()).hexdigest()
        if review:
            from .integrity import check
            offset = start + len(body[start:end]) - len(body[start:end].lstrip())
            return check(root, audio, text, report, engine, key, offset)
        saved = json.loads(path.read_bytes()) if path.exists() else {}
        if not valid_receipt(saved, engine) or saved.get("key") != key or any(
                saved.get(k) != v for k, v in meta.items() if k != "official_score"):
            if official is None:
                return meta | {"status": "idle"}
            result = predict(root, audio, text, engine, report["version_id"])
            if result["status"] != "ready":
                return meta | result
            saved = meta | result | {"key": key}
            if not valid_receipt(saved, engine):
                return meta | {"status": "withheld"}
        if not history and engine == PASSAGE and "replay" not in saved:
            saved["replay"] = passage_replay(root / "acoustic-research/R003",
                                             sha256(audio_bytes).hexdigest(), text, report["version_id"])
        if official is not None:
            saved["official_score"] = saved["reference_score"] if official else None
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(saved, allow_nan=False), encoding="utf-8")
            temp.replace(path)
        return saved
    finally:
        if not history:
            _lock.release()


AXES = ("accuracy", "completion", "fluency", "prosody")
PASSAGE_PARAMS = "f32803ad74dfa2eea6d97b640c8388a75947e33cd1287a8e112abe96c9a6841c"


def valid_score(value):
    return type(value) in (int, float) and 0 <= value <= 100


def valid_receipt(data, engine):
    if not isinstance(data, dict) or data.get("status") != "ready" or not valid_score(data.get("reference_score")):
        return False
    official = data.get("official_score")
    if official is not None and (not valid_score(official) or official != data["reference_score"]):
        return False
    if engine == SHORT:
        return "dimensions" not in data
    return (data.get("params") == PASSAGE_PARAMS and isinstance(data.get("dimensions"), dict)
            and all(v is None or valid_score(v) for v in data["dimensions"].values()))


def history_points(reports, body, audio_path):
    """Read saved opt-ins only. Never start an engine or rely on ASR metrics."""
    points = []
    for report in reports:
        audio = audio_path(report["attempt_id"])
        if not audio.with_name("r003.json").is_file() or not report.get("created_at"):
            continue
        try:
            data = assessment(None, audio, report, body, history=True)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        score = data.get("official_score")
        if (data.get("status") != "ready" or not valid_score(score)
                or score != data.get("reference_score")):
            continue
        axes = {}
        if data["engine"] == PASSAGE:
            axes = {k: round(v, 2) for k, v in data["dimensions"].items() if k in AXES and valid_score(v)}
        points.append({k: data[k] for k in ("attempt_id", "version_id", "range", "engine", "rubric")} |
                      {"created_at": report["created_at"], "scope": report["scope"],
                       "overall": score, **axes})
    return points
