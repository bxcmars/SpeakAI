"""Join ASR findings with scoped R003 content events and independent acoustic cues."""
import json
import math
import re
from hashlib import sha256

from . import r003


def window(pair):
    return (isinstance(pair, list) and len(pair) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in pair)
            and 0 <= pair[0] < pair[1])


def extract(raw, text, offset, short):
    content = raw.get("content") or {}
    events = content.get("issues" if short else "events")
    if not isinstance(events, list) or content.get("block") in ("no_spoken_words", "invalid_reference_or_time"):
        return None
    if short:
        spans = [m.span() for m in re.finditer(r"[a-z0-9]+(?:['’][a-z0-9]+)*", text, re.I)]
        evidence = raw.get("word_evidence", [])
    else:
        # Receipt offsets count the CRLF bytes decoded by the Windows reader.
        source = text.replace("\n", "\r\n") if raw.get("document", {}).get("text_sha256") == sha256(
            text.replace("\n", "\r\n").encode()).hexdigest() else text
        local = {}
        if source != text:
            pos = 0
            for i, ch in enumerate(text):
                local[pos] = i
                pos += 2 if ch == "\n" else 1
            local[pos] = len(text)
        spans = []
        for w in raw.get("document", {}).get("words", []):
            a, b = w["start_char"], w["end_char"]
            if source[a:b] != w["spelling"]:
                return None
            spans.append((local[a], local[b]) if local else (a, b))
        evidence = [w for g in raw.get("segments", []) for w in g.get("word_evidence", [])]
    phones = {c["id"]: c["cue"] for c in raw.get("independent_skip_cues", [])}
    rows = []
    for event in events:
        kind = event["kind"].removeprefix("possible_")
        kind = {"repeat": "repetition", "sentence_skip": "omission", "paragraph_skip": "omission"}.get(kind, kind)
        if kind not in ("omission", "substitution", "repetition", "addition"):
            continue
        ids = [event.get("reference_index")] if short else event.get("reference_indices", [])
        ids = [i for i in ids if type(i) is int and 0 <= i < len(spans)]
        seconds = event.get("replay_seconds")
        if not window(seconds) or (not ids and kind in ("omission", "substitution")):
            continue
        heard = event.get("heard") or ""
        if isinstance(heard, list):
            heard = " ".join(heard)
        a, b = (spans[min(ids)][0], spans[max(ids)][1]) if ids else (0, 0)
        rows.append(dict(kind=kind, start=offset+a, end=offset+b, expected=text[a:b],
                         heard=heard, seconds=seconds, phone=phones.get(event.get("id"))))
    anchors = []
    for w in evidence:
        i = w.get("index")
        if type(i) is not int or not 0 <= i < len(spans) or not window(w.get("replay_seconds")):
            continue
        a, b = spans[i]
        if text[a:b].casefold() == w["word"].casefold() and w.get("content_mode", "matched") == "matched":
            anchors.append([offset+a, offset+b, w["replay_seconds"]])
    return {"events": rows, "anchors": anchors} if rows or anchors else None


def check(root, audio, text, report, engine, key, offset):
    path = audio.with_name("integrity.json")
    if path.exists():
        try:
            cached = json.loads(path.read_bytes())
            if cached.get("key") == key:
                return cached
        except (ValueError, AttributeError):
            pass
    raw = {}
    version = report["version_id"]
    if engine == r003.PASSAGE:
        r003.passage_replay(root / "acoustic-research/R003", sha256(audio.read_bytes()).hexdigest(),
                            text, version, review=raw)
    if not raw:
        r003.predict(root, audio, text, engine, version, review=raw)
    result = extract(raw, text, offset, engine == r003.SHORT)
    if result is None:
        return {"status": "unavailable"}
    result.update(status="reviewed", key=key, engine=engine)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return result
