"""Record shadow results outside the published reading and pronunciation reports."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore
from time import perf_counter

from .asr import RATE, TOKEN, normalize_token
from .pronunciada_provider import IDENTITY, ModelUnavailable, PronunciadaProvider
from .text import article_segments


POLICY = "pronunciada_shadow_evidence_v2"
_FIELDS = {"pronunciation_accuracy": "accuracy", "overall": "total", "fluency": "fluency", "prosody": "prosodic"}
_DIRECT_SECONDS = 45
_DIRECT_WORDS = 120
_SEGMENT_SECONDS = 18
_SEGMENT_WORDS = 32
_MIN_FRAGMENT_WORDS = 3
_MAX_SEGMENT_PROBES = 30
_VOWELS = frozenset("a e i o u y æ ɑ ɐ ɒ ɔ ə ɚ ɜ ɝ ɞ ɛ ɪ ʊ ʌ ɨ ʉ ɯ ɤ ö ɶ ø ɘ ɵ œ ɩ ɿ ʅ".split())
_LOGGER = logging.getLogger(__name__)


def _tokens(text):
    return [normalize_token(word) for word in TOKEN.findall(text)]


def _number(value):
    return type(value) in {int, float} and isfinite(value)


def _timed_words(report, first, last):
    return [word for word in report.get("word_timings", ()) if first <= word["start_offset"] < word["end_offset"] <= last
            and 0 <= word["start_seconds"] < word["end_seconds"] <= report["duration_seconds"]]


def _window(text, first, last, begin, end, strategy):
    return {"text": text[first:last], "start_offset": first, "end_offset": last,
            "start_sample": round(begin * RATE), "end_sample": round(end * RATE), "strategy": strategy}


def _stable_anchors(body, report, spoken, intervals):
    """Map reference token spans to consecutive spoken tokens using saved stable timings."""
    starts = {bounds[0]: index for index, bounds in enumerate(intervals) if bounds is not None}
    anchors = {}
    for word in _timed_words(report, 0, len(body)):
        start = starts.get(word["start_seconds"])
        if start is None:
            continue
        tokens = list(TOKEN.finditer(body, word["start_offset"], word["end_offset"]))
        end = start + len(tokens)
        bounds = intervals[start:end]
        expected = [normalize_token(token[0]) for token in tokens]
        if not bounds or None in bounds or expected != spoken[start:end] or bounds[-1][1] != word["end_seconds"]:
            continue
        for index, token in enumerate(tokens, start):
            anchors[token.span()] = index
    return anchors


def _stable_runs(tokens, anchors, intervals):
    start, previous = 0, None
    for index, token in enumerate(tokens):
        current = anchors.get(token.span())
        if previous is None:
            contiguous = current is None
        else:
            contiguous = current == previous + 1 and intervals[previous][1] <= intervals[current][0]
        if index and not contiguous:
            yield start, index, previous is not None
            start = index
        previous = current
    yield start, len(tokens), previous is not None


def _target(tokens, first, end, sentence, issue=None):
    complete = first == 0 and end == len(tokens)
    start, stop = sentence if complete else (tokens[first].start(), tokens[end - 1].end())
    return {"start_offset": start, "end_offset": stop, "target_words": end - first,
            "strategy": "sentence" if complete else "sentence_window", "issue": issue}


def _clip(body, target, intervals, first, last, duration):
    anchor, finish = intervals[first][0], intervals[last][1]
    before = intervals[first - 1] if first else (0, 0)
    after = intervals[last + 1] if last + 1 < len(intervals) else (duration, duration)
    if before is None or after is None or before[1] > anchor or after[0] < finish:
        return None
    padding = min(.15, max(0, (_SEGMENT_SECONDS - (finish - anchor)) / 2))
    begin = max(anchor - padding, (before[1] + anchor) / 2)
    stop = min(finish + padding, (after[0] + finish) / 2)
    if stop - begin < .8:
        return None
    return _window(body, target["start_offset"], target["end_offset"], begin, stop, target["strategy"])


def _bounded_run(body, tokens, first, end, sentence, anchors, intervals, duration):
    while first < end:
        first_spoken = anchors[tokens[first].span()]
        anchor_time = intervals[first_spoken][0]
        stop = min(end, first + _SEGMENT_WORDS)
        while stop > first and intervals[anchors[tokens[stop - 1].span()]][1] - anchor_time > _SEGMENT_SECONDS:
            stop -= 1
        if stop == first:
            stop += 1
            yield _target(tokens, first, stop, sentence, "audio_window_too_long")
            first = stop
            continue
        if stop < end:
            if end - stop < _MIN_FRAGMENT_WORDS and end - first >= 2 * _MIN_FRAGMENT_WORDS:
                stop = min(stop, end - _MIN_FRAGMENT_WORDS)
            # Prefer nearby clause punctuation when the run needs an internal cut.
            earliest = max(first + _MIN_FRAGMENT_WORDS, stop - 5)
            breaks = (body[tokens[index - 1].end():tokens[index].start()] for index in range(stop, earliest - 1, -1))
            for distance, gap in enumerate(breaks):
                if any(mark in gap for mark in ",;:–—"):
                    stop -= distance
                    break
        target = _target(tokens, first, stop, sentence)
        if target["strategy"] != "sentence" and stop - first < _MIN_FRAGMENT_WORDS:
            yield target | {"issue": "stable_fragment_too_short"}
        else:
            probe = _clip(body, target, intervals, first_spoken, anchors[tokens[stop - 1].span()], duration)
            yield target | ({"probe": probe} if probe else {"issue": "no_safe_audio_window"})
        first = stop


def _article_windows(report, body, *, allow_fragments):
    duration = report["duration_seconds"]
    recognized = report.get("recognized_words", ())
    spoken = [normalize_token(word["text"]) for word in recognized]
    intervals = [_interval(word, duration, tolerance=0) for word in recognized]
    anchors = _stable_anchors(body, report, spoken, intervals)
    expected = _tokens(body)
    mismatch = sum((Counter(expected) & Counter(spoken)).values()) < .35 * len(expected)
    windows = []
    last_sample = 0
    for kind, start, stop in article_segments(body):
        if kind != "sentence" or not (tokens := list(TOKEN.finditer(body, start, stop))):
            continue
        sentence = (start, stop)
        if mismatch:
            windows.append(_target(tokens, 0, len(tokens), sentence, "reference_mismatch"))
            continue
        runs = list(_stable_runs(tokens, anchors, intervals))
        if not allow_fragments and (len(runs) != 1 or not runs[0][2]):
            windows.append(_target(tokens, 0, len(tokens), sentence, "unstable_reference_alignment"))
            continue
        for first, end, stable in runs:
            if not stable:
                windows.append(_target(tokens, first, end, sentence, "unstable_reference_alignment"))
                continue
            for target in _bounded_run(body, tokens, first, end, sentence, anchors, intervals, duration):
                probe = target.get("probe")
                if probe and probe["start_sample"] < last_sample:
                    target.pop("probe")
                    target["issue"] = "overlapping_audio_window"
                elif probe:
                    last_sample = probe["end_sample"]
                windows.append(target)
    available = [target for target in windows if "probe" in target]
    if len(available) > _MAX_SEGMENT_PROBES:
        # Sample across the article when the CPU call budget cannot cover the full plan.
        selected = {round(index * (len(available) - 1) / (_MAX_SEGMENT_PROBES - 1))
                    for index in range(_MAX_SEGMENT_PROBES)}
        for index, target in enumerate(available):
            if index not in selected:
                target.pop("probe")
                target["issue"] = "window_budget"
    return windows


def _plan(report, body):
    duration = report["duration_seconds"]
    sentence_scope = report["scope"] == "sentence"
    start, end = (report["start_offset"], report["end_offset"]) if sentence_scope else (0, len(body))
    direct = duration <= _DIRECT_SECONDS and len(_tokens(body[start:end])) <= _DIRECT_WORDS
    probes = [_window(body, start, end, 0, duration, "whole")] if direct else []
    if sentence_scope:
        return probes, []
    windows = _article_windows(report, body, allow_fragments=not direct)
    if direct and len(windows) == 1:
        # A short single-sentence article keeps the same whole-recording content gate.
        if windows[0].pop("probe", None):
            windows[0]["whole"] = True
        return probes, windows
    return probes + [target["probe"] for target in windows if "probe" in target], windows


def plan_probes(report: dict, body: str) -> list[dict]:
    return _plan(report, body)[0]


def _content(probe, report):
    text, first, last = probe["text"], probe["start_offset"], probe["end_offset"]
    tokens = list(TOKEN.finditer(text))
    timed = _timed_words(report, first, last)
    anchored = sum(any(word["start_offset"] <= first + token.start() < first + token.end() <= word["end_offset"]
                       for word in timed) for token in tokens)
    expected = _tokens(text)
    spoken = report.get("recognized_words", ())
    if probe["strategy"] != "whole":
        begin, finish = probe["start_sample"] / RATE, probe["end_sample"] / RATE
        spoken = [word for word in spoken if _number(word.get("start")) and _number(word.get("end"))
                  and word["start"] < word["end"] and begin <= (word["start"] + word["end"]) / 2 < finish]
    recognized = [normalize_token(item["text"]) for item in spoken]
    overlap = sum((Counter(expected) & Counter(recognized)).values())
    diff = Counter()
    for item in report.get("findings", ()):
        start = item.get("start_offset", -1)
        end = item.get("end_offset", start)
        if probe["strategy"] == "whole":
            within = first <= start <= last
        elif end > start:
            within = first < end and start < last
        else:
            # At either edge the ordered clip transcript independently checks for extra words.
            within = first < start < last
        if within:
            diff[item["kind"]] += 1
    missing = diff["suspected_omission"]
    count = len(tokens)
    duration = (probe["end_sample"] - probe["start_sample"]) / RATE
    pauses = report.get("pause_analysis") or {}
    content = {"target_words": count, "anchored_words": anchored, "asr_overlap_words": overlap,
               "ordered_match": expected == recognized,
               "asr_findings": dict(diff), "duration_seconds": duration, "vad_status": pauses.get("status")}
    issues = []
    if duration < .8:
        issues.append("recording_too_short")
    if pauses.get("status") == "no_reliable_speech":
        issues.append("no_reliable_speech")
    if overlap < .35 * count:
        issues.append("reference_mismatch")
    elif missing >= max(2, .25 * count):
        issues.append("missing_reference_content")
    if diff:
        issues.append("content_difference_detected")
    elif expected != recognized:
        issues.append("content_alignment_ambiguous")
    if count == 0 or anchored < .75 * count:
        issues.append("insufficient_reference_alignment")
    return content, issues


def _interval(item, clip_end, tolerance=.03):
    a, b = item.get("start"), item.get("end")
    return (a, b) if _number(a) and _number(b) and 0 <= a < b <= clip_end + tolerance else None


def _grade(value):
    return 100 * value if _number(value) and 0 <= value <= 1 else None


def _phone_evidence(native, duration):
    expected = timed_words = 0
    grades = {"vowels": [], "consonants": []}
    last_end = 0.0
    for word in native.get("words") or []:
        phones = word.get("phones") or []
        expected += len(phones)
        span = _interval(word, duration)
        if not span or word.get("omitted") or span[0] < last_end - .03:
            continue
        timed_words += 1
        last_end = span[1]
        previous_end = span[0]
        for phone in phones:
            bounds = _interval(phone, duration)
            features = phone.get("features") or phone
            frames = features.get("n_frames")
            if not bounds or bounds[0] < previous_end - .03 or bounds[1] > span[1] + .03 or not _number(frames) or frames <= 0:
                continue
            previous_end = bounds[1]
            grade = _grade(phone.get("score"))
            ipa = phone.get("ipa") or ""
            if grade is not None and ipa:
                grades["vowels" if any(letter in _VOWELS for letter in ipa) else "consonants"].append(grade)
    return expected, timed_words, grades


def assess(probe: dict, report: dict, native: dict, audio: dict) -> dict:
    evidence, issues = _content(probe, report)
    quality = native.get("audio") or {}
    duration = evidence["duration_seconds"]
    level, snr = audio.get("rms_dbfs"), quality.get("snr_db")
    if _number(level) and level < -45:
        issues.append("low_recording_level")
    if quality.get("retry_recommended"):
        issues.append("native_audio_retry")
    if "too_noisy" in (quality.get("issues") or []) or (_number(snr) and snr < 8):
        issues.append("background_noise")
    expected, timed, grades = _phone_evidence(native, duration)
    used = sum(map(len, grades.values()))
    evidence.update(native_words_with_time=timed, expected_phones=expected, valid_phones=used,
                    phone_categories={key: len(values) for key, values in grades.items()},
                    rms_dbfs=level, native_audio_issues=quality.get("issues") or [])
    if timed < .75 * evidence["target_words"] or used < max(8, .60 * expected):
        issues.append("insufficient_phone_evidence")
    available = {}
    if not issues:
        fields = native.get("scores") or {}
        available = {key: _grade(fields.get(field)) for key, field in _FIELDS.items()}
        available["completeness"] = _grade(native.get("completeness"))
        if not any(value is not None for value in available.values()):
            issues.append("native_score_unavailable")
    categories = {key: {"mean_native_phone_grade": sum(values) / len(values), "phones": len(values)}
                  for key, values in grades.items() if len(values) >= 6 and not issues}
    return {"status": "withheld" if issues else "eligible", "issues": issues,
            "scores": {key: value for key, value in available.items() if value is not None and not issues},
            "phone_analysis": categories, "evidence": evidence}


def _article_summary(body, report, rows, targets):
    by_span = {(row["probe"]["start_offset"], row["probe"]["end_offset"]): row
               for row in rows if row["probe"]["strategy"] != "whole"}
    whole = next((row for row in rows if row["probe"]["strategy"] == "whole"), None)
    windows = []
    accuracy = []
    for target in targets:
        start, end = target["start_offset"], target["end_offset"]
        row = whole if target.get("whole") else by_span.get((start, end))
        result = row["scoring"] if row else {}
        evidence = result.get("evidence", {})
        score = result.get("scores", {}).get("pronunciation_accuracy")
        scored = result.get("status") == "eligible" and score is not None and evidence.get("valid_phones", 0) > 0
        window = {key: target[key] for key in ("start_offset", "end_offset", "strategy", "target_words")}
        window.update(status="scored" if scored else "withheld" if row else "unavailable",
                      covered_words=target["target_words"] if scored else 0,
                      valid_phones=evidence.get("valid_phones", 0),
                      issues=(result.get("issues", []) or ([] if scored else ["native_score_unavailable"]))
                      if row else [target["issue"] or "no_safe_audio_window"])
        if row:
            window.update(start_sample=row["probe"]["start_sample"], end_sample=row["probe"]["end_sample"])
        if scored:
            accuracy.append((score, window))
        windows.append(window)
    accepted = [window for window in windows if window["status"] == "scored"]
    word_count = sum(window["covered_words"] for window in accepted)
    weighted = {}
    for label, unit in (("phone", "valid_phones"), ("word", "target_words")):
        count = sum(item[unit] for _, item in accuracy)
        weighted[f"{label}_weighted_sentence_accuracy"] = sum(score * item[unit] for score, item in accuracy) / count if count else None
    target_words = len(_tokens(body))
    phone_accuracy = weighted["phone_weighted_sentence_accuracy"]
    # The accuracy aggregate describes the covered acoustic spans. Fluency, prosody,
    # completeness and overall scoring require evidence at article scale.
    candidates = {"pronunciation_accuracy": phone_accuracy} if phone_accuracy is not None else {}
    pause_times = [pause["duration_seconds"] for pause in (report.get("pause_analysis") or {}).get("pauses", ())
                   if pause.get("kind") == "between_sentences"]
    return {"scope": "article_experiment", "accepted_segments": len(accepted), "covered_words": word_count,
            "target_words": target_words, "valid_phones": sum(item["valid_phones"] for item in accepted),
            "target_windows": len(windows), "scored_windows": len(accepted), "windows": windows,
            "coverage_ratio": word_count / target_words if target_words else 0,
            "reference_candidates": candidates,
            "between_sentence_pauses_seconds": pause_times, **weighted}


def evaluate(provider, path, body, report):
    probes, targets = _plan(report, body)
    if not probes:
        return {"status": "skipped", "scoring": {"status": "withheld", "issues": ["no_safe_audio_window"], "scores": {}},
                "article": _article_summary(body, report, [], targets) if report["scope"] == "article" else None}
    response = provider.score(path, probes)
    rows = []
    for probe, item in zip(probes, response["probes"], strict=True):
        scoring = (assess(probe, report, item["raw"], item["audio"]) if "raw" in item
                   else {"status": "withheld", "issues": ["probe_failed"], "scores": {}})
        rows.append({**item, "probe": probe, "scoring": scoring})
    whole = next((row for row in rows if row["probe"]["strategy"] == "whole"), None)
    scoring = whole["scoring"] if whole else {"status": "withheld", "issues": ["article_requires_separate_validation"], "scores": {}}
    return {"status": "complete" if any("raw" in row for row in rows) else "failed", "scoring": scoring, "probes": rows,
            "raw": whole.get("raw") if whole else None, "model_load_seconds": response["model_load_seconds"],
            "article": _article_summary(body, report, rows, targets) if report["scope"] == "article" else None}


class ShadowQueue:
    def __init__(self, local: Path, cache: Path):
        self.directory = local / "reports" / "pronunciada" / "shadow"
        self.provider = PronunciadaProvider(cache)
        self._runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speakai-pronunciada")
        self._slots = BoundedSemaphore(6)

    def _write(self, note):
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / f"{note['attempt_id']}.json"
        with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp", dir=self.directory, delete=False) as output:
            temporary = Path(output.name)
            try:
                json.dump(note, output, ensure_ascii=False, allow_nan=False)
                output.close()
                temporary.replace(final)
            finally:
                temporary.unlink(missing_ok=True)

    def submit(self, path, body, report):
        note = {key: report[key] for key in ("attempt_id", "article_id", "version_id", "scope", "created_at")}
        note.update(first_attempt_id=report.get("first_attempt_id"), model=IDENTITY, policy=POLICY, mode="shadow")
        if not self._slots.acquire(blocking=False):
            self._write(note | {"status": "skipped", "scoring": {"status": "withheld", "issues": ["queue_full"], "scores": {}}})
            return
        try:
            self._write(note | {"status": "queued"})
            self._runner.submit(self._run, path, body, report, note, perf_counter())
        except Exception:
            self._slots.release()
            raise

    def resume(self, store, attempts):
        for path in sorted(self.directory.glob("*.json")):
            attempt_id = path.stem
            if len(attempt_id) != 32 or any(letter not in "0123456789abcdef" for letter in attempt_id):
                continue
            try:
                if json.loads(path.read_text(encoding="utf-8")).get("status") != "queued":
                    continue
                saved = store.get_attempt(attempt_id)
                if saved is None:
                    continue
                report = json.loads(saved)
                version = store.get(report["article_id"], report["version_id"])
                audio = attempts.audio_path(attempt_id)
                if version and audio.is_file():
                    self.submit(audio, version["body"], report)
            except (OSError, ValueError):
                _LOGGER.exception("Could not resume shadow evaluation for attempt %s", attempt_id)

    def _run(self, path, body, report, note, queued_at):
        started = perf_counter()
        try:
            try:
                result = evaluate(self.provider, path, body, report)
            except Exception as error:
                _LOGGER.exception("Shadow evaluation failed for attempt %s", note["attempt_id"])
                code = str(error) if isinstance(error, ModelUnavailable) else type(error).__name__
                result = {"status": "failed", "scoring": {"status": "withheld", "issues": [code], "scores": {}}}
            timings = {"queue_seconds": started - queued_at, "elapsed_seconds": perf_counter() - started}
            self._write(note | result | {"timings": timings, "finished_at": datetime.now(timezone.utc).isoformat()})
        except OSError:
            _LOGGER.exception("Could not save the shadow receipt for attempt %s", note["attempt_id"])
        finally:
            self._slots.release()

    def close(self):
        self._runner.shutdown(cancel_futures=True)
        self.provider.close()
