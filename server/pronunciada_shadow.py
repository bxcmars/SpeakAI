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


POLICY = "pronunciada_shadow_evidence_v1"
_FIELDS = {"pronunciation_accuracy": "accuracy", "overall": "total", "fluency": "fluency", "prosody": "prosodic"}
_DIRECT_SECONDS = 45
_DIRECT_WORDS = 120
_SEGMENT_SECONDS = 18
_SEGMENT_WORDS = 32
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


def _bounded_windows(body, tokens, timed, duration):
    """Yield complete sentences, or bounded clauses with independently anchored edges."""
    starts = {word["start_offset"]: word["start_seconds"] for word in timed}
    ends = {word["end_offset"]: word["end_seconds"] for word in timed}
    count = len(tokens)
    first = 0
    longer = count > _SEGMENT_WORDS
    if count and not longer:
        begin = starts.get(tokens[0].start())
        finish = ends.get(tokens[-1].end())
        if begin is None or finish is None:
            return
        longer = finish - begin > _SEGMENT_SECONDS
    while first < count:
        anchor = starts.get(tokens[first].start())
        if anchor is None:
            first += 1
            continue
        minimum_last = first + 4 if longer else count - 1
        for last in range(min(count, first + _SEGMENT_WORDS) - 1, minimum_last - 1, -1):
            finish = ends.get(tokens[last].end())
            if finish is None or not anchor < finish <= anchor + _SEGMENT_SECONDS:
                continue
            if last + 1 < count and tokens[last + 1].start() not in starts:
                continue
            text_start, text_end = tokens[first].start(), tokens[last].end()
            before = max((t for offset, t in ends.items() if offset <= text_start), default=0)
            after = min((t for offset, t in starts.items() if offset >= text_end), default=duration)
            if before > anchor or after < finish:
                continue
            begin = max(0, anchor - .15, (before + anchor) / 2)
            stop = min(duration, finish + .15, (after + finish) / 2)
            yield _window(body, text_start, text_end, begin, stop, "sentence_window" if longer else "sentence")
            first = last
            break
        first += 1


def plan_probes(report: dict, body: str) -> list[dict]:
    duration = report["duration_seconds"]
    if report["scope"] == "sentence":
        first, last = report["start_offset"], report["end_offset"]
        if duration <= _DIRECT_SECONDS and len(_tokens(body[first:last])) <= _DIRECT_WORDS:
            return [_window(body, first, last, 0, duration, "whole")]
        return []
    words = _tokens(body)
    probes = [_window(body, 0, len(body), 0, duration, "whole")] if duration <= _DIRECT_SECONDS and len(words) <= _DIRECT_WORDS else []
    sentences = [(a, b) for kind, a, b in article_segments(body) if kind == "sentence"]
    if len(sentences) < 2:
        if probes or not sentences:
            return probes
    all_timings = _timed_words(report, 0, len(body))
    segmented = []
    for start, end in sentences:
        tokens = list(TOKEN.finditer(body, start, end))
        for window in _bounded_windows(body, tokens, all_timings, duration):
            if window["strategy"] == "sentence":
                window.update(text=body[start:end], start_offset=start, end_offset=end)
            segmented.append(window)
    return probes + segmented[:_MAX_SEGMENT_PROBES]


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
    diff = Counter(item["kind"] for item in report.get("findings", ())
                   if first <= item.get("start_offset", -1) <= last)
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


def _interval(item, clip_end):
    a, b = item.get("start"), item.get("end")
    return (a, b) if _number(a) and _number(b) and 0 <= a < b <= clip_end + .03 else None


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


def _article_summary(body, report, rows):
    accepted = [row for row in rows if row["probe"]["strategy"] != "whole" and row.get("scoring", {}).get("status") == "eligible"]
    weights = [row["scoring"]["evidence"] for row in accepted]
    word_count = sum(item["target_words"] for item in weights)
    accuracy = [(row["scoring"]["scores"]["pronunciation_accuracy"], item)
                for row, item in zip(accepted, weights, strict=True) if "pronunciation_accuracy" in row["scoring"]["scores"]]
    weighted = {}
    for label, unit in (("phone", "valid_phones"), ("word", "target_words")):
        count = sum(item[unit] for _, item in accuracy)
        weighted[f"{label}_weighted_sentence_accuracy"] = sum(score * item[unit] for score, item in accuracy) / count if count else None
    pause_times = [pause["duration_seconds"] for pause in (report.get("pause_analysis") or {}).get("pauses", ())
                   if pause.get("kind") == "between_sentences"]
    return {"scope": "article_experiment", "accepted_segments": len(accepted), "covered_words": word_count,
            "target_words": len(_tokens(body)), "valid_phones": sum(item["valid_phones"] for item in weights),
            "between_sentence_pauses_seconds": pause_times, **weighted}


def evaluate(provider, path, body, report):
    probes = plan_probes(report, body)
    if not probes:
        return {"status": "skipped", "scoring": {"status": "withheld", "issues": ["no_safe_audio_window"], "scores": {}}}
    response = provider.score(path, probes)
    rows = []
    for probe, item in zip(probes, response["probes"], strict=True):
        scoring = (assess(probe, report, item["raw"], item["audio"]) if "raw" in item
                   else {"status": "withheld", "issues": ["probe_failed"], "scores": {}})
        rows.append({"probe": probe, "scoring": scoring, **item})
    whole = next((row for row in rows if row["probe"]["strategy"] == "whole"), None)
    scoring = whole["scoring"] if whole else {"status": "withheld", "issues": ["article_requires_separate_validation"], "scores": {}}
    return {"status": "complete" if any("raw" in row for row in rows) else "failed", "scoring": scoring, "probes": rows,
            "raw": whole.get("raw") if whole else None, "model_load_seconds": response["model_load_seconds"],
            "article": _article_summary(body, report, rows) if report["scope"] == "article" else None}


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
