"""Save first readings and sentence retries with their replay evidence."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from itertools import groupby, pairwise
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from unicodedata import category
from uuid import uuid4

from .asr import RATE, RecordingError, TOKEN, Word, normalize_token, save_recording
from .speech import PauseAnalyzer, Transcriber
from .storage import ArticleStore
from .text import article_segments

_TAIL_SECONDS = 0.30
_NEXT_SENTENCE_GUARD = 0.10
_MAX_PAUSE_PADDING = 0.50
_WORD_REPLAY_PADDING = 0.60
_COMPOUND_MAX_GAP = 0.20
_MAX_REPEATED_PHRASE_WORDS = 8
_MAX_REFERENCE_WORDS = 500
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReferenceWord:
    word_id: int
    sentence_id: int
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class SentenceRetry:
    first: dict
    sentence: dict
    by_punctuation: bool = False


@dataclass(frozen=True)
class _Alignment:
    matched: dict[int, Word]
    omitted: list[int]
    reference_matches: list[set[int | None]]
    spoken_placements: list[set[tuple[str, int]]]

    @property
    def stable_matches(self) -> dict[int, int]:
        return {index: next(iter(positions)) for index, positions in enumerate(self.reference_matches)
                if len(positions) == 1 and None not in positions}


def _reference(version: dict) -> list[ReferenceWord]:
    words = []
    sentence_id = None
    for segment in version["segments"]:
        if segment["kind"] == "sentence":
            sentence_id = segment["id"]
        elif segment["kind"] == "word":
            for token in TOKEN.finditer(segment["text"]):
                words.append(ReferenceWord(segment["id"], sentence_id, token[0],
                                           segment["start"] + token.start(), segment["start"] + token.end()))
    return words


def _align(reference: list[ReferenceWord], spoken: tuple[Word, ...]) -> tuple[dict[int, Word], list[int], dict[int, int]]:
    alignment = _trace_alignment(reference, spoken)
    return alignment.matched, alignment.omitted, alignment.stable_matches


def _trace_alignment(reference: list[ReferenceWord], spoken: tuple[Word, ...]) -> _Alignment:
    target = [normalize_token(word.text) for word in reference]
    costs = [list(range(len(spoken) + 1))]
    for i, expected in enumerate(target, start=1):
        previous = costs[-1]
        row = [i]
        for j, word in enumerate(spoken, start=1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (expected != word.text)))
        costs.append(row)

    matched = {}
    i, j = len(target), len(spoken)
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (target[i - 1] != spoken[j - 1].text):
            if target[i - 1] == spoken[j - 1].text:
                matched[i - 1] = spoken[j - 1]
            i, j = i - 1, j - 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    reference_matches, spoken_placements = _optimal_placements(target, spoken, costs)
    # A word is omitted only if every optimal path deletes it.
    paired = {index for placements in spoken_placements for kind, index in placements if kind != "addition"}
    omitted = [index for index in range(len(target)) if index not in paired]
    return _Alignment(matched, omitted, reference_matches, spoken_placements)


def _optimal_placements(target: list[str], spoken: tuple[Word, ...], costs: list[list[int]]) -> tuple[
    list[set[int | None]], list[set[tuple[str, int]]]
]:
    # Follow every optimal path so word timings and findings can use positions that agree across paths.
    pending = [(len(target), len(spoken))]
    visited = set(pending)
    reference_matches = [set() for _ in target]
    spoken_placements = [set() for _ in spoken]
    while pending:
        i, j = pending.pop()
        predecessors = []
        cost = costs[i][j]
        if i and j:
            equal = target[i - 1] == spoken[j - 1].text
            if cost == costs[i - 1][j - 1] + (not equal):
                reference_matches[i - 1].add(j - 1 if equal else None)
                spoken_placements[j - 1].add(("match" if equal else "substitution", i - 1))
                predecessors.append((i - 1, j - 1))
        if i and cost == costs[i - 1][j] + 1:
            reference_matches[i - 1].add(None)
            predecessors.append((i - 1, j))
        if j and cost == costs[i][j - 1] + 1:
            spoken_placements[j - 1].add(("addition", i))
            predecessors.append((i, j - 1))
        for previous in predecessors:
            if previous not in visited:
                visited.add(previous)
                pending.append(previous)
    return reference_matches, spoken_placements


def _repeated_reference(start: int, stop: int, width: int, alignment: _Alignment) -> int | None:
    indices = []
    for offset in range(width):
        copies = range(start + offset, stop, width)
        matches = {index for position in copies for kind, index in alignment.spoken_placements[position]
                   if kind == "match"}
        if len(matches) != 1:
            return None
        index, = matches
        # Every optimal path must match this original word to a corresponding copy in the run.
        if not alignment.reference_matches[index].issubset(copies):
            return None
        indices.append(index)
    if indices == list(range(indices[0], indices[0] + width)):
        return indices[0]
    return None


def _repetition_at(start: int, tokens: list[str], reference: list[ReferenceWord],
                   alignment: _Alignment) -> tuple[int, int, int] | None:
    maximum = min(_MAX_REPEATED_PHRASE_WORDS, len(reference), (len(tokens) - start) // 2)
    for width in range(maximum, 0, -1):
        phrase = tokens[start:start + width]
        stop = start + width
        while tokens[stop:stop + width] == phrase:
            stop += width
        if stop == start + width:
            continue
        index = _repeated_reference(start, stop, width, alignment)
        if index is not None and reference[index].sentence_id == reference[index + width - 1].sentence_id:
            return index, width, stop
    return None


def _spoken_context(words: tuple[Word, ...], text: str, duration: float) -> dict | None:
    if (not all(word.has_interval(duration) for word in words)
            or any(left.end > right.start for left, right in pairwise(words))):
        return None
    return {
        "start_seconds": round(max(0.0, words[0].start - _TAIL_SECONDS), 6),
        "end_seconds": round(min(duration, words[-1].end + _TAIL_SECONDS), 6),
        "text": text,
    }


def _word_location(word: ReferenceWord) -> dict:
    return {"expected": word.text, "word_id": word.word_id, "sentence_id": word.sentence_id,
            "start_offset": word.start, "end_offset": word.end}


def _addition_location(reference: list[ReferenceWord], boundary: int) -> dict:
    left = reference[boundary - 1] if boundary else None
    right = reference[boundary] if boundary < len(reference) else None
    offset = right.start if right else left.end
    sentence_id = (right or left).sentence_id
    if left and right and left.sentence_id != right.sentence_id:
        sentence_id = None
    return {"expected": None, "word_id": None, "sentence_id": sentence_id,
            "start_offset": offset, "end_offset": offset}


def _spoken_findings(body: str, reference: list[ReferenceWord], spoken: tuple[Word, ...],
                     alignment: _Alignment, duration: float) -> Iterator[dict]:
    tokens = [word.text for word in spoken]
    covered_until = 0
    for position, word in enumerate(spoken):
        if position < covered_until:
            continue
        repeated = _repetition_at(position, tokens, reference, alignment)
        if repeated is not None:
            index, width, covered_until = repeated
            words = spoken[position:covered_until]
            repeated_text = " ".join(tokens[position:covered_until])
            context = _spoken_context(words, repeated_text, duration)
            if context is not None:
                location = _word_location(reference[index])
                if width > 1:
                    last = reference[index + width - 1]
                    location.update(expected=body[reference[index].start:last.end], word_id=None, end_offset=last.end)
                yield {"kind": "suspected_repetition", **location,
                       "spoken": repeated_text, "context": context}
            continue

        placements = alignment.spoken_placements[position]
        if len(placements) != 1:
            continue
        (kind, index), = placements
        if kind == "match":
            continue
        location = _word_location(reference[index]) if kind == "substitution" else _addition_location(reference, index)
        yield {"kind": f"suspected_{kind}", **location, "spoken": word.text,
               "context": _spoken_context((word,), word.text, duration)}


def _timed_word_spans(body: str, reference: list[ReferenceWord], spoken: tuple[Word, ...],
                      stable: dict[int, int], duration: float) -> Iterator[tuple[int, dict]]:
    last_end = 0.0
    for word_id, group in groupby(enumerate(reference), key=lambda item: item[1].word_id):
        parts = list(group)
        cursor = last_end
        previous = None
        for index, _ in parts:
            position = stable.get(index)
            if position is None:
                break
            word = spoken[position]
            if not word.has_interval(duration) or word.start < cursor:
                break
            if previous is not None and (position != previous + 1 or word.start > cursor + _COMPOUND_MAX_GAP):
                break
            previous = position
            cursor = word.end
        else:
            start = spoken[stable[parts[0][0]]].start
            start_offset, end_offset = parts[0][1].start, parts[-1][1].end
            # The tokenizer can stop inside a decomposed character. Keep it as plain text.
            if ((start_offset and category(body[start_offset - 1]).startswith("M"))
                    or (end_offset < len(body) and category(body[end_offset]).startswith("M"))):
                continue
            last_end = cursor
            yield word_id, {
                "text": body[start_offset:end_offset], "start_offset": start_offset, "end_offset": end_offset,
                "start_seconds": start, "end_seconds": cursor,
            }


def _word_timings(body: str, reference: list[ReferenceWord], spoken: tuple[Word, ...], stable: dict[int, int],
                  duration: float, url: str) -> list[dict]:
    return [{
        "word_id": word_id, **span,
        "context": {
            "start_sample": round(max(0.0, span["start_seconds"] - _WORD_REPLAY_PADDING) * RATE),
            "end_sample": round(min(duration, span["end_seconds"] + _WORD_REPLAY_PADDING) * RATE),
        },
        "audio_url": f"{url}/words/{word_id}/audio",
    } for word_id, span in _timed_word_spans(body, reference, spoken, stable, duration)]


def demo_word_timings(wav: Path, text: str, transcriber: Transcriber) -> list[dict]:
    segments = [{"id": number, "kind": kind, "start": start, "text": text[start:end]}
                for number, (kind, start, end) in enumerate(article_segments(text))]
    reference = _reference({"segments": segments})
    if not reference or len(reference) > _MAX_REFERENCE_WORDS:
        return []
    with TemporaryDirectory(prefix="speakai-demo-timing-") as directory:
        workspace = Path(directory)
        with wav.open("rb") as source:
            duration = save_recording(source, workspace)
        spoken = transcriber.transcribe(workspace / "reading.wav").words
    _, _, stable = _align(reference, spoken)
    return [span for _, span in _timed_word_spans(text, reference, spoken, stable, duration)]


def _context(index: int, reference: list[ReferenceWord], matched: dict[int, Word], duration: float) -> dict | None:
    sentence_id = reference[index].sentence_id
    timed = [(position, word) for position, word in sorted(matched.items()) if word.has_interval(duration)]
    left = [word for position, word in timed if position < index and reference[position].sentence_id == sentence_id]
    right = [word for position, word in timed if position > index and reference[position].sentence_id == sentence_id]
    anchors = left[-1:] + right[:1]
    if not anchors:
        # A whole skipped sentence still has context in the preceding and following speech.
        before = next((word for position, word in reversed(timed) if position < index), None)
        after = next((word for position, word in timed if position > index), None)
        anchors = [word for word in (before, after) if word is not None]
    if not anchors or (len(anchors) == 2 and not (anchors[0].start < anchors[1].start and anchors[0].end <= anchors[1].end)):
        return None

    end = anchors[-1].end + _TAIL_SECONDS
    if len(right) >= 2 and right[1].start >= right[0].start:
        end = max(end, right[1].end + _TAIL_SECONDS)
    next_sentence = next((word.start for position, word in timed
                          if position > index and reference[position].sentence_id != sentence_id), None)
    if next_sentence is not None and next_sentence >= anchors[-1].end:
        boundary = max(anchors[-1].end, next_sentence - _NEXT_SENTENCE_GUARD)
        if 0 < len(right) <= 2 and boundary <= end + _MAX_PAUSE_PADDING:
            end = boundary
        else:
            end = min(end, boundary)
    return {"start_seconds": anchors[0].start, "end_seconds": round(min(duration, end), 6),
            "text": " ".join(word.text for word in anchors)}


def _review_candidates(reference, spoken, alignment, duration):
    stable = alignment.stable_matches
    for index, position in sorted(stable.items()):
        if (index == 0 or position < 2 or stable.get(index + 1) != position + 1
                or reference[index - 1].sentence_id != reference[index + 1].sentence_id
                or len(alignment.spoken_placements[position - 1]) < 2):
            continue
        # Include both sides of the ambiguous edit, not just the token
        # immediately before the alleged match (it may itself be inserted).
        left = position - 1
        while left and len(alignment.spoken_placements[left - 1]) > 1:
            left -= 1
        words = spoken[left:position + 2]
        if (all(word.has_interval(duration) for word in words)
                and all(a.end <= b.start for a, b in pairwise(words))):
            yield index, spoken[position], words[0].start, words[-1].end


def review_alignment(report, reference, spoken, alignment, wav, reviewer):
    if not reviewer or report["asr"].get("engine") not in ("parakeet", "faster-whisper"):
        return
    duration = report["duration_seconds"]
    candidates = list(_review_candidates(reference, spoken, alignment, duration))
    report["anchor_review"] = "checked" if candidates else "not_needed"
    if not candidates:
        return
    try:
        reviews = reviewer(wav, candidates)
    except Exception:
        _LOGGER.warning("Independent anchor review unavailable", exc_info=True)
        report["anchor_review"] = "unavailable"
        return
    for index, _, left, right in candidates:
        if index not in reviews:
            continue
        word = reference[index]
        finding_id = max((item["id"] for item in report["findings"]), default=0) + 1
        context = {"start_seconds": round(max(0, left - _TAIL_SECONDS), 6),
                   "end_seconds": round(min(duration, right + _TAIL_SECONDS), 6),
                   "text": f"{reference[index - 1].text} … {reference[index + 1].text}"}
        report["findings"].append({
            "id": finding_id, "kind": "alignment_review", "basis": "ambiguous_edit_hubert_ctc_v1",
            **_word_location(word), "context": context, "evidence": reviews[index],
            "audio_url": f"/api/attempts/{report['attempt_id']}/findings/{finding_id}/audio",
        })
        report["word_timings"] = [w for w in report["word_timings"] if w["word_id"] != word.word_id]


def retry_comparison(first, retry):
    """Compare only the same immutable word location. Never use a tie-broken match."""
    if (first.get("scope") not in ("article", "selection") or retry.get("scope") != "sentence"
            or first["attempt_id"] != retry.get("first_attempt_id")
            or any(first[key] != retry[key] for key in ("article_id", "version_id"))):
        return []

    def key(item):
        return item["word_id"], item["start_offset"], item["end_offset"]

    timings = {key(item): item for item in retry.get("word_timings", ())}
    issues = {key(item): item for item in retry["findings"] if item.get("word_id") is not None}
    comparison = []
    for old in first["findings"]:
        if (old["kind"] not in {"suspected_omission", "suspected_substitution", "alignment_review"}
                or not retry["start_offset"] <= old["start_offset"] < old["end_offset"] <= retry["end_offset"]):
            continue
        timing, issue = timings.get(key(old)), issues.get(key(old))
        status = "unconfirmed"
        word_time = None
        comparable = first["asr"] == retry["asr"] and first["assessment_version"] == retry["assessment_version"]
        if comparable and issue and issue["kind"] == "suspected_omission":
            status = "suspected_omission"
        elif (not issue and timing and timing["text"] == old["expected"]
              and 0 <= timing["start_seconds"] < timing["end_seconds"] <= retry["duration_seconds"]
              and comparable
              and retry.get("anchor_review") != "unavailable"):
            status = "matched"
            word_time = {field: timing[field] for field in ("start_seconds", "end_seconds")}
        comparison.append({
            "expected": old["expected"], "word_id": old["word_id"], "start_offset": old["start_offset"],
            "first_status": old["kind"], "first_context_audio_url": old["audio_url"],
            "retry_status": status, "retry_word_time": word_time,
            "retry_context_audio_url": (issue or timing or {}).get("audio_url"),
        })
    return comparison


class ReadingAttempts:
    def __init__(self, local: Path, asr: Transcriber, pauses: PauseAnalyzer, reviewer=None):
        self._directory = local / "audio" / "attempts"
        self._asr = asr
        self._pauses = pauses
        self._reviewer = reviewer

    def audio_path(self, attempt_id: str) -> Path:
        return self._directory / attempt_id / "reading.wav"

    def preview_transcript(self, report, version):
        result = self._asr.transcribe(self.audio_path(report["attempt_id"]))
        reference = _reference(version)
        if report["scope"] in ("sentence", "selection"):
            reference = [w for w in reference if report["start_offset"] <= w.start and w.end <= report["end_offset"]]
        stable = _trace_alignment(reference, result.words).stable_matches
        spans = _timed_word_spans(version["body"], reference, result.words, stable, report["duration_seconds"])
        return {"engine": result.engine["engine"], "text": result.text,
                "matches": [span for _, span in spans]}

    def review_saved(self, report, version):
        reference = _reference(version)
        if report["scope"] in ("sentence", "selection"):
            reference = [w for w in reference if report["start_offset"] <= w.start and w.end <= report["end_offset"]]
        spoken = tuple(Word(**w) for w in report["recognized_words"])
        review_alignment(report, reference, spoken, _trace_alignment(reference, spoken),
                         self.audio_path(report["attempt_id"]), self._reviewer)

    def create(self, store: ArticleStore, version: dict, recording: BinaryIO,
               *, retry: SentenceRetry | None = None, progress=None) -> dict:
        reference = _reference(version)
        scope = retry.sentence if retry is not None else version.get("first_target")
        if scope is not None:
            reference = [word for word in reference if scope["start"] <= word.start and word.end <= scope["end"]]
        if not reference or len(reference) > _MAX_REFERENCE_WORDS:
            raise RecordingError("朗读范围需要包含 1 到 500 个词或数字。")
        self._directory.mkdir(parents=True, exist_ok=True)
        attempt_id = uuid4().hex
        url = f"/api/attempts/{attempt_id}"
        with TemporaryDirectory(prefix=".pending-", dir=self._directory) as directory:
            staging = Path(directory)
            duration = save_recording(recording, staging)
            if progress:
                progress("recognize")
            result = self._asr.transcribe(staging / "reading.wav")
            if progress:
                progress("analyze")
            alignment = _trace_alignment(reference, result.words)
            matched, omitted = alignment.matched, alignment.omitted
            locations = {id(word): (position, reference[position].sentence_id) for position, word in matched.items()}
            anchors = [(*locations.get(id(word), (None, None)), word) for word in result.words]
            try:
                pause_analysis = self._pauses(staging / "reading.wav", anchors, url)
            except Exception:
                _LOGGER.exception("Pause analysis failed for attempt %s", attempt_id)
                pause_analysis = {"status": "unavailable", "pauses": []}
            differences = [
                {"kind": "suspected_omission", **_word_location(reference[index]),
                 "context": _context(index, reference, matched, duration)}
                for index in omitted
            ]
            differences.extend(_spoken_findings(version["body"], reference, result.words, alignment, duration))
            findings = [{
                "id": finding_id, "basis": "asr_alignment", **difference,
                "audio_url": f"{url}/findings/{finding_id}/audio" if difference["context"] else None,
            } for finding_id, difference in enumerate(differences, start=1)]
            report = {
                "attempt_id": attempt_id, "article_id": version["article_id"], "version_id": version["version_id"],
                "scope": "sentence" if retry is not None else "article",
                "mode": "independent", "created_at": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": duration, "asr": result.engine, "assessment_version": 1,
                "transcript": result.text, "recognized_words": [asdict(word) for word in result.words],
                "audio_url": f"{url}/audio", "findings_version": 2, "findings": findings, "pause_analysis": pause_analysis,
                "word_timings": _word_timings(version["body"], reference, result.words, alignment.stable_matches,
                                              duration, url),
            }
            if retry is None and scope is not None:
                report.update(scope="selection", first_kind=scope["kind"], first_id=scope["id"],
                              start_offset=scope["start"], end_offset=scope["end"])
            review_alignment(report, reference, result.words, alignment, staging / "reading.wav", self._reviewer)
            first_attempt_id = None
            if retry is not None:
                first = retry.first
                first_attempt_id = first["attempt_id"]
                article_url = f"/api/articles/{version['article_id']}/versions/{version['version_id']}"
                sentence_id = reference[0].sentence_id
                demo_path = f"sentences/{sentence_id}"
                if retry.by_punctuation:
                    segment_id = retry.sentence["id"]
                    demo_path = f"retry-segments/{segment_id}"
                    report["retry_segment_id"] = segment_id
                report.update({
                    "first_attempt_id": first_attempt_id, "first_audio_url": first["audio_url"],
                    "first_scope": first["scope"], "first_asr": first["asr"],
                    "first_assessment_version": first["assessment_version"],
                    "sentence_id": sentence_id, "sentence_text": retry.sentence["text"],
                    "start_offset": retry.sentence["start"], "end_offset": retry.sentence["end"],
                    "demo_audio_url": f"{article_url}/{demo_path}/demo",
                })
                report["comparison"] = retry_comparison(first, report)
            if progress:
                progress("save")
            payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
            saved = staging.rename(self._directory / attempt_id)
            try:
                store.save_attempt(attempt_id, version["version_id"], payload, first_attempt_id=first_attempt_id)
            except BaseException:
                saved.rename(staging)
                raise
            return report
