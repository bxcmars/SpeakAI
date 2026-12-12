"""Word removals for ASR localization checks only. No human error labels are inferred."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

from server.asr import LocalAsr, RATE, normalize_token
from server.pronunciation import PronunciationAnalyzer
from server.reading import (_reference, _spoken_findings, _trace_alignment, _word_timings,
                            review_alignment)
from server.text import article_segments
from .fetch_l2arctic_pilot import HOLDOUT_ROOT
from .pronunciada_l2arctic import human_phones


def _target(reference, words):
    # Pick a unique interior word nearest the text midpoint before running either decode.
    tokens = [normalize_token(item.text) for item in reference]
    intervals = [normalize_token(item.label) for item in words]
    for index in sorted(range(1, len(tokens) - 1), key=lambda i: abs(2 * i + 1 - len(tokens))):
        key = tokens[index]
        if len(key) >= 4 and tokens.count(key) == intervals.count(key) == 1:
            return index, words[intervals.index(key)]
    return None


def _classify(asr, reviewer, path, text, reference, index):
    with wave.open(str(path), "rb") as wav:
        duration = wav.getnframes() / RATE
    result = asr.transcribe(path)
    spoken = result.words
    alignment = _trace_alignment(reference, spoken)
    report = {"attempt_id": "control", "asr": result.engine, "duration_seconds": duration,
              "findings": [], "word_timings": _word_timings(
                  text, reference, spoken, alignment.stable_matches, duration, "")}
    review_alignment(report, reference, spoken, alignment, path, reviewer)
    start = reference[index].start
    status = "ambiguous"
    if index in alignment.omitted:
        status = "suspected_omission"
    elif any(item["start_offset"] == start for item in report["findings"]):
        status = "alignment_review"
    elif any(item["start_offset"] == start for item in report["word_timings"]):
        status = "matched"
    elif any(item["kind"] == "suspected_substitution" and item["start_offset"] == start
             for item in _spoken_findings(text, reference, spoken, alignment, duration)):
        status = "suspected_substitution"
    return {"status": status, "review": report["anchor_review"], "alerts": len(report["findings"])}


def _remove(wav, cut, interval):
    with wave.open(str(wav), "rb") as source:
        first, last = round(interval.start * RATE), round(interval.end * RATE)
        if not (source.getframerate() == RATE and 0 < first < last < source.getnframes()):
            raise ValueError("Expected an interior word in normalized PCM")
        with wave.open(str(cut), "wb") as dest:
            dest.setparams(source.getparams())
            dest.writeframes(source.readframes(first))
            source.setpos(last)
            dest.writeframes(source.readframes(source.getnframes() - last))


def main():
    root = HOLDOUT_ROOT
    cases = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["cases"]
    asr = LocalAsr(Path("local/models/asr/faster-whisper-base.en"))
    reviewer = PronunciationAnalyzer(Path("local")).review_anchors
    rows = []
    with TemporaryDirectory(dir="local/cache") as folder:
        cut = Path(folder) / "removed.wav"
        for case in cases:
            text = (root / case["text_path"]).read_text(encoding="utf-8-sig").strip()
            reference = _reference({"segments": [
                {"id": i, "kind": kind, "start": a, "text": text[a:b]}
                for i, (kind, a, b) in enumerate(article_segments(text))]})
            words, _, _ = human_phones(case, root)
            target = _target(reference, words)
            if not target:
                continue
            index, interval = target
            wav = root / "pcm16" / case["id"] / "reading.wav"
            _remove(wav, cut, interval)
            rows.append({"id": case["id"], "index": index, "start": interval.start, "end": interval.end,
                         "original": _classify(asr, reviewer, wav, text, reference, index),
                         "removed": _classify(asr, reviewer, cut, text, reference, index)})
    paired = [row for row in rows if row["original"]["status"] == "matched"]
    summary = {"input": len(cases), "eligible": len(rows), "original_matched": len(paired),
               "after_removal": Counter(row["removed"]["status"] for row in rows),
               "after_removal_previously_matched": Counter(row["removed"]["status"] for row in paired)}
    print(json.dumps(summary, indent=2))
    with (root / "omission-controls-v1.json").open("x", encoding="utf-8") as out:
        json.dump({"summary": summary, "rows": rows}, out, indent=2)


if __name__ == "__main__":
    main()
