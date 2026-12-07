"""Fit score calibration on labeled 16 kHz readings without writing practice records."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import wave

from server.asr import MAX_SECONDS, RATE, LocalAsr, RecordingError
from server.pauses import analyze_pauses
from server.pronunciation import PronunciationAnalyzer
from server.pronunciation_calibration import CalibrationError, FEATURES, fit_calibration
from server.reading import _align, _reference, _word_timings
from server.text import article_segments


def _inputs(manifest, directory):
    if (not isinstance(manifest, dict) or manifest.get("rubric_version") != "reading_rubric_0_100_v1"
            or not isinstance(manifest.get("recordings"), list) or not manifest["recordings"]):
        raise CalibrationError("Provide the versioned score manifest described in the pronunciation experiment README")
    ids, audio_hashes = set(), set()
    partitions = {"train": set(), "holdout": set()}
    result = []
    for row in manifest["recordings"]:
        if not isinstance(row, dict):
            raise CalibrationError("Each recording must be an object")
        key, speaker, split = row.get("id"), row.get("speaker"), row.get("split")
        if (not all(isinstance(x, str) and x.strip() and x == x.strip() for x in (key, speaker, split))
                or key in ids or split not in partitions or row.get("source") != "human"):
            raise CalibrationError("Recording IDs must be unique and each recording needs a human speaker and split")
        ids.add(key)
        partitions[split].add(speaker)
        ratings = row.get("ratings")
        if not isinstance(ratings, list) or len(ratings) < 2:
            raise CalibrationError(f"{key} requires ratings from two independent humans")
        raters = set()
        for rating in ratings:
            rater = rating.get("rater") if isinstance(rating, dict) else None
            if not isinstance(rater, str) or not rater.strip() or rater != rater.strip() or rater in raters:
                raise CalibrationError(f"{key} requires distinct rater identifiers")
            raters.add(rater)
            if set(rating) - {"rater", *FEATURES} or not set(rating) & set(FEATURES):
                raise CalibrationError(f"{key} has unknown rating keys or no rating")
            for name in set(rating) - {"rater"}:
                if type(rating[name]) not in (int, float) or not 0 <= rating[name] <= 100:
                    raise CalibrationError(f"{key} has a rating outside 0–100")
        if not isinstance(row.get("wav"), str) or not isinstance(row.get("reference"), str) or not row["reference"].strip():
            raise CalibrationError(f"{key} needs a WAV path and English reference text")
        wav = directory / row["wav"]
        with wave.open(str(wav), "rb") as source:
            count = source.getnframes()
            if ((source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2)
                    or not 0 < count <= MAX_SECONDS * RATE):
                raise CalibrationError(f"{key} needs a mono PCM16 WAV at 16 kHz, up to {MAX_SECONDS} seconds")
            samples = source.readframes(count)
        fingerprint = sha256(samples).hexdigest()
        if len(samples) != count * 2 or fingerprint in audio_hashes:
            raise CalibrationError(f"{key} contains incomplete or duplicated recording samples")
        audio_hashes.add(fingerprint)
        result.append((wav, count / RATE, fingerprint, row))
    if partitions["train"] & partitions["holdout"]:
        raise CalibrationError("An individual speaker appears in both training and holdout")
    return result


def reading_report(wav, duration, text, asr):
    segments = [{"id": index, "kind": kind, "start": start, "text": text[start:end]}
                for index, (kind, start, end) in enumerate(article_segments(text), start=1)]
    reference = _reference({"segments": segments})
    transcript = asr.transcribe(wav)
    matched, _, stable = _align(reference, transcript.words)
    locations = {id(word): (position, reference[position].sentence_id) for position, word in matched.items()}
    anchors = [(*locations.get(id(word), (None, None)), word) for word in transcript.words]
    return {"asr": transcript.engine, "scope": "article", "duration_seconds": duration,
            "audio_url": "/api/attempts/calibration/audio",
            "word_timings": _word_timings(text, reference, transcript.words, stable, duration, "/api/attempts/calibration"),
            "pause_analysis": analyze_pauses(wav, anchors, "/api/attempts/calibration")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--local", type=Path, default=Path("local"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.local / "data/pronunciation/score-calibration.json"
    try:
        source = args.manifest.read_bytes()
        inputs = _inputs(json.loads(source), args.manifest.parent)
        dataset_digest = sha256(source + b"".join(bytes.fromhex(record[2]) for record in inputs)).hexdigest()
        asr = LocalAsr(args.local / "models/asr/faster-whisper-base.en")
        analyzer = PronunciationAnalyzer(args.local)
        rows, pipelines, reasons = [], set(), Counter()
        for wav, duration, _, row in inputs:
            text = row["reference"]
            try:
                report = reading_report(wav, duration, text, asr)
            except RecordingError:
                reasons["no_reliable_transcription"] += 1
                continue
            result = analyzer.analyze(wav, report, text)
            if result.get("calibration_features"):
                pipelines.add(result["calibration_pipeline"])
                rows.append({"speaker": row["speaker"], "split": row["split"],
                             "features": result["calibration_features"], "ratings": row["ratings"]})
            else:
                reasons[result["score_reason"]] += 1
        if reasons:
            print("Excluded input counts by reason:", json.dumps(reasons, sort_keys=True))
        if len(pipelines) != 1:
            raise CalibrationError("Calibration needs eligible recordings from one local model and timing configuration")
        calibration = fit_calibration(rows, next(iter(pipelines)), dataset_digest)
        print(json.dumps(calibration["audit"], indent=2, allow_nan=False))
        if not calibration["models"]:
            raise CalibrationError("No axis cleared the speaker-held-out thresholds")
        payload = json.dumps(calibration, indent=2, allow_nan=False)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        print(f"Saved {output}")
        return 0
    except (CalibrationError, OSError, ValueError, wave.Error, EOFError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
