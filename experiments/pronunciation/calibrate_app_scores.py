"""Fit score calibration on labeled 16 kHz readings without writing practice records."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic
import wave

from server.asr import MAX_SECONDS, RATE, TOKEN, AsrUnavailable, RecordingError
from server.pauses import analyze_pauses
from server.pronunciation import PronunciationAnalyzer
from server.pronunciation_calibration import ARTICLE_SCORE_SCOPE, SHORT_SENTENCE_SCOPE, CalibrationError, FEATURES, fit_calibration
from server.reading import _align, _reference, _word_timings
from server.speech import configured_providers
from server.text import article_segments


_SPLITS = ("train", "holdout")
_OUTPUTS = {ARTICLE_SCORE_SCOPE: "score-calibration.json", SHORT_SENTENCE_SCOPE: "short-sentence-calibration.json"}
_COVERAGE_FIELDS = ("target_words", "timed_words", "dictionary_words", "words_with_evidence", "target_phones",
                    "paired_phones", "unpaired_candidates", "suppressed_runs")
_HOLDOUT_METRICS = ("correlation", "mae", "mean_baseline_mae", "worst_speaker_mae", "speaker_mean_bias")
_RESULT_FIELDS = ("status", "reason", "coverage", "score_reason", "score_exclusions", "calibration_features",
                  "calibration_pipeline")
_DEFAULT_LOCAL = Path(__file__).resolve().parents[2] / "local"


def _metadata(manifest, *, train_only=False):
    if (not isinstance(manifest, dict) or manifest.get("rubric_version") != "reading_rubric_0_100_v1"
            or not isinstance(manifest.get("recordings"), list) or not manifest["recordings"]):
        raise CalibrationError("Provide the versioned score manifest described in the pronunciation experiment README")
    scope, dataset = manifest.get("score_scope", ARTICLE_SCORE_SCOPE), manifest.get("dataset")
    if manifest.get("training_only") is True and not train_only:
        raise CalibrationError("A training-only manifest is for --pilot; final calibration requires both official splits")
    if not isinstance(scope, str) or scope not in _OUTPUTS:
        raise CalibrationError("Score scope must be article or short_sentence")
    if (dataset is not None and (not isinstance(dataset, str) or not dataset.strip() or dataset != dataset.strip())
            or (dataset == "speechocean762" and scope != SHORT_SENTENCE_SCOPE)):
        raise CalibrationError("Provide a valid dataset name and its matching score scope")
    ids = set()
    partitions = {split: set() for split in _SPLITS}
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
        if train_only and split != "train":
            continue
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
        if not all(isinstance(row.get(field), str) and row[field].strip() for field in ("wav", "reference")):
            raise CalibrationError(f"{key} needs a WAV path and English reference text")
        result.append(row)
    if partitions["train"] & partitions["holdout"]:
        raise CalibrationError("An individual speaker appears in both training and holdout")
    return scope, dataset, result


def _pilot_stratum(row):
    length = len(TOKEN.findall(row["reference"]))
    words = ("0-4", "5-8", "9-12", "13+")[bisect_right((5, 9, 13), length)]
    labels = [rating["pronunciation_accuracy"] for rating in row["ratings"] if "pronunciation_accuracy" in rating]
    if len(labels) < 2:
        return words, "unrated"
    quartile = min(3, int(sum(labels) / len(labels) // 25))
    return words, ("0-<25", "25-<50", "50-<75", "75-100")[quartile]


def _pilot_rows(rows, limit):
    by_speaker = defaultdict(list)
    population = Counter()
    for row in rows:
        stratum = _pilot_stratum(row)
        tie = sha256(row["id"].encode()).digest()
        by_speaker[row["speaker"]].append((stratum, tie, row))
        population[stratum] += 1
    speakers = sorted(by_speaker, key=lambda name: sha256(name.encode()).digest())
    samples, selected = [], Counter()
    while speakers and len(samples) < limit:
        remaining = []
        for speaker in speakers:
            # Each pass visits a speaker once and favors length/rating bins underrepresented so far.
            candidates = by_speaker[speaker]
            step = len(samples) + 1
            chosen = max(range(len(candidates)), key=lambda i: (
                population[candidates[i][0]] * step - selected[candidates[i][0]] * len(rows), candidates[i][1]))
            stratum, _, row = candidates.pop(chosen)
            samples.append(row)
            selected[stratum] += 1
            if len(samples) == limit:
                break
            if candidates:
                remaining.append(speaker)
        speakers = remaining
    return samples


def _inputs(rows, directory):
    audio_hashes = set()
    result = []
    for row in rows:
        key = row["id"]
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
    return result


def reading_report(wav, duration, text, asr, *, score_scope=ARTICLE_SCORE_SCOPE):
    segments = [{"id": index, "kind": kind, "start": start, "text": text[start:end]}
                for index, (kind, start, end) in enumerate(article_segments(text), start=1)]
    reference = _reference({"segments": segments})
    transcript = asr.transcribe(wav)
    matched, _, stable = _align(reference, transcript.words)
    locations = {id(word): (position, reference[position].sentence_id) for position, word in matched.items()}
    anchors = [(*locations.get(id(word), (None, None)), word) for word in transcript.words]
    try:
        pauses = analyze_pauses(wav, anchors, "/api/attempts/calibration")
    except Exception:
        pauses = {"status": "unavailable", "pauses": []}
    report = {"asr": transcript.engine, "scope": "article", "duration_seconds": duration,
              "audio_url": "/api/attempts/calibration/audio",
              "word_timings": _word_timings(text, reference, transcript.words, stable, duration, "/api/attempts/calibration"),
              "pause_analysis": pauses}
    if score_scope == SHORT_SENTENCE_SCOPE:
        report.update(scope="sentence", start_offset=0, end_offset=len(text))
    return report


def _analyze_recording(recording, *, scope, asr, analyzer):
    wav, duration, text = recording
    try:
        report = reading_report(wav, duration, text, asr, score_scope=scope)
    except RecordingError:
        return {"reason": "no_reliable_transcription", "coverage": {"target_words": len(TOKEN.findall(text))}}
    result = analyzer.analyze(wav, report, text)
    return {key: result[key] for key in _RESULT_FIELDS if key in result}


def _scoring_provider(local, scope):
    return partial(_analyze_recording, scope=scope, asr=configured_providers(local, os.environ).asr,
                   analyzer=PronunciationAnalyzer(local))


def _init_worker(local, scope):
    global _worker_analyze_recording
    _worker_analyze_recording = _scoring_provider(local, scope)


def _analyze_in_worker(recording):
    return _worker_analyze_recording(recording)


def _run_split(inputs, scorer, split):
    rows, pipelines = [], set()
    coverage = Counter(dict.fromkeys(_COVERAGE_FIELDS, 0))
    outcomes, score_reasons, acoustic_exclusions, strata = Counter(), Counter(), Counter(), Counter()
    axes = {axis: Counter() for axis in FEATURES}
    evidence_count = 0
    started = monotonic()
    recordings = ((wav, duration, row["reference"].strip()) for wav, duration, _, row in inputs)
    for index, ((_, _, _, row), result) in enumerate(zip(inputs, scorer(recordings), strict=True), start=1):
        words, rating = _pilot_stratum(row)
        strata[f"{words} words / {rating} accuracy"] += 1
        coverage.update(result.get("coverage", {}))
        outcome = result.get("reason", "unknown")
        outcomes[outcome] += 1
        evidence_count += result.get("status") == "evidence"
        features = result.get("calibration_features") or {}
        score_reason = result.get("score_reason", outcome)
        score_reasons["eligible_features" if features else score_reason] += 1
        acoustic_exclusions.update(result.get("score_exclusions", ()))
        if features:
            pipelines.add(result["calibration_pipeline"])
            rows.append({"speaker": row["speaker"], "split": split, "features": features, "ratings": row["ratings"]})
        for axis, feature_names in FEATURES.items():
            if sum(axis in rating for rating in row["ratings"]) < 2:
                axes[axis]["missing_independent_ratings"] += 1
            elif not features:
                axes[axis][score_reason] += 1
            elif not all(name in features for name in feature_names):
                axes[axis]["missing_axis_features"] += 1
        if index % 25 == 0 or index == len(inputs):
            print(f"{split}: {index}/{len(inputs)} recordings ({monotonic() - started:.1f}s)", file=sys.stderr, flush=True)
    return rows, pipelines, axes, {
        "recordings": len(inputs), "speakers": len({row["speaker"] for *_, row in inputs}),
        "recordings_with_evidence": evidence_count, "recordings_with_features": len(rows),
        "coverage": dict(coverage), "outcomes": dict(outcomes), "score_reasons": dict(score_reasons),
        "acoustic_exclusions": dict(acoustic_exclusions), "length_and_accuracy": dict(strata),
        "elapsed_seconds": round(monotonic() - started, 3),
    }


def _audit_axes(calibration_audit, exclusions):
    output = {}
    for axis in FEATURES:
        axis_audit = calibration_audit.get(axis, {"reason": "inconsistent_pipeline"})
        details = dict(axis_audit)
        for split in _SPLITS:
            summary = axis_audit.get(split, {})
            values = {"observations": summary.get("observations", 0), "speakers": summary.get("speakers", 0),
                      "rating_span": None, "mean_rater_gap": None} | summary
            if not values["observations"]:
                values["rating_span"] = None
            if split == "holdout":
                values = dict.fromkeys(_HOLDOUT_METRICS) | values
            details[split] = values | {"exclusions": dict(exclusions[split][axis])}
        output[axis] = details
    return output


def _write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--local", type=Path, default=Path(os.environ.get("SPEAKAI_LOCAL_DIR") or _DEFAULT_LOCAL))
    parser.add_argument("--output", type=Path, help="write a new calibration file here if any axis qualifies")
    parser.add_argument("--pilot", type=int, metavar="N", help="measure coverage in up to N training recordings only")
    parser.add_argument("--audit", type=Path, help="write a new aggregate JSON audit even if no axis qualifies")
    parser.add_argument("--workers", type=int, default=1, metavar="N", help="local inference processes (default: 1)")
    args = parser.parse_args(argv)
    if args.pilot is not None and (args.pilot < 1 or args.output is not None):
        parser.error("--pilot needs a positive recording count and cannot be combined with --output")
    if args.workers < 1:
        parser.error("--workers needs a positive worker count")
    try:
        source = args.manifest.read_bytes()
        scope, dataset, metadata = _metadata(json.loads(source), train_only=args.pilot is not None)
        output = args.output or args.local / "data/pronunciation" / _OUTPUTS[scope]
        if args.audit and args.audit.resolve() == output.resolve():
            raise CalibrationError("The audit and calibration need distinct paths")
        train_count = sum(row["split"] == "train" for row in metadata)
        if args.pilot is not None:
            if not train_count:
                raise CalibrationError("The manifest has no training recordings for a pilot")
            metadata = _pilot_rows(metadata, args.pilot)
        print(f"Checking PCM for {len(metadata)} recordings", file=sys.stderr, flush=True)
        inputs = _inputs(metadata, args.manifest.parent)
        dataset_digest = None if args.pilot is not None else sha256(
            source + b"".join(bytes.fromhex(record[2]) for record in inputs)).hexdigest()
        workers = min(args.workers, len(inputs))
        audit = {"mode": "pilot" if args.pilot is not None else "full", "score_scope": scope, "dataset": dataset,
                 "dataset_sha256": dataset_digest, "workers": workers, "splits": {}}
        splits = ("train",) if args.pilot is not None else _SPLITS
        rows, pipelines, exclusions = [], set(), {}
        pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(args.local, scope)) if workers > 1 else nullcontext()
        with pool as parallel:
            scorer = (partial(parallel.map, _analyze_in_worker) if parallel else
                      partial(map, _scoring_provider(args.local, scope)))
            for split in splits:
                split_inputs = [record for record in inputs if record[3]["split"] == split]
                fits, signatures, excluded, summary = _run_split(split_inputs, scorer, split)
                rows.extend(fits)
                pipelines.update(signatures)
                exclusions[split] = excluded
                audit["splits"][split] = summary
        audit["pipelines"] = sorted(pipelines)
        calibration = None
        if args.pilot is not None:
            audit.update(requested_recordings=args.pilot, available_training_recordings=train_count)
        else:
            if len(pipelines) <= 1:
                calibration = fit_calibration(rows, next(iter(pipelines), None), dataset_digest, scope=scope, dataset=dataset)
            audit["axes"] = _audit_axes(calibration["audit"] if calibration else {}, exclusions)
            audit["enabled_axes"] = sorted(calibration["models"]) if calibration else []
        audit_payload = json.dumps(audit, indent=2, allow_nan=False, sort_keys=True)
        print(audit_payload)
        if args.audit:
            _write_new(args.audit, audit_payload)
            print(f"Saved audit {args.audit}")
        if args.pilot is not None:
            return 0
        if calibration is None:
            raise CalibrationError("Calibration needs eligible recordings from one local model and timing configuration")
        if not calibration["models"]:
            raise CalibrationError("No axis cleared the speaker-held-out thresholds")
        _write_new(output, json.dumps(calibration, indent=2, allow_nan=False))
        print(f"Saved {output}")
        return 0
    except (AsrUnavailable, BrokenProcessPool, OSError, ValueError, wave.Error, EOFError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
