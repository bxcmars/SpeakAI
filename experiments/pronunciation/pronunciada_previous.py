"""Export the PR #21 baseline on the official SpeechOcean762 test recordings."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, nullcontext
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
import sys
import wave

import numpy as np

from experiments.pronunciation import calibrate_app_scores as runner
from server import pronunciation_calibration as legacy


def prediction_rows(recordings, features_by_id):
    train = [row | {"features": features_by_id.get(row["id"], {})}
             for row in recordings if row["split"] == "train"]
    test = [row | {"features": features_by_id.get(row["id"], {})}
            for row in recordings if row["split"] == "holdout"]
    rows = [{"id": row["id"], "speaker": row["speaker"], "predictions": dict.fromkeys(legacy.FEATURES),
             "labels": dict.fromkeys(legacy.FEATURES)} for row in test]
    for axis, names in legacy.FEATURES.items():
        for output, recording in zip(rows, test, strict=True):
            ratings = legacy._axis_rows([recording], axis, ())
            if ratings:
                output["labels"][axis] = ratings[0][2]
        train_axis = legacy._axis_rows(train, axis, names)
        if len(train_axis) <= len(names):
            continue
        x, y, weights = legacy._xy(train_axis)
        scaled = np.sqrt(weights)
        coefficients, _, rank, _ = np.linalg.lstsq(x * scaled[:, None], y * scaled, rcond=None)
        if rank < len(names) + 1 or not legacy._usable_coefficients(coefficients.tolist(), len(names) + 1):
            continue
        lower, upper = x[:, 1:].min(axis=0), x[:, 1:].max(axis=0)
        supported = []
        for output, recording in zip(rows, test, strict=True):
            evidence = legacy._axis_rows([recording], axis, names)
            if evidence and np.all(lower <= evidence[0][1]) and np.all(evidence[0][1] <= upper):
                supported.append((output, evidence[0]))
        if supported:
            hx, _, _ = legacy._xy([evidence for _, evidence in supported])
            predictions = np.clip(hx @ coefficients, 0, 100)
            for (output, _), predicted in zip(supported, predictions, strict=True):
                output["predictions"][axis] = float(predicted)
    return rows


def _prediction_metrics(rows):
    metrics = {}
    for axis in legacy.FEATURES:
        scored = [row for row in rows if row["predictions"][axis] is not None]
        result = {"observations": len(scored), "correlation": None, "mae": None}
        if scored:
            labels = np.array([row["labels"][axis] for row in scored])
            predictions = np.array([row["predictions"][axis] for row in scored])
            counts = Counter(row["speaker"] for row in scored)
            weights = np.array([1 / counts[row["speaker"]] for row in scored])
            result.update(correlation=round(legacy._weighted_correlation(predictions, labels, weights), 6),
                          mae=round(float(np.average(abs(predictions - labels), weights=weights)), 6))
        metrics[axis] = result
    return metrics


def _checkpoint_identity(dataset_digest, local):
    analyzer = runner.PronunciationAnalyzer(local)
    asr = runner.configured_providers(local, os.environ).asr
    assets = (*asr._assets(), *analyzer._paths)
    root = Path(__file__).resolve().parents[2]
    source = [Path(runner.__file__), *sorted((root / "server").glob("*.py"))]
    return {
        "dataset_sha256": dataset_digest,
        "source_sha256": sha256(b"".join(path.read_bytes() for path in source)).hexdigest(),
        "assets": {str(path.resolve()): sha256(path.read_bytes()).hexdigest() for path in assets},
        "python": sys.version.split()[0],
        "packages": {package: version(package) for package in
                     ("numpy", "faster-whisper", "ctranslate2", "onnxruntime")},
    }


def _prepare_checkpoint(connection, identity):
    connection.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT)")
    connection.execute("CREATE TABLE IF NOT EXISTS features (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
    serialized = json.dumps(identity, sort_keys=True)
    with connection:
        connection.execute("INSERT OR IGNORE INTO identity VALUES (1, ?)", (serialized,))
    previous, = connection.execute("SELECT value FROM identity WHERE id=1").fetchone()
    if previous != serialized:
        raise legacy.CalibrationError("Checkpoint inputs changed. Use a new checkpoint path.")
    return {key: json.loads(payload) for key, payload in connection.execute("SELECT id, result FROM features")}


def _checkpointed_scores(connection, cached, ids, scorer, features_by_id, recordings):
    pairs = list(zip(ids, recordings, strict=True))
    pending = (recording for key, recording in pairs if key not in cached)
    fresh_results = iter(scorer(pending))
    for key, _ in pairs:
        if key in cached:
            result = cached[key]
        else:
            result = next(fresh_results)
            with connection:
                connection.execute("INSERT INTO features VALUES (?, ?)",
                                   (key, json.dumps(result, allow_nan=False)))
        if features := result.get("calibration_features"):
            features_by_id[key] = features
        yield result


def _historical_snapshot(audit):
    return {"dataset_sha256": audit["dataset_sha256"], "pipelines": audit["pipelines"],
            "enabled_axes": audit["enabled_axes"], "axes": audit["axes"],
            "splits": {split: {key: value for key, value in summary.items() if key != "elapsed_seconds"}
                       for split, summary in audit["splits"].items()}}


def _evaluate(args):
    source = args.manifest.read_bytes()
    scope, dataset, recordings = runner._metadata(json.loads(source))
    if dataset != "speechocean762" or scope != legacy.SHORT_SENTENCE_SCOPE:
        raise legacy.CalibrationError("Provide the official SpeechOcean762 short-sentence scoring manifest")
    if Counter(row["split"] for row in recordings) != {"train": 2500, "holdout": 2500}:
        raise legacy.CalibrationError("Expected 2,500 recordings per official split")
    if (os.environ.get("SPEAKAI_ASR_ENGINE") or "faster-whisper").strip().lower() != "faster-whisper":
        raise legacy.CalibrationError("PR #21 requires faster-whisper")
    print(f"Checking PCM for {len(recordings)} recordings", file=sys.stderr, flush=True)
    inputs = runner._inputs(recordings, args.manifest.parent)
    dataset_digest = sha256(source + b"".join(bytes.fromhex(record[2]) for record in inputs)).hexdigest()
    historical = json.loads(args.historical_audit.read_text(encoding="utf-8")) if args.historical_audit else None
    identity = _checkpoint_identity(dataset_digest, args.local)
    audit = {"dataset_sha256": dataset_digest, "workers": args.workers, "runtime": identity,
             "dataset": dataset, "score_scope": scope, "splits": {}}
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    features_by_id, training_rows, pipelines, exclusions = {}, [], set(), {}
    with closing(sqlite3.connect(args.checkpoint)) as connection:
        cached = _prepare_checkpoint(connection, identity)
        print(f"Resuming with {len(cached)}/{len(recordings)} checkpointed recordings", file=sys.stderr, flush=True)
        pool = (ProcessPoolExecutor(args.workers, initializer=runner._init_worker, initargs=(args.local, scope))
                if args.workers > 1 else nullcontext())
        with pool as parallel:
            scorer = (partial(parallel.map, runner._analyze_in_worker) if parallel else
                      partial(map, runner._scoring_provider(args.local, scope)))
            for split in runner._SPLITS:
                split_inputs = [record for record in inputs if record[3]["split"] == split]
                ids = [row["id"] for *_, row in split_inputs]
                with_checkpoint = partial(_checkpointed_scores, connection, cached, ids, scorer, features_by_id)
                rows, signatures, excluded, summary = runner._run_split(split_inputs, with_checkpoint, split)
                training_rows.extend(rows)
                pipelines.update(signatures)
                exclusions[split] = excluded
                audit["splits"][split] = summary
    if len(pipelines) != 1:
        raise legacy.CalibrationError("Baseline needs eligible recordings from one local pipeline")
    audit["pipelines"] = sorted(pipelines)
    calibration = legacy.fit_calibration(training_rows, next(iter(pipelines)), dataset_digest, scope=scope, dataset=dataset)
    audit["axes"] = runner._audit_axes(calibration["audit"], exclusions)
    audit["enabled_axes"] = sorted(calibration["models"])
    predictions = prediction_rows(recordings, features_by_id)
    audit["prediction_metrics"] = _prediction_metrics(predictions)
    for axis, metrics in audit["prediction_metrics"].items():
        holdout = audit["axes"][axis]["holdout"]
        reference = {"observations": holdout.get("in_training_support", 0),
                     "correlation": holdout["correlation"], "mae": holdout["mae"]}
        if metrics != reference:
            raise legacy.CalibrationError(f"Exported predictions disagree with the recomputed calibration audit on {axis}")
    if historical:
        previous, current = _historical_snapshot(historical), _historical_snapshot(audit)
        audit["historical_agreement"] = {key: item == current[key] for key, item in previous.items()}
        audit["historical_agreement"]["matches"] = all(audit["historical_agreement"].values())
    return predictions, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--local", type=Path, default=runner._DEFAULT_LOCAL)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--historical-audit", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len({path.resolve() for path in (args.predictions, args.audit, args.checkpoint)}) != 3:
        parser.error("Predictions, audit, and checkpoint need distinct paths")
    try:
        for output in (args.predictions, args.audit):
            if output.exists():
                raise FileExistsError(output)
        predictions, audit = _evaluate(args)
        runner._write_new(args.predictions, "\n".join(json.dumps(row, allow_nan=False) for row in predictions))
        runner._write_new(args.audit, json.dumps(audit, indent=2, sort_keys=True, allow_nan=False))
        print(json.dumps(audit["prediction_metrics"], indent=2))
        if "historical_agreement" in audit:
            print(json.dumps(audit["historical_agreement"], indent=2))
        print(f"Saved {len(predictions)} test predictions to {args.predictions}")
        return 0
    except (runner.AsrUnavailable, BrokenProcessPool, OSError, ValueError, sqlite3.Error, wave.Error, EOFError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
