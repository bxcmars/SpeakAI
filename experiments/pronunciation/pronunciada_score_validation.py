"""Reassess short-sentence Pronunciada score gates from local public-data receipts."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from server.asr import RATE
from server.pronunciation import _SHORT_MAX_SAMPLES, _SHORT_MAX_WORDS
from server.pronunciation_calibration import (
    _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS, _MIN_TRAIN_ROWS, _MIN_TRAIN_SPEAKERS,
    _metric_failures, _partition_failures, _partition_summary,
)

from .pronunciada_devcal import _AXES, _SALT, _human
from .pronunciada_eval import RELEASE, WEIGHTS
from .pronunciada_gate import _missing
from .pronunciada_metrics import _jsonl, _paired_metrics, _training_prior


SCHEMA = "speakai.pronunciada.score-validation.v1"
_MIN_SECONDS = .8
_MAX_SECONDS = _SHORT_MAX_SAMPLES / RATE
_PRACTICE_MIN_WORDS = 5
_MAE_TOLERANCE = .10
_BOOTSTRAP_DRAWS = 2000
_BOOTSTRAP_SEED = 20261212
_METHOD_ORDER = ("native", "median_offset", "monotone_affine")


def _score(value):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= 100


def _in_scope(row):
    duration = row.get("duration_seconds")
    words = row.get("word_count")
    return (type(duration) in (int, float) and _MIN_SECONDS <= duration <= _MAX_SECONDS
            and type(words) is int and 1 <= words <= _SHORT_MAX_WORDS)


def _partition(manifest, train, test):
    references = {}
    for source in manifest:
        identifier = source["id"]
        if identifier in references or source["source"] != "human":
            raise ValueError("Only unique, human-labeled source recordings are accepted")
        if source["split"] not in ("train", "holdout", "test"):
            raise ValueError("Unexpected source partition")
        references[identifier] = source
    sources = {"train": [], "test": []}
    seen = set()
    for split, receipts in (("train", train), ("test", test)):
        for row in receipts:
            identifier = row["id"]
            source = references.get(identifier)
            if (identifier in seen or not source or not row["speaker"] or row["speaker"] != source["speaker"]
                    or row["split"] != split or (source["split"] == "train") != (split == "train")):
                raise ValueError(f"Receipt is not a unique match for its source and split: {identifier}")
            seen.add(identifier)
            ratings = {axis: [value for value in _human(source, axis) if _score(value)] for axis in _AXES}
            labels = {axis: fmean(values) for axis, values in ratings.items() if len(values) >= 2}
            if any(axis not in row["labels"] or not _score(row["labels"][axis])
                   or not isclose(label, row["labels"][axis], rel_tol=0, abs_tol=1e-8) for axis, label in labels.items()):
                raise ValueError(f"Cached labels disagree with the source ratings: {identifier}")
            if any(not _score(value) for value in row["predictions"].values()):
                raise ValueError(f"Invalid 0–100 prediction in receipt: {identifier}")
            sources[split].append(row | {"labels": labels, "ratings": ratings})
    if seen != references.keys():
        raise ValueError("Prediction receipts do not cover the complete source manifest")
    train_speakers, test_speakers = ({row["speaker"] for row in sources[split]} for split in ("train", "test"))
    if train_speakers & test_speakers:
        raise ValueError("An official test speaker also appears in training")
    ordered = sorted(train_speakers, key=lambda speaker: (sha256(f"{_SALT}:{speaker}".encode()).hexdigest(), speaker))
    development = set(ordered[:round(.25 * len(ordered))])
    partitions = {"fit": [], "development": [], "same_set_test": sources["test"]}
    for row in sources["train"]:
        partitions["development" if row["speaker"] in development else "fit"].append(row)
    return {split: sorted(rows, key=lambda row: row["id"]) for split, rows in partitions.items()}


def _human_reliability(rows, axis):
    groups = [row["ratings"][axis] for row in rows if axis in row["labels"]]
    if not groups:
        return {"recordings": len(rows), "labeled_recordings": 0}
    means = [fmean(values) for values in groups]
    return {"recordings": len(rows), "labeled_recordings": len(groups),
            "label_min": min(means), "label_median": float(np.median(means)), "label_max": max(means),
            "label_at_ceiling": sum(value == 100 for value in means),
            "mean_rater_range": fmean(max(values) - min(values) for values in groups),
            "pairwise_rater_mae": fmean(abs(a - b) for values in groups for a, b in combinations(values, 2)),
            "rater_vs_rest_mae": fmean(abs(a - fmean(values[:i] + values[i + 1:]))
                                       for values in groups for i, a in enumerate(values))}


def _eligible(rows, axis):
    eligible, exclusions = [], Counter()
    for row in rows:
        if not _in_scope(row):
            exclusions["outside_sentence_size_limits"] += 1
        elif axis not in row["predictions"]:
            exclusions[_missing(row, axis)] += 1
        elif row.get("timings_valid") is not True:
            exclusions["native_timings_invalid"] += 1
        elif axis not in row["labels"]:
            exclusions["fewer_than_two_ratings"] += 1
        else:
            eligible.append(row)
    return eligible, exclusions


def _fit(rows, axis):
    methods = {"native": {"intercept": 0., "slope": 1.}}
    if len(rows) < 2:
        return methods, None
    speakers = Counter(row["speaker"] for row in rows)
    weights = np.array([1 / speakers[row["speaker"]] for row in rows])
    x = np.array([row["predictions"][axis] for row in rows])
    y = np.array([row["labels"][axis] for row in rows])
    low, high = float(x.min()), float(x.max())
    if low == high:
        return methods, None
    residuals = y - x
    order = np.argsort(residuals, kind="stable")
    midpoint = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    methods["median_offset"] = {"intercept": float(residuals[order[midpoint]]), "slope": 1.}
    x_center, y_center = np.average(x, weights=weights), np.average(y, weights=weights)
    slope = np.dot(weights * (x - x_center), y - y_center) / np.dot(weights * (x - x_center), x - x_center)
    if slope > 0:
        methods["monotone_affine"] = {"intercept": float(y_center - slope * x_center), "slope": float(slope)}
    return methods, [low, high]


def _transformed(rows, axis, transform):
    return [row | {"predictions": {axis: min(100., max(0., transform["intercept"]
                                                    + transform["slope"] * row["predictions"][axis]))}}
            for row in rows]


def _select(metrics):
    native = metrics["native"]["mae"]
    viable = [method for method in _METHOD_ORDER[1:] if method in metrics and native is not None
              and metrics[method]["mae"] <= native - _MAE_TOLERANCE]
    if not viable:
        return "native"
    best = min(metrics[method]["mae"] for method in viable)
    return next(method for method in viable if metrics[method]["mae"] <= best + _MAE_TOLERANCE)


def _cluster_differences(native, selected, axis, prior):
    if not selected or prior is None:
        return None
    by_speaker = defaultdict(list)
    for previous, current in zip(native, selected, strict=True):
        label = current["labels"][axis]
        new_error = abs(current["predictions"][axis] - label)
        by_speaker[current["speaker"]].append((new_error - abs(previous["predictions"][axis] - label),
                                               new_error - abs(prior - label)))
    if len(by_speaker) < 2:
        return None
    averages = np.array([np.mean(by_speaker[speaker], axis=0) for speaker in sorted(by_speaker)])
    draws = np.random.default_rng(_BOOTSTRAP_SEED).integers(len(averages), size=(_BOOTSTRAP_DRAWS, len(averages)))
    bounds = np.quantile(averages[draws].mean(axis=1), [.025, .975], axis=0).T
    return dict(zip(("selected_minus_native_mae", "selected_minus_fit_mean_mae"), bounds.tolist(), strict=True))


def _counts(all_rows, eligible, supported, exclusions):
    excluded_support = len(eligible) - len(supported)
    if excluded_support:
        exclusions["outside_frozen_score_support"] = excluded_support
    return {"recordings": len(all_rows), "eligible_before_support": len(eligible),
            "paired_in_support": len(supported), "paired_speakers": len({row["speaker"] for row in supported}),
            "coverage_of_split": len(supported) / len(all_rows) if all_rows else None,
            "exclusions": dict(exclusions)}


def _label_gate(rows, axis, minimum_rows, minimum_speakers):
    labels = [(row["speaker"], [], row["labels"][axis], max(ratings) - min(ratings))
              for row in rows if (ratings := row["ratings"][axis]) and axis in row["labels"]]
    summary = _partition_summary(labels)
    return summary | {"failures": _partition_failures(summary, minimum_rows, minimum_speakers)}


def _audit_axis(partitions, axis):
    eligible, excluded = {}, {}
    for split, rows in partitions.items():
        eligible[split], excluded[split] = _eligible(rows, axis)
    methods, support = _fit(eligible["fit"], axis)
    supported = {split: [row for row in rows if support and support[0] <= row["predictions"][axis] <= support[1]]
                 for split, rows in eligible.items()}
    prior = _training_prior([row for row in partitions["fit"] if _in_scope(row)], axis)
    comparison = {method: _paired_metrics(_transformed(supported["development"], axis, transform),
                                         axis, prior)["speaker_weighted"] for method, transform in methods.items()}
    selected = _select(comparison)
    test_rows = supported["same_set_test"]
    transformed = _transformed(test_rows, axis, methods[selected])
    metrics = _paired_metrics(transformed, axis, prior)["speaker_weighted"]
    bounds = _cluster_differences(test_rows, transformed, axis, prior["speaker_mean"])
    practice_scope_rows = [row for row in partitions["same_set_test"]
                           if _in_scope(row) and row["word_count"] >= _PRACTICE_MIN_WORDS]
    practice_supported = [row for row in transformed if row["word_count"] >= _PRACTICE_MIN_WORDS]
    label_gates = {split: _label_gate(supported[split], axis, n, voices) for split, n, voices in (
        ("fit", _MIN_TRAIN_ROWS, _MIN_TRAIN_SPEAKERS), ("development", _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS),
        ("same_set_test", _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS))}
    metric_failures = _metric_failures({"correlation": metrics["pcc"], "mae": metrics["mae"],
                                        "mean_baseline_mae": metrics["mean_prior_mae"],
                                        "worst_speaker_mae": metrics["worst_speaker_mae"]})
    reasons = sorted({reason for gate in label_gates.values() for reason in gate["failures"]
                      if reason != "inter_rater_gap_above_maximum"} | set(metric_failures))
    if bounds is None or bounds["selected_minus_fit_mean_mae"][1] >= 0:
        reasons.append("fit_mean_improvement_uncertain")
    if axis == "completeness":
        reasons.append("use_observed_reference_coverage_instead_of_model_score")
    return {
        "human_reliability": {split: _human_reliability(rows, axis) for split, rows in partitions.items()},
        "label_gates_on_paired_rows": label_gates,
        "coverage": {split: _counts(rows, eligible[split], supported[split], excluded[split])
                     for split, rows in partitions.items()},
        "training_mean_baseline": prior,
        "development_candidates": {method: transform | {"metrics": comparison[method]}
                                   for method, transform in methods.items()},
        "frozen_transform": {"method": selected, **methods[selected], "native_support": support,
                             "output_range": [0, 100]},
        "same_set_test": {"native": _paired_metrics(test_rows, axis, prior)["speaker_weighted"],
                          "selected": metrics, "paired_mae_difference_95pct_ci": bounds,
                          "native_without_training_support_guard": _paired_metrics(
                              eligible["same_set_test"], axis, prior)["speaker_weighted"]},
        "practice_size_sensitivity": {"min_words": _PRACTICE_MIN_WORDS, "max_words": _SHORT_MAX_WORDS,
                                      "recordings": len(practice_scope_rows), "paired_in_support": len(practice_supported),
                                      "paired_speakers": len({row["speaker"] for row in practice_supported}),
                                      "selected": _paired_metrics(practice_supported, axis, prior)["speaker_weighted"]},
        "gates": {"model_metric_failures": metric_failures,
                  "formal": {"status": "unavailable", "reason": "upstream_exposure_and_no_independent_reading_holdout"},
                  "short_sentence_learning_reference": {"status": "unavailable" if reasons else "benchmark_candidate",
                                                        "reasons": reasons},
                  "calibrated_article": {"status": "unavailable", "reason": "no_article_level_human_score_validation"}},
    }


def study(manifest, train, test):
    partitions = _partition(manifest, train, test)
    return {"schema": SCHEMA, "formal_score_release_evidence": False,
            "official_test_role": "upstream_exposed_same_set_benchmark_only",
            "scope": {"type": "short_sentence", "min_seconds": _MIN_SECONDS, "max_seconds": _MAX_SECONDS,
                      "max_words": _SHORT_MAX_WORDS, "require_valid_native_timing": True},
            "split": {"development_fraction": .25, "speaker_disjoint": True, "split_salt": _SALT,
                      "counts": {split: {"recordings": len(rows), "speakers": len({row["speaker"] for row in rows})}
                                 for split, rows in partitions.items()}},
            "selection": {"weight": "equal_speaker", "mae_minimum_improvement_and_tie_tolerance": _MAE_TOLERANCE,
                          "method_order": list(_METHOD_ORDER), "bootstrap_draws": _BOOTSTRAP_DRAWS,
                          "bootstrap_seed": _BOOTSTRAP_SEED},
            "axes": {axis: _audit_axis(partitions, axis) for axis in _AXES}}


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _cache(path, split, manifest_hash):
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = {"manifest_sha256": manifest_hash, "weights_sha256": WEIGHTS["fp16"][1], "release": RELEASE,
                "precision": "fp16", "split": split, "limit": None, "device": "cpu"}
    if any(key not in meta or meta[key] != value for key, value in expected.items()):
        raise ValueError(f"Cached input metadata does not match the pinned evaluation: {meta_path}")
    rows = []
    for row in _jsonl(path):
        if row["split"] == split:
            rows.append(row)
        elif split != "test" or row["split"] != "train" or row["predictions"]:
            raise ValueError(f"Unexpected scored partition in {path}")
    if len(rows) != 2500 or len({row["speaker"] for row in rows}) != 125:
        raise ValueError(f"Expected the complete official {split} set of 2,500 recordings from 125 speakers")
    return rows, {"sha256": _hash(path), "metadata_sha256": _hash(meta_path), "metadata": meta}


def _context(args):
    result = {}
    if args.openended_agreement:
        source = json.loads(args.openended_agreement.read_text(encoding="utf-8"))
        result["openended_human_reliability"] = {"source_sha256": _hash(args.openended_agreement), **source}
    if args.openended_transfer:
        source = json.loads(args.openended_transfer.read_text(encoding="utf-8"))
        result["openended_out_of_domain"] = {"source_sha256": _hash(args.openended_transfer),
            "basis": source["basis"], "rank_comparison_only": True, "fitting_or_release_evidence": False,
            "recordings": len(source["recordings"]), "comparison": source["comparison"]}
    if args.l2arctic:
        source = json.loads(args.l2arctic.read_text(encoding="utf-8"))
        result["l2arctic_phone_detection"] = {"source_sha256": _hash(args.l2arctic),
            "score_calibration_evidence": False, **{key: source[key] for key in (
                "recordings_with_phone_rows", "reference_phones", "canonical_matches", "evaluated_pairs",
                "counts", "precision", "recall", "f1", "roc_auc_score")}}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("training_predictions", type=Path)
    parser.add_argument("testing_predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--openended-agreement", type=Path)
    parser.add_argument("--openended-transfer", type=Path)
    parser.add_argument("--l2arctic", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output file")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if manifest.get("dataset") != "speechocean762" or manifest.get("score_scope") != "short_sentence":
        raise ValueError("The official SpeechOcean762 short-sentence ratings are required")
    manifest_hash = _hash(args.manifest)
    train, train_input = _cache(args.training_predictions, "train", manifest_hash)
    test, test_input = _cache(args.testing_predictions, "test", manifest_hash)
    audit = study(manifest["recordings"], train, test)
    audit["inputs"] = {"manifest_sha256": manifest_hash, "rubric_version": manifest["rubric_version"],
                       "training_predictions": train_input, "testing_predictions": test_input}
    audit["context_only"] = _context(args)
    with args.output.open("x", encoding="utf-8", newline="\n") as destination:
        json.dump(audit, destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
