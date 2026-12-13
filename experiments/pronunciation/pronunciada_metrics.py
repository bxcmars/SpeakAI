"""Summarize local pronunciation scores against the official corpus splits.

Input is UTF-8 JSONL with one row per source utterance, including unlabeled
recordings and scorer abstentions. Each row needs id, speaker and split
(train or test). The labels and predictions objects map axes to comparable
numeric scores or null. Optional fields are age_group (adult, child, unknown),
word_count, audio_quality, reason, axis_reasons, phones, duration_seconds,
elapsed_seconds, cpu_seconds, rss_bytes, peak_rss_bytes and model_load_seconds.
An official spk2age file can
supply age groups. Prior comparisons use all labeled training recordings.

Include one word_pairs entry per reference word. Both word and phone entries
accept labels/predictions objects or a scalar label/prediction for accuracy.
Words can include stress_label/stress_prediction if the scores are comparable.
Include one phones entry per reference position, with its canonical reference
symbol, optional candidate canonical reference symbol from the scorer's
corresponding position, and any available error and predicted_error booleans.
Symbols must already be normalized to the same inventory. Canonical matches
require exact equality. Optional phone_status records why pairing is unavailable.
Earlier results use JSONL rows with id and predictions on the same axis scales.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
import sys


_SPLITS = ("train", "test")
_AGE_GROUPS = {"adult": "adult", "child": "child", "children": "child", "unknown": "unknown"}
_RESOURCE_FIELDS = ("elapsed_seconds", "cpu_seconds", "rss_bytes", "peak_rss_bytes", "duration_seconds",
                    "model_load_seconds")
_UNIT_AXES = {"word_pairs": ("word_accuracy", "word_stress"), "phones": ("phone_accuracy",)}
_ERROR_OUTCOMES = {(True, True): "tp", (False, True): "fp", (True, False): "fn", (False, False): "tn"}


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _name(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def _scores(mapping, name, score_range):
    low, high = score_range
    if not isinstance(mapping, dict) or any(not _name(axis) or (value is not None and (
            not _number(value) or not low <= value <= high)) for axis, value in mapping.items()):
        raise ValueError(f"{name} needs named axes with numeric scores in [{low}, {high}] or null")
    return mapping


def _validate_ages(speaker_ages):
    for speaker, age in speaker_ages.items():
        if not _name(speaker) or not _number(age) or age < 0:
            raise ValueError("spk2age needs speaker IDs and finite nonnegative ages in years")


def _age_group(row, ages):
    group = row.get("age_group")
    if group is None:
        group = "unknown"
    if not isinstance(group, str) or group not in _AGE_GROUPS:
        raise ValueError(f"{row['id']} needs an adult, child or unknown age group")
    supplied = _AGE_GROUPS[group]
    age = ages.get(row["speaker"])
    if age is None:
        return supplied
    official = "child" if age < 18 else "adult"
    if supplied not in ("unknown", official):
        raise ValueError(f"{row['id']} age_group disagrees with spk2age")
    return official


def _unit_scores(entry, field, axes, score_range, location):
    values = _scores(entry.get(field + "s", {}), location, score_range).copy()
    for scalar, axis in zip((field, f"stress_{field}"), axes):
        if scalar not in entry:
            continue
        if axis in values and values[axis] != entry[scalar]:
            raise ValueError(f"{location} has conflicting values for {axis}")
        values[axis] = entry[scalar]
    return _scores(values, location, score_range)


def _validate_units(row, field, score_range):
    units = row.get(field)
    if units is None:
        return []
    if not isinstance(units, list):
        raise ValueError(f"{row['id']} {field} must be a list or null")
    result = []
    for position, unit in enumerate(units, 1):
        location = f"{row['id']} {field}[{position}]"
        if not isinstance(unit, dict):
            raise ValueError(f"{location} must be an object")
        labels = _unit_scores(unit, "label", _UNIT_AXES[field], score_range, location)
        predictions = _unit_scores(unit, "prediction", _UNIT_AXES[field], score_range, location)
        if field == "phones":
            candidate = unit.get("candidate")
            if (not _name(unit.get("reference")) or (candidate is not None and not _name(candidate))
                    or any(unit.get(flag) is not None and type(unit[flag]) is not bool
                           for flag in ("error", "predicted_error"))):
                raise ValueError(f"{location} needs a canonical reference phone and boolean errors when available")
            if unit["reference"] != candidate:
                predictions = dict.fromkeys(predictions)
        result.append(unit | {"labels": labels, "predictions": predictions, "speaker": row["speaker"]})
    return result


def _partitions(rows, score_range, speaker_ages):
    partitions = {split: [] for split in _SPLITS}
    seen, members, age_groups = set(), {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each recording must be an object")
        key, speaker, split = (row.get(field) for field in ("id", "speaker", "split"))
        if not _name(key) or not _name(speaker) or split not in _SPLITS or key in seen:
            raise ValueError("Recording IDs must be unique and each needs a speaker and a train or test split")
        if members.setdefault(speaker, split) != split:
            raise ValueError("A speaker appears in both official splits")
        seen.add(key)
        labels = _scores(row.get("labels", {}), f"{key} labels", score_range)
        predictions = _scores(row.get("predictions", {}), f"{key} predictions", score_range)
        age_group = _age_group(row, speaker_ages)
        if age_group != "unknown" and age_groups.setdefault(speaker, age_group) != age_group:
            raise ValueError(f"{key} has inconsistent age groups for one speaker")
        count = row.get("word_count")
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f"{key} word_count must be a nonnegative integer")
        for field in ("audio_quality", "reason", "phone_status"):
            value = row.get(field)
            if value is not None and not _name(value):
                raise ValueError(f"{key} {field} must be a nonempty string or null")
        reasons = row.get("axis_reasons", {})
        if not isinstance(reasons, dict) or any(not _name(axis) or not _name(reason)
                                               for axis, reason in reasons.items()):
            raise ValueError(f"{key} axis_reasons needs named axes and nonempty reasons")
        for field in _RESOURCE_FIELDS:
            value = row.get(field)
            if value is not None and (not _number(value) or value < 0):
                raise ValueError(f"{key} {field} must be finite and nonnegative")
        units = {field: _validate_units(row, field, score_range) for field in _UNIT_AXES}
        partitions[split].append(row | units | {"labels": labels, "predictions": predictions, "axis_reasons": reasons})
    for partition in partitions.values():
        for row in partition:
            row["age_group"] = age_groups.get(row["speaker"], "unknown")
    return partitions


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _mean(values, weights):
    return _ratio(fsum(value * weight for value, weight in zip(values, weights, strict=True)), fsum(weights))


def _pearson(first, second, weights):
    if len(first) < 2 or min(first) == max(first) or min(second) == max(second):
        return None
    center_a, center_b = _mean(first, weights), _mean(second, weights)
    a = [value - center_a for value in first]
    b = [value - center_b for value in second]
    variance_a = fsum(weight * x * x for x, weight in zip(a, weights, strict=True))
    variance_b = fsum(weight * y * y for y, weight in zip(b, weights, strict=True))
    covariance = fsum(weight * x * y for x, y, weight in zip(a, b, weights, strict=True))
    denominator = sqrt(variance_a) * sqrt(variance_b)
    return max(-1.0, min(1.0, covariance / denominator)) if denominator else None


def _ranks(values):
    counts = Counter(values)
    ranks, start = {}, 1
    for value in sorted(counts):
        stop = start + counts[value] - 1
        ranks[value] = (start + stop) / 2
        start = stop + 1
    return [ranks[value] for value in values]


def _training_prior(rows, axis):
    observed = [row for row in rows if row["labels"].get(axis) is not None]
    speakers = Counter(row["speaker"] for row in observed)
    values = [row["labels"][axis] for row in observed]
    return {"recordings": len(observed), "speakers": len(speakers),
            "utterance_mean": _mean(values, [1] * len(values)),
            "speaker_mean": _mean(values, [1 / speakers[row["speaker"]] for row in observed])}


def _errors(predictions, labels, weights, prior):
    differences = [prediction - label for prediction, label in zip(predictions, labels, strict=True)]
    mae = _mean([abs(error) for error in differences], weights)
    mse = _mean([error * error for error in differences], weights)
    baseline_mae = _mean([abs(prior - label) for label in labels], weights) if prior is not None else None
    return {"mae": mae, "rmse": sqrt(mse) if mse is not None else None,
            "pcc": _pearson(predictions, labels, weights),
            "srcc": _pearson(_ranks(predictions), _ranks(labels), weights),
            "bias": _mean(differences, weights), "label_mean": _mean(labels, weights),
            "prediction_mean": _mean(predictions, weights), "mean_prior_mae": baseline_mae,
            "relative_mae_improvement": (baseline_mae - mae) / baseline_mae if baseline_mae else None}


def _paired_metrics(rows, axis, prior, *, previous=None, pooled="utterance"):
    labels = [row["labels"][axis] for row in rows]
    predictions = [(row["predictions"] if previous is None else previous[row["id"]])[axis] for row in rows]
    by_speaker = defaultdict(list)
    for row, prediction, label in zip(rows, predictions, labels, strict=True):
        by_speaker[row["speaker"]].append(abs(prediction - label))
    weights = [1 / len(by_speaker[row["speaker"]]) for row in rows]
    speaker_metrics = _errors(predictions, labels, weights, prior["speaker_mean"])
    speaker_metrics["worst_speaker_mae"] = max((fsum(values) / len(values) for values in by_speaker.values()), default=None)
    return {pooled: _errors(predictions, labels, [1] * len(rows), prior["utterance_mean"]),
            "speaker_weighted": speaker_metrics}


def _count_speakers(rows):
    return len({row["speaker"] for row in rows})


def _speaker_errors(rows, axis):
    errors = defaultdict(list)
    for row in rows:
        label, prediction = row["labels"].get(axis), row["predictions"].get(axis)
        if label is not None and prediction is not None:
            errors[row["speaker"]].append(prediction - label)
    return {speaker: {"matched": len(values), "bias": fsum(values) / len(values),
                      "mae": fsum(abs(value) for value in values) / len(values),
                      "rmse": sqrt(fsum(value * value for value in values) / len(values))}
            for speaker, values in sorted(errors.items())}


def _axis_summary(rows, axis, prior, *, count="recordings", pooled="utterance"):
    labeled = [row for row in rows if row["labels"].get(axis) is not None]
    predicted = [row for row in rows if row["predictions"].get(axis) is not None]
    matched = [row for row in labeled if row["predictions"].get(axis) is not None]
    abstentions = Counter(row.get("axis_reasons", {}).get(axis) or row.get("reason") or "no_prediction"
                          for row in rows if row["predictions"].get(axis) is None)
    return {count: len(rows), "speakers": _count_speakers(rows),
            "labeled": len(labeled), "labeled_speakers": _count_speakers(labeled),
            "predicted": len(predicted), "predicted_speakers": _count_speakers(predicted),
            "matched": len(matched), "matched_speakers": _count_speakers(matched),
            "coverage": _ratio(len(predicted), len(rows)), "abstentions": dict(abstentions),
            **_paired_metrics(matched, axis, prior, pooled=pooled)}


def _axis_strata(rows, axis, prior, score_range):
    low, high = score_range
    boundaries = [low + (high - low) * fraction for fraction in (0, .25, .5, .75, 1)]
    names = [f"{left:g}-{'<' if index < 3 else ''}{right:g}"
             for index, (left, right) in enumerate(zip(boundaries, boundaries[1:]))]
    groups = {dimension: defaultdict(list) for dimension in ("age_group", "length", "score", "audio_quality")}
    for row in rows:
        count, label = row.get("word_count"), row["labels"].get(axis)
        length = ("0-4", "5-8", "9-12", "13+")[bisect_right((5, 9, 13), count)] if count is not None else "unknown"
        score = names[bisect_right(boundaries[1:-1], label)] if label is not None else "unlabeled"
        groups["age_group"][row["age_group"]].append(row)
        groups["length"][length].append(row)
        groups["score"][score].append(row)
        groups["audio_quality"][row.get("audio_quality") or "unknown"].append(row)
    return {dimension: {group: _axis_summary(members, axis, prior) for group, members in strata.items()}
            for dimension, strata in groups.items()}


def _phone_summary(rows):
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    reference_count = labeled = canonical = canonical_labeled = 0
    for row in rows:
        for phone in row["phones"]:
            error, predicted = phone.get("error"), phone.get("predicted_error")
            reference_count += 1
            labeled += error is not None
            if phone["reference"] != phone.get("candidate"):
                continue
            canonical += 1
            canonical_labeled += error is not None
            if error is not None and predicted is not None:
                counts[_ERROR_OUTCOMES[error, predicted]] += 1
    evaluated = sum(counts.values())
    tp, fp, fn = (counts[name] for name in ("tp", "fp", "fn"))
    reason = None
    if not evaluated:
        reason = ("no_phone_annotations" if not labeled else "no_labeled_canonical_matches" if not canonical_labeled
                  else "no_paired_error_decisions")
    return {"status": "available" if evaluated else "unavailable", "reason": reason,
            "recordings_with_phone_rows": sum(bool(row["phones"]) for row in rows),
            "phone_statuses": dict(Counter(row["phone_status"] for row in rows if row.get("phone_status"))),
            "reference_phones": reference_count, "labeled_reference_phones": labeled,
            "canonical_matches": canonical, "labeled_canonical_matches": canonical_labeled,
            "canonical_match_coverage": _ratio(canonical, reference_count), "evaluated_pairs": evaluated,
            "counts": counts, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn)}


def _unit_summaries(partitions):
    summaries = {split: {} for split in _SPLITS}
    for name, field in (("words", "word_pairs"), ("phones", "phones")):
        units = {split: [unit for row in rows for unit in row[field]] for split, rows in partitions.items()}
        axes = set(_UNIT_AXES[field]) | {axis for part in units.values() for unit in part
                                        for axis in unit["labels"].keys() | unit["predictions"].keys()}
        priors = {axis: _training_prior(units["train"], axis) for axis in sorted(axes)}
        for split, rows in partitions.items():
            observations = units[split]
            summaries[split][name] = {
                "reference_units": len(observations), "speakers": _count_speakers(observations),
                "recordings_with_reference_units": sum(bool(row[field]) for row in rows),
                "training_priors": priors,
                "axes": {axis: _axis_summary(observations, axis, prior, count="reference_units", pooled="pooled")
                         for axis, prior in priors.items()},
            }
    return summaries


def _distribution(values):
    values = sorted(values)
    result = {"observations": len(values), "p50": None, "p95": None, "max": max(values, default=None)}
    for name, probability in (("p50", .50), ("p95", .95)) if values else ():
        position = (len(values) - 1) * probability
        lower = int(position)
        result[name] = values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)
    return result


def _resources(rows):
    by_field = {field: _distribution(row[field] for row in rows if row.get(field) is not None)
                for field in _RESOURCE_FIELDS}
    by_field["real_time_factor"] = _distribution(row["elapsed_seconds"] / row["duration_seconds"] for row in rows
                                                if row.get("elapsed_seconds") is not None and row.get("duration_seconds"))
    return by_field


def _compare_previous(rows, axes, priors, previous):
    if previous is None:
        return {"status": "unavailable", "reason": "no_previous_row_predictions", "axes": {}}
    results = {}
    for axis in axes:
        shared = [row for row in rows if (row["predictions"].get(axis) is not None
                  and row["labels"].get(axis) is not None and previous.get(row["id"], {}).get(axis) is not None)]
        ids = sorted(row["id"] for row in shared)
        results[axis] = {"matched": len(shared), "matched_speakers": _count_speakers(shared),
                         "cohort_sha256": sha256(json.dumps(ids).encode("utf-8")).hexdigest() if ids else None,
                         "current": _paired_metrics(shared, axis, priors[axis]),
                         "previous": _paired_metrics(shared, axis, priors[axis], previous=previous)}
    available = any(axis["matched"] for axis in results.values())
    return {"status": "available" if available else "unavailable",
            "reason": None if available else "no_shared_labeled_test_predictions", "axes": results}


def build_report(rows, *, old_predictions=None, speaker_ages=None, score_range=(0, 100), device=None):
    """Return utterance-weighted and speaker-equal summaries for each axis and split.

    For speaker-equal correlations, compute Pearson with weights inversely
    proportional to the number of matched utterances from each speaker.
    Spearman applies the same weights to average ranks for ties. A constant
    series, fewer than two matched scores, or a zero rate denominator gives null.
    """
    if (len(score_range) != 2 or not all(_number(bound) for bound in score_range)
            or score_range[0] >= score_range[1] or not isfinite(score_range[1] - score_range[0])):
        raise ValueError("score_range needs increasing finite endpoints")
    if device is not None and not _name(device):
        raise ValueError("device needs a nonempty name")
    ages = {} if speaker_ages is None else speaker_ages
    _validate_ages(ages)
    partitions = _partitions(rows, score_range, ages)
    axes = sorted({axis for part in partitions.values() for row in part
                   for axis in row["labels"].keys() | row["predictions"].keys()})
    priors = {axis: _training_prior(partitions["train"], axis) for axis in axes}
    if old_predictions is not None:
        if not isinstance(old_predictions, dict) or any(not _name(key) for key in old_predictions):
            raise ValueError("Previous predictions need unique utterance IDs and axis scores")
        old_predictions = {key: _scores(scores, f"{key} previous predictions", score_range)
                           for key, scores in old_predictions.items()}
    splits = {}
    unit_summaries = _unit_summaries(partitions)
    for split, members in partitions.items():
        splits[split] = {"recordings": len(members), "speakers": _count_speakers(members),
                         "axes": {axis: _axis_summary(members, axis, prior) | {
                             "strata": _axis_strata(members, axis, prior, score_range)} for axis, prior in priors.items()},
                         "speaker_errors": {axis: _speaker_errors(members, axis) for axis in priors},
                         "unit_metrics": unit_summaries[split], "phone_errors": _phone_summary(members),
                         "resources": _resources(members)}
    return {"schema_version": 1, "device": device, "score_range": list(score_range), "splits": splits,
            "training_priors": priors, "previous_comparison": _compare_previous(partitions["test"], axes, priors, old_predictions)}


def _jsonl(path):
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def _old_predictions(path):
    predictions = {}
    for row in _jsonl(path):
        key = row.get("id") if isinstance(row, dict) else None
        if not _name(key) or key in predictions or "predictions" not in row:
            raise ValueError(f"{path} requires a unique id and predictions for each row")
        predictions[key] = row["predictions"]
    return predictions


def _speaker_ages(paths):
    ages = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as source:
            for number, line in enumerate(source, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 2 or not fields[1].isdecimal():
                    raise ValueError(f"{path}:{number} needs a speaker ID and a nonnegative integer age")
                speaker, age = fields[0], int(fields[1])
                if ages.setdefault(speaker, age) != age:
                    raise ValueError(f"{path}:{number} has conflicting ages for the same speaker")
    return ages


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", type=Path, help="UTF-8 JSONL with one row per source recording")
    parser.add_argument("--previous", type=Path, help="previous per-utterance prediction JSONL")
    parser.add_argument("--spk2age", type=Path, action="append", default=[], help="official speaker ages, repeat for each split")
    parser.add_argument("--score-range", type=float, nargs=2, metavar=("MIN", "MAX"), default=(0, 100))
    parser.add_argument("--device", help="device used for timing measurements")
    parser.add_argument("--output", type=Path, help="save UTF-8 JSON to a new path instead of printing it")
    args = parser.parse_args(argv)
    try:
        previous = _old_predictions(args.previous) if args.previous else None
        report = build_report(_jsonl(args.rows), old_predictions=previous, speaker_ages=_speaker_ages(args.spk2age),
                              score_range=args.score_range, device=args.device)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="\n") as output:
                output.write(payload + "\n")
            print(f"Saved {args.output}")
        else:
            print(payload)
        return 0
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
