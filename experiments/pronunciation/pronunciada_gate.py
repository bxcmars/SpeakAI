"""Audit the existing SpeakAI release thresholds against Pronunciada's fixed output."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from server.asr import RATE
from server.pronunciation import _SHORT_MAX_SAMPLES, _SHORT_MAX_WORDS
from server.pronunciation_calibration import (
    _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS, _MIN_TRAIN_ROWS, _MIN_TRAIN_SPEAKERS,
    _metric_failures, _partition_failures, _partition_summary,
)

from .pronunciada_eval import CORE_AXES, _VOWELS
from .pronunciada_metrics import _paired_metrics, _training_prior


def _missing(row, axis):
    if row.get("reason"):
        return row["reason"]
    if axis in ("vowels", "consonants"):
        phones = [phone for phone in row["phones"] if phone["reference"] is not None
                  and (phone["reference"] in _VOWELS) == (axis == "vowels")]
        if not phones:
            return "no_reference_phones_in_class"
        if any(phone.get("candidate") is None for phone in phones):
            return "reference_phones_without_unique_canonical_pair"
        if any(phone.get("prediction") is None for phone in phones):
            return "matched_phone_without_score"
    return "native_score_unavailable"


def _rows(rows, experts, axis, *, scoped):
    accepted, labels, excluded = [], [], Counter()
    for row in rows:
        if axis not in row["predictions"]:
            excluded[_missing(row, axis)] += 1
            continue
        duration = row.get("duration_seconds")
        if scoped and (duration is None or duration > _SHORT_MAX_SAMPLES / RATE
                       or row["word_count"] > _SHORT_MAX_WORDS):
            excluded["outside_short_utterance_limits"] += 1
            continue
        values = [review[axis] for review in experts[row["id"]] if review.get(axis) is not None]
        if len(values) < 2:
            excluded["fewer_than_two_ratings"] += 1
            continue
        accepted.append(row)
        labels.append((row["speaker"], [], fmean(values), max(values) - min(values)))
    return accepted, _partition_summary(labels) | {"exclusions": dict(excluded)}


def audit(train, test, experts, *, scoped):
    result = {}
    for axis in CORE_AXES:
        train_rows, train_summary = _rows(train, experts, axis, scoped=scoped)
        test_rows, test_summary = _rows(test, experts, axis, scoped=scoped)
        weighted = _paired_metrics(test_rows, axis, _training_prior(train_rows, axis))["speaker_weighted"]
        internal_format = {"correlation": weighted["pcc"], "mae": weighted["mae"],
                           "mean_baseline_mae": weighted["mean_prior_mae"],
                           "worst_speaker_mae": weighted["worst_speaker_mae"]}
        failures = {"train": _partition_failures(train_summary, _MIN_TRAIN_ROWS, _MIN_TRAIN_SPEAKERS),
                    "test": _partition_failures(test_summary, _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS),
                    "metrics": _metric_failures(internal_format)}
        result[axis] = {"train": train_summary, "test": test_summary | weighted, "failures": failures,
                        "clears_numeric_gates": not any(failures.values())}
    return result


def _load_rows(path, group):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    selected = [row for row in rows if row["split"] == group]
    if len({row["id"] for row in selected}) != 2500 or len(selected) != 2500:
        raise ValueError(f"Expected 2,500 distinct entries in {group}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("train_rows", type=Path)
    parser.add_argument("test_rows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    experts = {row["id"]: row["ratings"] for row in json.loads(args.manifest.read_text(encoding="utf-8"))["recordings"]}
    train, test = _load_rows(args.train_rows, "train"), _load_rows(args.test_rows, "test")
    report = {"release_evidence": False, "reason": "upstream_selected_on_official_test",
              "official_all": audit(train, test, experts, scoped=False),
              "official_short_utterance_limits": audit(train, test, experts, scoped=True)}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
