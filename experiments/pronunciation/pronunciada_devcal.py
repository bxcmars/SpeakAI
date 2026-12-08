"""Keep label reliability and training-only calibration research separate."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np

from .pronunciada_metrics import _paired_metrics, _training_prior


_AXES = ("pronunciation_accuracy", "overall", "vowels", "consonants", "fluency", "completeness", "prosody")
_RAW = {"fluency": ("fluency", 10), "completeness": ("completeness", 100), "prosody": ("prosodic", 10)}
_SALT = "SpeakAI-Pronunciada-2026-12-v1"


def _human(row, axis):
    if axis in _RAW:
        key, scale = _RAW[axis]
        return [value * scale for value in row["raw"].get(key, []) if type(value) in (int, float)]
    return [rating[axis] for rating in row["ratings"] if rating.get(axis) is not None]


def _agreement(source, axis):
    groups = [values for row in source if len(values := _human(row, axis)) >= 2]
    return {"labeled_utterances": len(groups), "mean_rater_range": fmean(max(v) - min(v) for v in groups),
            "pairwise_mae": fmean(abs(a - b) for v in groups for a, b in combinations(v, 2)),
            "rater_vs_rest_mae": fmean(abs(x - fmean(v[:i] + v[i + 1:])) for v in groups for i, x in enumerate(v))}


def _outcome(fitted, validation, axis):
    fit_pairs = [(row["predictions"][axis], row["labels"][axis]) for row in fitted]
    if len(fit_pairs) < 2 or not validation:
        return {"status": "unavailable", "fit": len(fitted), "dev": len(validation)}
    x, y = map(np.array, zip(*fit_pairs, strict=True))
    center = median(y - x)
    covariance = float(np.dot(x - x.mean(), y - y.mean()))
    spread = float(np.dot(x - x.mean(), x - x.mean()))
    slope = max(0.0, covariance / spread) if spread else 0.0
    intercept = float(y.mean() - slope * x.mean())
    prior = _training_prior(fitted, axis)
    methods = {"native": (0.0, 1.0), "median_offset": (float(center), 1.0), "monotone_affine": (intercept, slope)}
    output = {}
    for key, (offset, factor) in methods.items():
        rows = [row | {"predictions": {axis: min(100.0, max(0.0, offset + factor * row["predictions"][axis]))}}
                for row in validation]
        output[key] = {"intercept": offset, "slope": factor,
                       "metrics": _paired_metrics(rows, axis, prior)["speaker_weighted"]}
    return {"status": "evaluated", "fit": len(fitted), "dev": len(validation), "methods": output}


def study(manifest, rows):
    by_speaker = defaultdict(list)
    source = {row["id"]: row for row in manifest if row["split"] == "train"}
    for row in rows:
        if row["split"] == "train":
            reference = source[row["id"]]
            if row["speaker"] != reference["speaker"]:
                raise ValueError(f"Training speaker mismatch for {row['id']}")
            by_speaker[row["speaker"]].append(row)
    ordered = sorted(by_speaker, key=lambda speaker: sha256(f"{_SALT}:{speaker}".encode()).hexdigest())
    boundary = round(.25 * len(ordered))
    groups = {"fit": ordered[boundary:], "dev": ordered[:boundary]}
    output = {"release_evidence": False, "scope": "official_train_speaker_disjoint_internal_development",
              "split_salt": _SALT, "speaker_counts": {mode: len(items) for mode, items in groups.items()}, "axes": {}}
    for axis in _AXES:
        partitions = [[row for voice in group for row in by_speaker[voice]
                       if axis in row["predictions"] and axis in row["labels"]] for group in (groups["fit"], groups["dev"])]
        output["axes"][axis] = {"human": _agreement(source.values(), axis), "comparison": _outcome(*partitions, axis)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("training_predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["recordings"]
    with args.training_predictions.open(encoding="utf-8") as source:
        audit = study(manifest, map(json.loads, source))
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(audit, destination, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
