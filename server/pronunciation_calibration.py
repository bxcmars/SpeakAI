"""Fit and consume independently rated, speaker-held-out pronunciation scores."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import re

import numpy as np


VERSION = "speaker_holdout_linear_v1"
ARTICLE_SCORE_SCOPE = "article"
SHORT_SENTENCE_SCOPE = "short_sentence"
FEATURES = {
    "pronunciation_accuracy": ("phone_agreement",),
    "overall": ("phone_agreement", "phone_rate", "pause_share"),
    "vowels": ("vowel_agreement",),
    "consonants": ("consonant_agreement",),
}
_MIN_TRAIN_SPEAKERS = 8
_MIN_HOLDOUT_SPEAKERS = 4
_MIN_TRAIN_ROWS = 40
_MIN_HOLDOUT_ROWS = 20
_MIN_RATING_RANGE = 25
_MAX_HUMAN_GAP = 15
_MAX_MAE = 12
_MAX_SPEAKER_MAE = 18
_MIN_CORRELATION = .60
_BASELINE_RATIO = .9
_HASH = re.compile(r"[a-f0-9]{64}")


class CalibrationError(ValueError):
    """Calibration inputs do not support an independently evaluated result."""


def pipeline_signature(basis, model, asr, pause_basis):
    descriptor = basis, model["signature"], model["onnxruntime"], asr, pause_basis
    payload = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _in_range(value, minimum=0, maximum=1):
    return type(value) in (int, float) and minimum <= value <= maximum


def _usable_coefficients(coefficients, dimension):
    return (isinstance(coefficients, list) and len(coefficients) == dimension
            and all(_in_range(value, -1e4, 1e4) for value in coefficients)
            and coefficients[1] > 0)


def _axis_rows(rows, label, feature_names):
    result = []
    for row in rows:
        features = row["features"]
        observations = {rating["rater"]: rating[label] for rating in row["ratings"]
                        if rating.get("rater") and _in_range(rating.get(label), 0, 100)}
        if len(observations) >= 2 and all(_in_range(features.get(name)) for name in feature_names):
            values = list(observations.values())
            result.append((row["speaker"], [features[name] for name in feature_names],
                           sum(values) / len(values), max(values) - min(values)))
    return result


def _partition_summary(rows):
    ratings = [label for _, _, label, _ in rows]
    return {"observations": len(rows), "speakers": len({speaker for speaker, *_ in rows}),
            "rating_span": round(max(ratings) - min(ratings), 6) if ratings else 0,
            "mean_rater_gap": round(sum(gap for _, _, _, gap in rows) / len(rows), 6) if rows else None}


def _partition_failures(summary, observations, speakers):
    row_count, speaker_count = summary.get("observations"), summary.get("speakers")
    return [reason for reason, ok in (
        ("too_few_recordings", type(row_count) is int and row_count >= observations),
        ("too_few_speakers", type(row_count) is int and type(speaker_count) is int
         and speakers <= speaker_count <= row_count),
        ("rating_span_below_minimum", _in_range(summary.get("rating_span"), _MIN_RATING_RANGE, 100)),
        ("inter_rater_gap_above_maximum", _in_range(summary.get("mean_rater_gap"), 0, _MAX_HUMAN_GAP)),
    ) if not ok]


def _metric_failures(holdout):
    baseline = holdout.get("mean_baseline_mae")
    usable_baseline = _in_range(baseline, .0001, 100)
    return [reason for reason, ok in (
        ("correlation_below_minimum", _in_range(holdout.get("correlation"), _MIN_CORRELATION, 1)),
        ("mae_above_maximum", _in_range(holdout.get("mae"), 0, _MAX_MAE)),
        ("speaker_mae_above_maximum", _in_range(holdout.get("worst_speaker_mae"), 0, _MAX_SPEAKER_MAE)),
        ("baseline_improvement_below_minimum", usable_baseline
         and _in_range(holdout.get("mae"), 0, baseline * _BASELINE_RATIO)),
    ) if not ok]


def _validation_passed(train, holdout):
    return not (_partition_failures(train, _MIN_TRAIN_ROWS, _MIN_TRAIN_SPEAKERS)
                or _partition_failures(holdout, _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS)
                or _metric_failures(holdout))


def _xy(rows):
    x = np.array([[1, *features] for _, features, _, _ in rows])
    y = np.array([label for _, _, label, _ in rows])
    counts = Counter(speaker for speaker, *_ in rows)
    weights = np.array([1 / counts[speaker] for speaker, *_ in rows])
    return x, y, weights


def _fit_axis(train, holdout, names):
    training, validation = _partition_summary(train), _partition_summary(holdout)
    exclusions = {"train": _partition_failures(training, _MIN_TRAIN_ROWS, _MIN_TRAIN_SPEAKERS),
                  "holdout": _partition_failures(validation, _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS)}
    validation.update(correlation=None, mae=None, mean_baseline_mae=None, worst_speaker_mae=None, speaker_mean_bias=None)
    audit = {"train": training, "holdout": validation, "gate_failures": exclusions}
    if len(train) <= len(names) or not holdout:
        return None, audit | {"reason": "insufficient_rated_data"}
    x, y, weights = _xy(train)
    scaled = np.sqrt(weights)
    coefficients, _, rank, _ = np.linalg.lstsq(x * scaled[:, None], y * scaled, rcond=None)
    coefficient_list = coefficients.tolist()
    if rank < len(names) + 1 or not _usable_coefficients(coefficient_list, len(names) + 1):
        return None, audit | {"reason": "unstable_fit", "fit_rank": int(rank),
                             "required_fit_rank": len(names) + 1, "acoustic_coefficient": float(coefficients[1])}
    lower, upper = x[:, 1:].min(axis=0), x[:, 1:].max(axis=0)
    support = [[float(first), float(last)] for first, last in zip(lower, upper, strict=True)]
    supported = [row for row in holdout if all(low <= value <= high
                 for value, (low, high) in zip(row[1], support, strict=True))]
    validation.update(_partition_summary(supported), before_training_support=len(holdout),
                      in_training_support=len(supported), outside_training_support=len(holdout) - len(supported))
    exclusions["holdout"] = _partition_failures(validation, _MIN_HOLDOUT_ROWS, _MIN_HOLDOUT_SPEAKERS)
    if not supported:
        return None, audit | {"reason": "no_shared_feature_range"}
    hx, hy, hw = _xy(supported)
    predictions = np.clip(hx @ coefficients, 0, 100)
    speaker_offsets = defaultdict(list)
    for (speaker, *_), predicted, label in zip(supported, predictions, hy, strict=True):
        speaker_offsets[speaker].append((predicted, label))
    means = np.array([np.mean(entries, axis=0) for entries in speaker_offsets.values()])
    # Weight speakers equally while keeping utterance-level differences within each speaker.
    correlation = _weighted_correlation(predictions, hy, hw)
    validation.update({"correlation": round(correlation, 6),
                              "mae": round(float(np.average(abs(predictions - hy), weights=hw)), 6),
                              "mean_baseline_mae": round(float(np.average(abs(np.average(y, weights=weights) - hy),
                                                                           weights=hw)), 6),
                              "worst_speaker_mae": round(max(float(np.mean([abs(a - b) for a, b in entries]))
                                                              for entries in speaker_offsets.values()), 6),
                              "speaker_mean_bias": round(float((means[:, 0] - means[:, 1]).mean()), 6)})
    exclusions["metrics"] = _metric_failures(validation)
    if exclusions["train"] or exclusions["holdout"]:
        return None, audit | {"reason": "insufficient_rated_data"}
    if exclusions["metrics"]:
        return None, audit | {"reason": "holdout_thresholds_failed"}
    result = {"features": list(names), "coefficients": coefficient_list, "support": support,
              "training": training, "validation": validation}
    return result, audit | {"reason": "validated"}


def _weighted_correlation(predictions, labels, weights):
    first = predictions - np.average(predictions, weights=weights)
    second = labels - np.average(labels, weights=weights)
    denominator = math.sqrt(np.average(first ** 2, weights=weights) * np.average(second ** 2, weights=weights))
    return max(-1.0, min(1.0, float(np.average(first * second, weights=weights) / denominator))) if denominator else 0.0


def fit_calibration(rows, pipeline, dataset_sha256, *, scope=ARTICLE_SCORE_SCOPE, dataset=None):
    if scope not in (ARTICLE_SCORE_SCOPE, SHORT_SENTENCE_SCOPE):
        raise CalibrationError("Choose a recognized calibration scope")
    speakers = {"train": set(), "holdout": set()}
    for row in rows:
        speaker, split = row["speaker"], row["split"]
        if not isinstance(speaker, str) or not speaker or split not in speakers:
            raise CalibrationError("Each example needs a speaker and a train or holdout split")
        speakers[split].add(speaker)
    if speakers["train"] & speakers["holdout"]:
        raise CalibrationError("An individual speaker appears in both training and holdout")
    models, audit = {}, {}
    for label, names in FEATURES.items():
        train, holdout = (_axis_rows([row for row in rows if row["split"] == split], label, names)
                          for split in ("train", "holdout"))
        model, audit[label] = _fit_axis(train, holdout, names)
        if model is not None:
            models[label] = model
    return {"version": VERSION, "pipeline": pipeline, "dataset_sha256": dataset_sha256, "speaker_disjoint": True,
            "scope": scope, "dataset": dataset, "models": models, "audit": audit}


def evaluate_calibration(calibration, pipeline, features, *, scope):
    if (not isinstance(calibration, dict) or calibration.get("version") != VERSION
            or calibration.get("speaker_disjoint") is not True
            or not _HASH.fullmatch(str(calibration.get("dataset_sha256", "")))
            or not isinstance(calibration.get("models"), dict)):
        return None, {}, "invalid_calibration"
    if calibration.get("pipeline") != pipeline or calibration.get("scope", ARTICLE_SCORE_SCOPE) != scope:
        return None, {}, "calibration_mismatch"
    scores = {"version": VERSION, "scope": scope, "pronunciation_accuracy": None, "overall": None,
              "dimensions": {}, "basis": {}}
    reasons = dict.fromkeys(FEATURES, "not_validated")
    for label, feature_names in FEATURES.items():
        model = calibration["models"].get(label)
        if not isinstance(model, dict) or model.get("features") != list(feature_names):
            continue
        training, validation = model.get("training"), model.get("validation")
        if (not isinstance(training, dict) or not isinstance(validation, dict)
                or not _validation_passed(training, validation)):
            continue
        if scope == SHORT_SENTENCE_SCOPE and validation.get("in_training_support") != validation["observations"]:
            continue
        support, coefficients = model.get("support"), model.get("coefficients")
        if (not isinstance(support, list) or len(support) != len(feature_names)
                or not _usable_coefficients(coefficients, len(feature_names) + 1)):
            continue
        inputs = [features.get(name) for name in feature_names]
        if not all(_in_range(value) for value in inputs):
            reasons[label] = "insufficient_axis_evidence"
            continue
        if not all(isinstance(limits, list) and len(limits) == 2 and _in_range(limits[0]) and _in_range(limits[1])
                   and limits[0] < limits[1] and _in_range(value, *limits)
                   for value, limits in zip(inputs, support, strict=True)):
            reasons[label] = "outside_feature_range"
            continue
        raw = sum(x * coefficient for x, coefficient in zip([1, *inputs], coefficients, strict=True))
        score = round(max(0, min(raw, 100)), 1)
        destination = scores["dimensions"] if label in ("vowels", "consonants") else scores
        destination[label] = score
        scores["basis"][label] = {"dataset_sha256": calibration["dataset_sha256"], "validation": validation,
                                   "source": "independent_human_ratings"}
        reasons.pop(label)
    if not scores["basis"]:
        for reason in ("outside_feature_range", "insufficient_axis_evidence"):
            if reason in reasons.values():
                return None, reasons, reason
        return None, reasons, "no_validated_dimensions"
    identity = {key: calibration[key] for key in ("version", "pipeline", "dataset_sha256", "models")}
    if "scope" in calibration:
        identity.update(scope=scope, dataset=calibration.get("dataset"))
    try:
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, RecursionError):
        return None, {}, "invalid_calibration"
    scores["calibration_id"] = sha256(payload.encode("utf-8")).hexdigest()
    return scores, reasons, "held_out_speakers"


def calibrated_scores(calibration, pipeline, features, *, scope=ARTICLE_SCORE_SCOPE):
    return evaluate_calibration(calibration, pipeline, features, scope=scope)[0]
