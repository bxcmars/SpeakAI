"""Apply the PR #25 rule once to new L2-ARCTIC speakers and prompts."""

from collections import Counter
from hashlib import sha256
import json

import numpy as np

from server.asr import read_pcm_samples
from .fetch_l2arctic_pilot import HOLDOUT, HOLDOUT_ROOT, PILOT_PROMPTS, REVISION, ROOT, SPEAKERS
from .pronunciada_eval import _hash, RELEASE, WEIGHTS
from .pronunciada_phone_diagnosis import (
    REPORTS, classified_pairs, coverage, metrics, ranking, read_rows, speaker_split, threshold_metrics, timing, write_json,
)

# Exact PR #25 development decision. Do not estimate anything on this split.
THRESHOLD = 0.8883210098362286
SEED = 20261213


def check_split(root, pilot):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if (manifest["revision"] != REVISION or set(HOLDOUT) & set(SPEAKERS)
            or Counter(row["speaker"] for row in cases) != Counter(dict.fromkeys(HOLDOUT, 6))
            or len({row["id"] for row in cases}) != len(cases)):
        raise ValueError("Unexpected release, speaker split or recording count")

    def fingerprints(directory, key):
        signal = read_pcm_samples(directory / "pcm16" / key / "reading.wav")
        text = (directory / (key + ".txt")).read_text(encoding="utf-8-sig")
        return sha256(signal.tobytes()).hexdigest(), " ".join(text.casefold().split())

    old = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))["cases"]
    audio, prompts = map(set, zip(*(fingerprints(pilot, row["id"]) for row in old)))
    for row in cases:
        prefix = row["speaker"] + "_"
        if not row["id"].startswith(prefix) or row["id"][len(prefix):] in PILOT_PROMPTS:
            raise ValueError("Unexpected speaker or repeated prompt")
        digest, text = fingerprints(root, row["id"])
        if digest in audio or text in prompts:
            raise ValueError("Duplicate PCM or text shared with pilot")
        audio.add(digest)
    return {c["id"]: c["speaker"] for c in cases}


def intervals(speakers):
    # Sample speakers, keeping their utterances and phone labels together.
    counts = np.array([[entry["counts"][key] for key in ("tp", "fp", "fn")] for entry in speakers])
    sample = np.random.default_rng(SEED).integers(len(counts), size=(10000, len(counts)))
    tp, fp, fn = counts[sample].sum(axis=1).T

    def interval(denominator):
        valid = denominator > 0
        values = tp[valid] / denominator[valid]
        return {"bounds": np.quantile(values, [.025, .975]).tolist() if len(values) else None,
                "defined_draws": len(values)}

    return {"precision": interval(tp + fp), "recall": interval(tp + fn)}


def summarize(rows):
    pairs = list(classified_pairs(rows, "model_score"))
    overall = threshold_metrics(pairs, THRESHOLD)
    speakers = {}
    for speaker in sorted({r["speaker"] for r in rows}):
        subset = [r for r in rows if r["speaker"] == speaker]
        speakers[speaker] = threshold_metrics(classified_pairs(subset, "model_score"), THRESHOLD)
    actual = sum(p["error"] for r in rows for p in r["phones"])
    return {
        "threshold_le": THRESHOLD, "release_evidence": False, "coverage": coverage(rows),
        "pooled": overall, "speakers": speakers, "bootstrap_95": intervals(list(speakers.values())),
        "all_errors": actual, "recall_including_unpaired": overall["counts"]["tp"] / actual if actual else None,
        "legacy": metrics(classified_pairs(rows, "predicted_error")), "ranking": ranking(pairs),
        "timing": timing(rows), "inference_seconds": sum(row.get("elapsed_seconds", 0) for row in rows),
        "by_error": {tag: threshold_metrics(classified_pairs([
            dict(row, phones=[p for p in row["phones"] if p["annotation_type"] == tag]) for row in rows
        ], "model_score"), THRESHOLD)["counts"] for tag in ("s", "d")},
    }


def main():
    ids = check_split(HOLDOUT_ROOT, ROOT)
    policy = json.loads((REPORTS / "phone-diagnosis-v1/policy.json").read_text(encoding="utf-8"))
    if (policy["l2_speakers"] != speaker_split() or policy["rules"]["l2_model_score"]["threshold_le"] != THRESHOLD
            or policy["l2_predictions_sha256"] != _hash(ROOT / "predictions.jsonl")):
        raise ValueError("PR #25 policy or pilot predictions changed")
    path = HOLDOUT_ROOT / "predictions.jsonl"
    rows = read_rows(path, "test", HOLDOUT)
    if {row["id"]: row["speaker"] for row in rows} != ids:
        raise ValueError("Predictions differ from the checked split")
    result = summarize(rows)
    result.update(revision=REVISION, model=RELEASE, fp16_sha256=WEIGHTS["fp16"][1],
                  manifest_sha256=_hash(HOLDOUT_ROOT / "manifest.json"), predictions_sha256=_hash(path))
    write_json(REPORTS / "holdout-v1.json", result)
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    main()
