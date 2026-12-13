"""Measure the pinned Pronunciada Python scorer on saved English PCM outside the app."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import file_digest
from importlib.metadata import version
import json
import logging
from math import isfinite
from numbers import Real
import os
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter, process_time
import unicodedata

from server.asr import RATE, TOKEN, normalize_token, read_pcm_samples
from server.pronunciation import _edit_paths

from .calibrate_app_scores import _pilot_rows
from .convert_speechocean762 import _INSERTION, _VOWELS, _base_phone, _target_score


RELEASE = "1.3.0"
MODEL_FOLDER = Path("models/zipa-small-crctc-500k")
WEIGHTS = {
    "q4": ("model.q4.onnx", "17156f4e9342140d795fc24f65637a51109a0c5f4958771801f5fbfa4dc042d5"),
    "fp16": ("model.fp16.onnx", "d45770f69fe348cb60ffd3a6ce797d041ffeed83b939c480e0585ed8e3e4474d"),
    "fp32": ("model.onnx", "ec62e6f583cc3658c6a28a8841c65a6343e8c4b8b350ce1fd5bd8c717c280d96"),
}
CORE_AXES = ("pronunciation_accuracy", "overall", "vowels", "consonants")
_SENTENCE_FIELDS = {"pronunciation_accuracy": "accuracy", "overall": "total",
                    "fluency": "fluency", "prosody": "prosodic"}
_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ə", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "EH": "ɛ", "ER": "ɚ", "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ",
    "OY": "ɔɪ", "UH": "ʊ", "UW": "u", "B": "b", "CH": "tʃ", "D": "d",
    "DH": "ð", "F": "f", "G": "g", "HH": "h", "JH": "dʒ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s",
    "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j",
    "Z": "z", "ZH": "ʒ",
}
_IPA_VARIANTS = {"ɫ": "l", "l̴": "l", "ɡ": "g", "ɝ": "ɚ", "əɹ": "ɚ", "ɹ̩": "ɚ",
                 "ə˞": "ɚ", "ɜ˞": "ɚ", "ʌ": "ə", "ɐ": "ə"}
_LOGGER = logging.getLogger(__name__)
_worker = None


def _score(value, limit=100):
    return float(value) if isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= limit else None


def _average(values, maximum):
    recorded = [score for value in values if (score := _score(value, maximum)) is not None]
    return 100 * fmean(recorded) / maximum if len(recorded) >= 2 else None


def _grade(value):
    score = _score(value, 1)
    return score * 100 if score is not None else None


def _word_key(text):
    return tuple(normalize_token(token) for token in TOKEN.findall(text)) if isinstance(text, str) else ()


def _phone_key(text):
    if not isinstance(text, str):
        return ""
    plain = unicodedata.normalize("NFC", text).translate(str.maketrans("", "", "ːˑʰˈˌ͜͡"))
    return _IPA_VARIANTS.get(plain, plain)


def unique_matches(expected, observed):
    """Return only exact pairs that have one position across all optimal edit paths."""
    _, choices = _edit_paths(expected, observed)
    pairs = {}
    for candidate, options in enumerate(choices):
        if len(options) == 1 and None not in options:
            ((position, target),) = options
            if target and target == observed[candidate]:
                pairs[position] = candidate
    return pairs


def _phone_labels(word, phones):
    scores = [[] for _ in phones]
    for notation in word.get("phones") or []:
        if not isinstance(notation, str):
            continue
        tokens = [item for item in notation.split() if not _INSERTION.fullmatch(item)]
        if len(tokens) != len(phones):
            continue
        for ref, token, entries in zip(phones, tokens, scores, strict=True):
            rating = _target_score(token, ref)
            if type(rating) is int:
                entries.append(rating)
    return scores


def _majority_phone_error(ratings):
    zeros = ratings.count(0)
    if len(ratings) < 3 or zeros * 2 == len(ratings):
        return None
    return zeros * 2 > len(ratings)


def _time_slice(item):
    start, stop = item.get("start"), item.get("end")
    if all(isinstance(value, Real) and isfinite(value) for value in (start, stop)) and 0 <= start <= stop:
        return [float(start), float(stop)]
    return None


def _granular(raw, model_words, return_predictions):
    reference_words = raw.get("words") or []
    word_matches = unique_matches([_word_key(word.get("text")) for word in reference_words],
                                  [_word_key(word.get("text")) for word in model_words])
    word_pairs, phone_pairs = [], []
    for index, word in enumerate(reference_words):
        candidate = model_words[word_matches[index]] if index in word_matches else {}
        word_pairs.append({
            "reference": word.get("text"), "candidate": candidate.get("text"),
            "label": _average(word.get("accuracy") or [], 10),
            "prediction": _grade(candidate.get("score")) if return_predictions else None,
            "stress_label": _average([float(value == 10) for value in (word.get("stress") or []) if value in (5, 10)], 1),
            "stress_prediction": _grade(candidate.get("stress_prob")) if return_predictions else None,
            "interval": _time_slice(candidate), "omitted": candidate.get("omitted"),
        })
        arpabet = [_base_phone(phone) for phone in (word.get("ref-phones") or "").split()]
        observed = candidate.get("phones") or []
        phone_matches = unique_matches([_IPA.get(phone, "") for phone in arpabet],
                                       [_phone_key(phone.get("ipa")) for phone in observed])
        for position, (ref, ratings) in enumerate(zip(arpabet, _phone_labels(word, arpabet), strict=True)):
            predicted = observed[phone_matches[position]] if position in phone_matches else {}
            probability = _score(predicted.get("prob"), 1) if return_predictions else None
            phone_pairs.append({
                "reference": ref, "candidate": ref if predicted else None, "candidate_ipa": predicted.get("ipa"),
                "word_index": index, "interval": _time_slice(predicted),
                "label": _average(ratings, 2), "prediction": _grade(predicted.get("score")) if return_predictions else None,
                "error": _majority_phone_error(ratings),
                "predicted_error": probability < .5 if probability is not None else None,
            })
    return word_pairs, phone_pairs


def evaluation_row(item, native=None, *, reason=None):
    raw = item.get("raw") or {}
    labels = {axis: _average([review.get(axis) for review in item.get("ratings", [])], 100) for axis in CORE_AXES}
    labels.update(fluency=_average(raw.get("fluency") or [], 10),
                  prosody=_average(raw.get("prosodic") or [], 10),
                  completeness=_average(raw.get("completeness") or [], 1))
    native = native or {}
    settings = native.get("audio") or {}
    forbidden = settings.get("retry_recommended") is True
    reason = reason or ("native_retry_recommended" if forbidden else None)
    word_pairs, phones = _granular(raw, native.get("words") or [], return_predictions=not forbidden and reason is None)
    raw_predictions = {axis: _grade((native.get("scores") or {}).get(field)) for axis, field in _SENTENCE_FIELDS.items()}
    raw_predictions["completeness"] = _grade(native.get("completeness"))
    predictions = {} if reason else dict(raw_predictions)
    if not reason:
        for axis, vowels in (("vowels", True), ("consonants", False)):
            values = [phone["prediction"] for phone in phones
                      if phone["reference"] is not None and (phone["reference"] in _VOWELS) == vowels]
            if values and all(value is not None for value in values):
                predictions[axis] = fmean(values)
    usable = {axis: value for axis, value in predictions.items() if value is not None}
    return {
        "id": item["id"], "speaker": item.get("speaker"), "split": item.get("split", "independent"),
        "labels": {axis: value for axis, value in labels.items() if value is not None},
        "predictions": usable, "raw_predictions": {axis: value for axis, value in raw_predictions.items() if value is not None},
        "word_count": len(_word_key(item["reference"])), "word_pairs": word_pairs, "phones": phones,
        "reason": reason or (None if usable else "native_dimensions_unavailable"),
        "audio_quality": "retry_recommended" if forbidden else _quality_group(settings),
        "quality_issues": settings.get("issues", []), "warnings": native.get("warnings", []),
        "timings_valid": _valid_timing(native.get("words") or [], settings.get("duration_s")),
    }


def _quality_group(settings):
    snr = settings.get("snr_db")
    if not isinstance(snr, Real) or not isfinite(snr):
        return "unknown"
    return "snr_below_15db" if snr < 15 else "snr_15_to_25db" if snr < 25 else "snr_at_least_25db"


def _valid_timing(words, duration):
    if not words or not isinstance(duration, Real) or not isfinite(duration):
        return None
    previous = 0
    for word in words:
        span = _time_slice(word)
        if span is None or span[0] < previous - .021 or span[1] > duration + .021:
            return False
        previous = span[1]
        for candidate in word.get("phones") or []:
            phone = _time_slice(candidate)
            if phone is None or phone[0] < max(0, span[0] - .021) or phone[1] > min(duration, span[1]) + .021:
                return False
    return True


def _offline_hook(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
        raise RuntimeError("Pronunciada experiment uses verified local weights and forbids network access")


def _init(precision, threads):
    global _worker
    import pronunciada
    import psutil

    sys.addaudithook(_offline_hook)
    started = perf_counter()
    scorer = pronunciada.Scorer("en", precision=precision, strictness=0.5, threads=threads, cache_size=0)
    _worker = scorer, psutil.Process(), perf_counter() - started


def _record(item, directory, details):
    scorer, process, loaded = _worker
    start, cpu = perf_counter(), process_time()
    try:
        samples = read_pcm_samples(directory / item["wav"])
        native = scorer.score((samples, RATE), item["reference"]).to_dict()
    except Exception as error:
        _LOGGER.warning("%s: %s", item["id"], error)
        return evaluation_row(item, reason=type(error).__name__)
    row = evaluation_row(item, native)
    memory = process.memory_info()
    row.update(duration_seconds=len(samples) / RATE, elapsed_seconds=perf_counter() - start,
               cpu_seconds=process_time() - cpu, rss_bytes=memory.rss,
               peak_rss_bytes=getattr(memory, "peak_wset", memory.rss), model_load_seconds=loaded)
    if details:
        row["native"] = native
    return row


def _hash(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def _json_scalar(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Unsupported metric dtype {type(value).__name__}")


def _completed(output, configuration):
    meta = output.with_suffix(output.suffix + ".meta.json")
    if meta.exists() or output.exists():
        stored = json.loads(meta.read_text(encoding="utf-8"))
        if stored != configuration:
            raise ValueError("The existing result's configuration differs; choose a separate output path")
        if output.exists():
            return {json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines() if line}
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    return set()


def _write(row, handle):
    handle.write(json.dumps(row, allow_nan=False, default=_json_scalar) + "\n")
    handle.flush()


def _options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", choices=("train", "test", "independent"), required=True)
    parser.add_argument("--precision", choices=WEIGHTS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("local/models/pronunciada"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="deterministic training-only development sample size")
    parser.add_argument("--details", action="store_true", help="include native evidence for separate listening receipts")
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1 or (args.limit is not None and (args.split != "train" or args.limit < 1)):
        parser.error("Use a positive process and thread count; --limit is training-only")
    return args


def main():
    args = _options()
    logging.basicConfig()
    if version("pronunciada") != RELEASE:
        raise ValueError(f"Use the pinned Pronunciada {RELEASE} experiment overlay")
    filename, expected_hash = WEIGHTS[args.precision]
    if _hash(args.cache / MODEL_FOLDER / filename) != expected_hash:
        raise ValueError(f"The local {filename} does not match the published digest")
    overrides = set(os.environ).intersection({"PRONUNCIADA_BACKBONE", "PRONUNCIADA_ORT_OPTIONS",
                                              "PRONUNCIADA_SENTENCE_HEAD", "PRONUNCIADA_SOUND_SCORE"})
    if overrides:
        raise ValueError(f"Remove experimental environment overrides: {sorted(overrides)}")
    os.environ["PRONUNCIADA_CACHE"] = str(args.cache.resolve())
    os.environ["PRONUNCIADA_KEEP_DOWNLOAD"] = "1"
    native_split = {"test": "holdout", "train": "train", "independent": "independent"}[args.split]
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["recordings"]
    rows = [row for row in manifest if row.get("split", "independent") == native_split]
    if args.limit:
        rows = _pilot_rows(rows, args.limit)
    if not rows:
        raise ValueError("No inputs matched this split in the manifest")
    configuration = {"release": RELEASE, "weights_sha256": expected_hash, "precision": args.precision,
                     "split": args.split, "limit": args.limit, "threads": args.threads, "workers": args.workers,
                     "manifest_sha256": _hash(args.manifest), "details": args.details, "device": "cpu"}
    completed = _completed(args.output, configuration)
    worker = partial(_record, directory=args.manifest.resolve().parent, details=args.details)
    started = perf_counter()
    with args.output.open("a", encoding="utf-8") as handle:
        if args.split == "test":
            for item in manifest:
                if item["split"] == "train" and item["id"] not in completed:
                    _write(evaluation_row(item, reason="train_labels_only"), handle)
        pending = [item | {"split": args.split} for item in rows if item["id"] not in completed]
        if not pending:
            return 0
        if args.workers == 1:
            _init(args.precision, args.threads)
            results = map(worker, pending)
            _consume(results, pending, handle, started)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                                     initargs=(args.precision, args.threads)) as pool:
                _consume(pool.map(worker, pending), pending, handle, started)
    return 0


def _consume(results, pending, handle, started):
    for index, row in enumerate(results, 1):
        _write(row, handle)
        if index % 25 == 0 or index == len(pending):
            print(f"{index}/{len(pending)} recordings ({perf_counter() - started:.1f}s)", file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
