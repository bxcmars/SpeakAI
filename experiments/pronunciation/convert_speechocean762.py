"""Convert an extracted SpeechOcean762 release to a local calibration manifest."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path, PureWindowsPath
import re
import sys
import wave

from server.asr import MAX_SECONDS, RATE, TOKEN, normalize_token


_SPLITS = {"train": "train", "holdout": "test"}
_EXPERTS = 5
_SENTENCE_AXES = {"pronunciation_accuracy": "accuracy", "overall": "total"}
_PHONE_AXES = ("vowels", "consonants")
_AXES = (*_SENTENCE_AXES, *_PHONE_AXES)
# CMUdict's 39 base phones. Stress suffixes are normalized separately.
_VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
_CONSONANTS = frozenset("B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split())
_PHONE = re.compile(r"([A-Z]+)[012]?")
_INSERTION = re.compile(r"\[[^\[\]\s]+\]")
_MALFORMED = object()


@dataclass(frozen=True)
class SourceRecording:
    key: str
    speaker: str
    reference: str
    wav: Path
    fingerprint: str


def _contained(root, path):
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path is outside the dataset directory: {path}")
    return path


def _read_index(root, source_split, filename):
    path = _contained(root, root / source_split / filename)
    index = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split(maxsplit=1)
        if not fields:
            continue
        if len(fields) != 2 or fields[0] in index:
            raise ValueError(f"{source_split}/{filename}:{number} needs a unique utterance ID and value")
        key, value = fields
        index[key] = value.rstrip()
    return index


def _wav_path(root, key, value):
    entry = PureWindowsPath(value)
    if (entry.anchor or ".." in entry.parts or entry.suffix.lower() != ".wav"
            or re.search(r'[<>:"|?*\x00-\x1f]', value)
            or any(PureWindowsPath(part).is_reserved() for part in entry.parts)):
        raise ValueError(f"{key} needs a dataset-relative WAV path in wav.scp: {value!r}")
    return _contained(root, root.joinpath(*entry.parts))


def _pcm_fingerprint(path, key):
    with wave.open(str(path), "rb") as source:
        count = source.getnframes()
        if ((source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2)
                or not 0 < count <= MAX_SECONDS * RATE):
            raise ValueError(f"{key} needs a mono PCM16 WAV at {RATE} Hz, up to {MAX_SECONDS} seconds")
        samples = source.readframes(count)
    if len(samples) != count * 2:
        raise ValueError(f"{key} has incomplete PCM samples")
    return sha256(samples).hexdigest()


def _source_recordings(root, *, train_only):
    partitions = {}
    for split, source_split in _SPLITS.items():
        if train_only and split != "train":
            continue
        texts, speakers, wavs = (_read_index(root, source_split, name) for name in ("text", "utt2spk", "wav.scp"))
        if not texts or texts.keys() != speakers.keys() or texts.keys() != wavs.keys():
            raise ValueError(f"{source_split}: text, utt2spk and wav.scp must have the same nonempty utterance IDs")
        if any(len(speaker.split()) != 1 for speaker in speakers.values()):
            raise ValueError(f"{source_split}/utt2spk needs exactly one speaker ID per utterance")
        rows = []
        for key, text in sorted(texts.items()):
            wav = _wav_path(root, key, wavs[key])
            rows.append(SourceRecording(key, speakers[key], text, wav, _pcm_fingerprint(wav, key)))
        partitions[split] = rows

    train, holdout = partitions["train"], partitions.get("holdout", [])
    for field, label in (("speaker", "An individual speaker"), ("key", "An utterance ID"), ("fingerprint", "PCM audio")):
        training = {getattr(row, field): row.key for row in train}
        for row in holdout:
            if getattr(row, field) in training:
                raise ValueError(f"{label} appears in both official splits: "
                                 f"{training[getattr(row, field)]}, {row.key}")
    return partitions


def _expert_value(values, index):
    if values is None:
        return None
    if not isinstance(values, list) or len(values) > _EXPERTS:
        return _MALFORMED
    return values[index] if index < len(values) else None


def _sentence_score(values, index):
    value = _expert_value(values, index)
    if value is None:
        return None
    return value * 10 if type(value) in (int, float) and 0 <= value <= 10 else _MALFORMED


def _base_phone(value):
    match = _PHONE.fullmatch(value.upper())
    if match is None:
        return None
    phone = match[1]
    return phone if phone in _VOWELS or phone in _CONSONANTS else None


def _target_score(notation, reference):
    if notation.startswith("{") and notation.endswith("}"):
        phone, points = notation[1:-1], 1
    elif notation.startswith("(") and notation.endswith(")"):
        phone, points = notation[1:-1], 0
    else:
        phone, points = notation, 2
    return points if _base_phone(phone) == reference else _MALFORMED


def _word_scores(word, index):
    if not isinstance(word, dict):
        return dict.fromkeys(_PHONE_AXES, [_MALFORMED])
    phones = word.get("ref-phones")
    if phones is None or (isinstance(phones, str) and not phones.strip()):
        return dict.fromkeys(_PHONE_AXES, [None])
    reference = [_base_phone(phone) for phone in phones.split()] if isinstance(phones, str) else [None]
    if None in reference:
        return dict.fromkeys(_PHONE_AXES, [_MALFORMED])

    categories = ["vowels" if phone in _VOWELS else "consonants" for phone in reference]
    value = _expert_value(word.get("phones"), index)
    if value is None or (isinstance(value, str) and not value.strip()):
        return {axis: [None] for axis in categories}
    tokens = [token for token in value.split() if not _INSERTION.fullmatch(token)] if isinstance(value, str) else []
    if len(tokens) != len(reference):
        return {axis: [_MALFORMED] for axis in categories}
    scores = defaultdict(list)
    for axis, token, phone in zip(categories, tokens, reference, strict=True):
        scores[axis].append(_target_score(token, phone))
    return scores


def _phone_scores(words, index):
    if words is None or words == []:
        return dict.fromkeys(_PHONE_AXES)
    if not isinstance(words, list):
        return dict.fromkeys(_PHONE_AXES, _MALFORMED)
    targets = {axis: [] for axis in _PHONE_AXES}
    for word in words:
        for axis, scores in _word_scores(word, index).items():
            targets[axis].extend(scores)
    # Withhold any axis whose reference-phone denominator could not be fully scored.
    results = dict.fromkeys(_PHONE_AXES)
    for axis, values in targets.items():
        if _MALFORMED in values:
            results[axis] = _MALFORMED
        elif values and None not in values:
            results[axis] = 50 * sum(values) / len(values)
    return results


def _reference_words(text):
    return tuple(normalize_token(token) for token in TOKEN.findall(text)) if isinstance(text, str) else ()


def _ratings(raw, reference):
    if isinstance(raw, dict):
        expected = _reference_words(reference)
        annotated = raw.get("text")
        if annotated is not None and _reference_words(annotated) != expected:
            raw = _MALFORMED
        else:
            words = raw.get("words")
            if isinstance(words, list):
                recorded = tuple(token for word in words if isinstance(word, dict)
                                 for token in _reference_words(word.get("text")))
                if recorded != expected:
                    words = _MALFORMED
    for index in range(_EXPERTS):
        if raw is None:
            yield dict.fromkeys(_AXES)
        elif not isinstance(raw, dict):
            yield dict.fromkeys(_AXES, _MALFORMED)
        else:
            yield {**{axis: _sentence_score(raw.get(name), index) for axis, name in _SENTENCE_AXES.items()},
                   **_phone_scores(words, index)}


def _convert_partition(split, rows, scores, output_dir):
    axis_counts = {axis: Counter() for axis in _AXES}
    candidates = defaultdict(list)
    for row in rows:
        raw = scores.get(row.key)
        ratings = []
        coverage = Counter()
        for index, expert in enumerate(_ratings(raw, row.reference), 1):
            rating = {"rater": f"expert_{index}"}
            for axis, value in expert.items():
                if value is None:
                    axis_counts[axis]["missing_ratings"] += 1
                elif value is _MALFORMED:
                    axis_counts[axis]["unparseable_ratings"] += 1
                else:
                    axis_counts[axis]["valid_ratings"] += 1
                    coverage[axis] += 1
                    rating[axis] = value
            if len(rating) > 1:
                ratings.append(rating)
        supported = [axis for axis, count in coverage.items() if count >= 2]
        for axis in supported:
            axis_counts[axis]["source_recordings_with_two_ratings"] += 1
        candidates[row.fingerprint].append((row, raw, ratings, supported, sum(coverage.values())))

    records, duplicates, insufficient = [], [], []
    for equivalents in candidates.values():
        # Prefer more usable axes, then more valid labels, then the lexicographically first ID.
        equivalents.sort(key=lambda item: (-len(item[3]), -item[4], item[0].key))
        (row, raw, ratings, supported, _), *rejected = equivalents
        duplicates.extend({"id": other.key, "retained_id": row.key if supported else None, "raw": other_raw}
                          for other, other_raw, *_ in rejected)
        if not supported:
            insufficient.append({"id": row.key, "raw": raw})
            continue
        for axis in supported:
            axis_counts[axis]["retained_recordings_with_two_ratings"] += 1
        records.append({
            "id": row.key, "speaker": row.speaker, "split": split, "source": "human",
            "reference": row.reference, "wav": Path(relpath(row.wav, output_dir)).as_posix(),
            "ratings": ratings, "raw": raw,
        })
    counts = ("valid_ratings", "missing_ratings", "unparseable_ratings",
              "source_recordings_with_two_ratings", "retained_recordings_with_two_ratings")
    audit = {
        "source_split": _SPLITS[split],
        "source_recordings": len(rows),
        "source_speakers": len({row.speaker for row in rows}),
        "retained_recordings": len(records),
        "retained_speakers": len({record["speaker"] for record in records}),
        "duplicates": sorted(duplicates, key=lambda item: item["id"]),
        "insufficient_ratings": sorted(insufficient, key=lambda item: item["id"]),
        "axes": {axis: {count: axis_counts[axis][count] for count in counts} for axis in _AXES},
    }
    return sorted(records, key=lambda record: record["id"]), audit


def convert(dataset, output_dir, *, train_only=False):
    """Return a serializable calibration manifest and source coverage audit."""
    root = dataset.resolve()
    partitions = _source_recordings(root, train_only=train_only)
    scores_path = _contained(root, root / "resource/scores-detail.json")
    try:
        raw_scores = scores_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        scores_path = _contained(root, root / "scores-detail.json")
        raw_scores = scores_path.read_text(encoding="utf-8-sig")
    scores = json.loads(raw_scores)
    if not isinstance(scores, dict):
        raise ValueError("scores-detail.json must be an object keyed by utterance ID")

    manifest = {"dataset": "speechocean762", "rubric_version": "reading_rubric_0_100_v1",
                "score_scope": "short_sentence", "recordings": []}
    if train_only:
        manifest["training_only"] = True
    audit = {
        "dataset": "speechocean762", "expert_count": _EXPERTS,
        "source_score_file": scores_path.relative_to(root).as_posix(),
        "source_speakers_disjoint": None if train_only else True, "source_pcm_disjoint": None if train_only else True,
        "unmatched_score_ids": None if train_only else sorted(scores.keys() - {
            row.key for rows in partitions.values() for row in rows}),
        "splits": {},
    }
    for split, rows in partitions.items():
        records, audit["splits"][split] = _convert_partition(split, rows, scores, output_dir)
        manifest["recordings"].extend(records)
    return manifest, audit


def _write_outputs(outputs):
    created = []
    try:
        for path, data in outputs:
            payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8", newline="\n") as output:
                created.append(path)
                output.write(payload + "\n")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="extracted directory containing train, test, resource and WAVE")
    parser.add_argument("manifest", type=Path, help="output JSON with paths relative to its directory")
    parser.add_argument("--audit", type=Path, help="output JSON for audit (default: <manifest-stem>.audit.json)")
    parser.add_argument("--train-only", action="store_true", help="convert only official training data for an acoustic pilot")
    args = parser.parse_args()
    audit_path = args.audit or args.manifest.with_suffix(".audit.json")
    try:
        if args.manifest.resolve() == audit_path.resolve():
            raise ValueError("Choose different paths for the manifest and audit")
        manifest, audit = convert(args.dataset, args.manifest.parent.resolve(), train_only=args.train_only)
        _write_outputs(((args.manifest, manifest), (audit_path, audit)))
    except (OSError, ValueError, wave.Error, EOFError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Saved {len(manifest['recordings'])} recordings to {args.manifest} and audit to {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
