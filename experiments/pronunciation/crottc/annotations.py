"""Read manual targets, perceived phones and edit labels separately from inference."""

from collections import Counter
from itertools import dropwhile
import json
from pathlib import Path
import re

from server.asr import TOKEN, normalize_token
from server.pronunciation import _lexicon_weight

from .inputs import EPADB, HOLDOUT_ROOT, OUTPUT, REPORTS
from ..pronunciada_eval import _IPA, _hash, _phone_key, _score, _word_key, unique_matches, WEIGHTS
from ..pronunciada_l2arctic import human_phones, parse_phone_label

INVERSE = {v: k for k, v in _IPA.items()}
TEST = {"NJS", "TLV", "TNI", "TXHC", "YKWK", "ZHAA"}
LANGUAGES = {
    **dict.fromkeys(("SKA", "YBAA", "ZHAA"), "Arabic"),
    **dict.fromkeys(("LXC", "NCC", "TXHC"), "Mandarin"),
    **dict.fromkeys(("RRBI", "SVBI", "TNI"), "Hindi"),
    **dict.fromkeys(("HKK", "YDCK", "YKWK"), "Korean"),
    **dict.fromkeys(("EBVS", "MBMPS", "NJS"), "Spanish"),
    **dict.fromkeys(("PNV", "THV", "TLV"), "Vietnamese"),
}


def normalize(label):
    # EpaDB distinguishes aspirated Th from dental TH. Preserve other extensions.
    raw = re.sub(r"[012]$", "", label.strip())
    return {"Th": "T", "Kh": "K", "Ph": "P", "AX": "AH"}.get(raw, raw.upper())


def tier(path, name):
    from praatio import textgrid

    grid = textgrid.openTextgrid(str(path), includeEmptyIntervals=False)
    return grid.getTier(name).entries


def arctic(key):
    rows = []
    for p in tier(HOLDOUT_ROOT / (key + ".TextGrid"), "phones"):
        target, tag = parse_phone_label(p.label)
        if tag != "a" and target is None:
            continue
        actual = target if tag == "correct" else normalize(p.label.split(",")[1])
        source = [s.strip() for s in p.label.split(",")]
        rows.append(dict(raw_target=None if tag == "a" else source[0],
                         raw_actual=None if tag == "d" else source[0 if tag == "correct" else 1],
                         target=None if tag == "a" else target,
                         actual=None if tag == "d" else actual, tag=tag, time=[p.start, p.end]))
    return rows


def epadb(key):
    folder = EPADB / "test" / key.split("_")[0]
    data = (folder / "labels" / (key + ".csv")).read_text(encoding="utf-8-sig")
    rows = []
    for line in data.splitlines():
        _, target, actual, grade = line.split()
        if grade not in ("+", "-"):
            raise ValueError(line)
        if target == actual == "0" and grade == "+":
            continue  # Permitted null variant, not a target, perceived phone or insertion.
        tag = "correct" if grade == "+" else "a" if target == "0" else "d" if actual == "0" else "s"
        rows.append(dict(raw_target=None if target == "0" else target,
                         raw_actual=None if actual == "0" else actual,
                         target=None if target == "0" else normalize(target),
                         actual=None if actual == "0" else normalize(actual), tag=tag, time=None))
    annotations = [p for p in tier(folder / "annotations_1" / (key + ".TextGrid"), "annotation")
                   if p.label.lower().strip() not in ("sil", "sp", "")]
    heard = [r for r in rows if r["actual"]]
    pairs = unique_matches([r["actual"] for r in heard], [normalize(p.label) for p in annotations])
    for i, j in pairs.items():
        heard[i]["time"] = [annotations[j].start, annotations[j].end]
    return rows


def read_rows(path):
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    result = {r["id"]: r for r in lines}
    if len(result) != len(lines):
        raise ValueError(f"Repeated input in {path}")
    return result


def lexicon():
    path = Path("local/models/pronunciation/mfa/english_us_arpa.dict")
    if _hash(path) != "e8c6c7b036ae2b7c78d2768b8dc6b1f9359175b842956d00b48c53c9c332e6b0":
        raise ValueError("Unexpected MFA dictionary")
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            word, *fields = line.split()
            variant = tuple(phone.rstrip("012") for phone in dropwhile(_lexicon_weight, fields))
            if variant and set(variant) <= _IPA.keys():
                result.setdefault(word, {}).setdefault(variant, None)
    return result


def text_targets(text, dictionary):
    """Use dictionary order only. Do not pick the closest pronunciation after listening."""
    expected, locations = [], []
    for token in TOKEN.finditer(text):
        variants = dictionary.get(normalize_token(token.group()))
        if not variants:
            return [], []  # An OOV word could shift the entire position alignment.
        first = next(iter(variants))
        for offset, phone in enumerate(first):
            expected.append(phone)
            locations.append(dict(word=token.group(), chars=token.span(), offset=offset,
                                  variants=len(variants)))
    return expected, locations


def replay_scores(case, model_words):
    """Reconstruct PR #26 word-local matches from this run before reusing its receipts."""
    words, by_word, _ = human_phones(case, HOLDOUT_ROOT)
    word_map = unique_matches([_word_key(w.label) for w in words],
                              [_word_key(w.get("text")) for w in model_words])
    for pos, targets in by_word.items():
        native = model_words[word_map[pos]]["phones"] if pos in word_map else []
        indices = unique_matches([_IPA.get(base, "") for _, base, _ in targets],
                                 [_phone_key(p.get("ipa")) for p in native])
        for index in range(len(targets)):
            p = native[indices[index]] if index in indices else {}
            yield _score(p.get("score"), 1) if _score(p.get("prob"), 1) is not None else None


def cases():
    record = json.loads((REPORTS / "holdout-v1.json").read_text(encoding="utf-8"))
    if (record["fp16_sha256"] != WEIGHTS["fp16"][1]
            or record["predictions_sha256"] != _hash(HOLDOUT_ROOT / "predictions.jsonl")
            or record["manifest_sha256"] != _hash(HOLDOUT_ROOT / "manifest.json")):
        raise ValueError("PR #26 baseline or input manifest changed")
    manifest = json.loads((HOLDOUT_ROOT / "manifest.json").read_text(encoding="utf-8"))
    arctic_rows = {row["id"]: row for row in manifest["cases"]}
    for row in manifest["cases"]:
        for kind in ("annotation", "text", "audio"):
            if _hash(HOLDOUT_ROOT / row[kind + "_path"]) != row[kind + "_sha256"]:
                raise ValueError(f"Changed {kind} for {row['id']}")
    dictionary = lexicon()
    inputs = {r["id"]: r for r in json.loads((OUTPUT / "inputs.json").read_text(encoding="utf-8"))}
    pilot = read_rows(HOLDOUT_ROOT / "predictions.jsonl")
    baseline = read_rows(OUTPUT / "baseline.jsonl")
    if len(pilot) != 108 or len(baseline) != 206:
        raise ValueError("Incomplete trial")
    for key, first in baseline.items():
        source = inputs[key]
        text = source["reference"]
        if (first.get("reason") or first["native"]["text"] != text or first["native"]["strictness"] != .5
                or first["duration_seconds"] != source["samples"] / 16000
                or _hash(Path(source["wav"])) != source["sha256"]):
            raise ValueError(f"Unverified baseline or changed input for {key}")
        epa = key.startswith("spkr")
        gold = epadb(key) if epa else arctic(key)
        targets = [r for r in gold if r["target"]]
        native = [p for w in first.get("native", {}).get("words", []) for p in w["phones"]]
        reference = [p["target"] for p in targets]
        if epa:
            native_phones = [INVERSE.get(_phone_key(p.get("ipa")), "?") for p in native]
            for i, j in unique_matches(reference, native_phones).items():
                p = native[j]
                if not first["reason"] and p.get("score") is not None:
                    targets[i].update(score=p["score"], native_time=[p.get("start"), p.get("end")])
        else:
            # Retain E031's word-by-word, unique canonical matches exactly.
            replay = replay_scores(arctic_rows[key], first["native"]["words"])
            for row, original, score in zip(targets, pilot[key]["phones"], replay, strict=True):
                if (row["target"], row["tag"]) != (original["reference"], original["annotation_type"]):
                    raise ValueError(f"Manual targets changed for {key}")
                if score != original["model_score"]:
                    raise ValueError(f"Baseline differs from PR #26 for {key}")
                row.update(score=original["model_score"], native_time=original["predicted_interval"])
        expected, locations = text_targets(text, dictionary)
        projection = unique_matches(reference, expected)
        for i, j in projection.items():
            targets[i]["location"] = locations[j]
        speaker = first["speaker"]
        yield dict(id=key, speaker=speaker, language="Spanish" if epa else LANGUAGES[speaker],
                   group="epa" if epa else "upstream6" if speaker in TEST else "overlap12",
                   gold=gold, projection=projection, expected=expected)


if __name__ == "__main__":
    for name in ("epa", "upstream6", "overlap12"):
        phones = [p for r in cases() if r["group"] == name for p in r["gold"]]
        print(name, Counter(p["tag"] for p in phones), sum(p.get("score") is not None for p in phones))
