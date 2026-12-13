"""Build the local listening and duration-probe manifest for Pronunciada."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import wave

from server.asr import RATE, TOKEN
from server.text import article_segments

from .pronunciada_eval import _phone_labels
from .convert_speechocean762 import _base_phone


PROMPT = "I usually read aloud after class. It helps me notice the words I miss."
RETRY = "I usually read aloud after class."
FAN_VAN = "I said fan. I said van."
_RUNS = {
    "R01": "20261203T152654471147Z/R01.wav",
    "R02": "20261203T161208128593Z/R02.wav",
    "R03": "20261203T170854514893Z/R03.wav",
    "R04": "20261204T062750364607Z/R04.wav",
    "R05": "20261204T070012287559Z/R05.wav",
    "R06": "20261204T074730058473Z/R06.wav",
}


def _read(path):
    with wave.open(str(path), "rb") as clip:
        if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"Expected normalized mono PCM16 audio: {path}")
        return clip.readframes(clip.getnframes())


def _write(path, samples):
    with wave.open(str(path), "wb") as clip:
        clip.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        clip.writeframes(samples)
    return path


def _segment(path, start, stop, dest):
    return _write(dest, _read(path)[round(start * RATE) * 2:round(stop * RATE) * 2])


def _article(local):
    database = local / "db/speakai.sqlite3"
    if not database.is_file():
        return None
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        candidates = db.execute("""
            SELECT a.id, a.report, v.body FROM attempts a JOIN article_versions v ON a.version_id=v.id
            WHERE json_extract(a.report,'$.scope')='article'
            ORDER BY json_extract(a.report,'$.duration_seconds') DESC
        """).fetchall()
    for key, raw, text in candidates:
        audio = local / "audio/attempts" / key / "reading.wav"
        if audio.is_file() and sum(kind == "sentence" for kind, _, _ in article_segments(text)) >= 2:
            return audio, json.loads(raw), text
    return None


def build(local, directory):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []

    def collect(key, path, reference, source="human_local", targets=None, tag=None):
        if not path.is_file():
            return
        rows.append({"id": key, "speaker": "local-case", "split": "independent",
                     "reference": reference, "wav": Path(os.path.relpath(path.resolve(), directory.resolve())).as_posix(),
                     "source": source, "targets": targets or [], "tag": tag})

    known = json.loads((local / "data/pronunciation/phone-evidence-cases.json").read_text(encoding="utf-8"))
    known = {item["id"]: item for item in known["recordings"]}
    for key, basename in _RUNS.items():
        path = local / "audio/asr/runs" / basename
        collect(key, path, PROMPT, targets=known.get(key, {}).get("targets"), tag="shared_paragraph")
    r07 = local / Path(known["R07"]["wav"]).relative_to("local")
    collect("R07", r07, FAN_VAN, targets=known["R07"]["targets"], tag="substitution_contrast")
    collect("R08", local / "audio/recorded-retry-review-20261204T175239922752Z/R08-reading.wav",
            RETRY, tag="asr_false_alarm_control")
    if r07.is_file():
        clipped = _segment(r07, 3.58, 4.17, directory / "van-review-word.wav")
        collect("word_van", clipped, "van", "human_segment", tag="single_word")
        collect("short_fan", _segment(r07, 0, 2.60, directory / "fan-review-short.wav"), "I said fan.",
                "human_segment", tag="single_short_sentence")
        collect("control_muted", _write(directory / "silence-control.wav", bytes(len(_read(r07)))),
                FAN_VAN, "technical_control", tag="silence")
        collect("control_unrelated_prompt", r07, "Fresh green apples grow slowly in the orchard.",
                "technical_control", tag="different_prompt")
    article = _article(local)
    if article:
        audio, report, text = article
        collect("saved_article", audio, text, "saved_local_recording", tag="whole_article")
        spans = [segment for segment in article_segments(text) if segment[0] == "sentence"]
        ordered = sorted(spans, key=lambda part: len(TOKEN.findall(text[part[1]:part[2]])), reverse=True)
        for _, first, last in ordered:
            words = [item for item in report.get("word_timings", []) if first <= item["start_offset"] < last]
            if len(words) >= 6:
                clip = _segment(audio, max(0, words[0]["start_seconds"] - .2),
                                words[-1]["end_seconds"] + .2, directory / "saved-long-sentence.wav")
                collect("saved_long_sentence", clip, text[first:last], "saved_local_segment", tag="long_sentence")
                break
        samples = _read(audio)
        separator = bytes(RATE)  # half a second at 16 kHz PCM16
        collect("article_length_stress", _write(directory / "article-length-stress.wav",
                                                separator.join([samples] * 2)), "\n\n".join([text] * 2),
                "technical_control", tag="repeated_paragraphs")
    paragraph = local / "audio/asr/runs" / _RUNS["R01"]
    if paragraph.is_file():
        merged_reference = PROMPT.replace("class. It", "class, it")
        collect("long_prompt_control", paragraph, merged_reference, "technical_control", tag="long_sentence")
        samples = _read(paragraph)
        separator = bytes(RATE)
        collect("paragraph_length_stress", _write(directory / "paragraph-length-stress.wav",
                                                  separator.join([samples] * 8)), "\n\n".join([PROMPT] * 8),
                "technical_control", tag="repeated_paragraphs")
    return {"recordings": rows}


def studio_examples(manifest, directory):
    """Select reproducible anecdotes from the official training group, from labels only."""
    bins = {tag: [] for tag in ("iy", "ih", "final_consonant", "stress")}
    source = json.loads(manifest.read_text(encoding="utf-8"))["recordings"]
    for row in source:
        if row["split"] != "train":
            continue
        for word_index, word in enumerate(row["raw"].get("words", [])):
            phones = [_base_phone(item) for item in (word.get("ref-phones") or "").split()]
            for phone_index, (phone, ratings) in enumerate(zip(phones, _phone_labels(word, phones), strict=True)):
                tag = (phone.lower() if phone in {"IY", "IH"} else "final_consonant"
                       if phone_index == len(phones) - 1 and phone in {"D", "K", "T", "S", "Z"} else None)
                if tag and len(ratings) == 5 and ratings.count(0) >= 3:
                    bins[tag].append((ratings.count(0), row, word_index, phone_index, ratings))
            reviews = word.get("stress") or []
            if len(phones) >= 5 and len(reviews) == 5 and reviews.count(5) >= 3:
                bins["stress"].append((reviews.count(5), row, word_index, None, reviews))
    selected = []
    for tag, values in bins.items():
        for _, row, word_index, phone_index, ratings in sorted(values, key=lambda item: (-item[0], item[1]["id"]))[:2]:
            wav = manifest.parent / row["wav"]
            key = row["id"]
            receipt = {"utterance_id": key, "word_index": word_index, "phone_index": phone_index, "ratings": ratings}
            selected.append(row | {"id": f"so_train_{tag}_{key}_{word_index}", "split": "independent",
                                   "wav": Path(os.path.relpath(wav.resolve(), directory.resolve())).as_posix(),
                                   "source": "official_train_anecdote", "tag": tag, "targets": [receipt]})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local/reports/pronunciada/independent-input/cases.json"))
    parser.add_argument("--official-manifest", type=Path, help="add labeled, non-independent official train anecdotes")
    args = parser.parse_args()
    local = Path("local")
    manifest = args.output
    directory = manifest.parent
    if manifest.exists():
        raise FileExistsError(f"Use the recorded manifest at {manifest}; rebuilding would change an existing experiment")
    result = build(local, directory)
    if args.official_manifest:
        result["recordings"].extend(studio_examples(args.official_manifest, directory))
    with manifest.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, ensure_ascii=False)
    print(f"Saved {len(result['recordings'])} local cases to {manifest}")


if __name__ == "__main__":
    main()
