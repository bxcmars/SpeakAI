"""Compare MFA word boundaries with manual labels and export original-audio review clips."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path
import re
import wave

from praatio import textgrid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("textgrid", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    grid = textgrid.openTextgrid(str(args.textgrid), includeEmptyIntervals=False)
    words = [entry for entry in grid.getTier("words").entries if entry.label != "<eps>"]
    phones = grid.getTier("phones").entries
    transcript = re.findall(r"[a-z]+(?:'[a-z]+)?", args.transcript.read_text(encoding="utf-8").lower())
    if [word.label for word in words] != transcript:
        raise ValueError("MFA word tier does not match the input transcript")
    with args.labels.open(encoding="utf-8-sig", newline="") as source:
        labels = [row for row in csv.DictReader(source) if row["sample_id"] == args.wav.stem]
    if not labels:
        raise ValueError(f"No reference words for {args.wav.stem} in {args.labels}")

    with args.wav.open("rb") as source:
        wav_sha256 = file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with wave.open(source, "rb") as audio:
            params = audio.getparams()
            if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, 16000):
                raise ValueError("Expected 16 kHz mono PCM16 WAV")
            pcm = audio.readframes(params.nframes)

    def extract(start, end):
        first, last = (round(seconds * params.framerate) for seconds in (start, end))
        if not 0 <= first < last <= params.nframes:
            raise ValueError(f"Invalid interval in original audio: {start} to {end}")
        return pcm[first * params.sampwidth : last * params.sampwidth]

    def silence(seconds):
        return bytes(round(seconds * params.framerate) * params.sampwidth)

    def save(name, speech):
        with wave.open(str(args.output / name), "wb") as output:
            output.setparams(params)
            output.writeframes(silence(0.5) + speech + silence(0.2))
        return name

    args.output.mkdir(parents=True)
    metrics = []
    for row in labels:
        index = int(row["word_index"])
        if not 1 <= index <= len(words):
            raise ValueError(f"Invalid word index: {index}")
        manual = (float(row["start_seconds"]), float(row["end_seconds"]))
        start, end, word = words[index - 1]
        prefix = f"{args.wav.stem}-{index:02d}-{word}"
        intervals = [phone for phone in phones if start <= phone.start < phone.end <= end]
        if not intervals:
            raise ValueError(f"No aligned phones in word {index}: {word}")
        metrics.append({
            "word_index": index,
            "word": word,
            "manual_seconds": manual,
            "mfa_seconds": (start, end),
            "start_delta_ms": round((start - manual[0]) * 1000, 3),
            "end_delta_ms": round((end - manual[1]) * 1000, 3),
            "phones": [{"label": p.label, "start": p.start, "end": p.end} for p in intervals],
            "manual_wav": save(f"{prefix}-manual.wav", extract(*manual)),
            "mfa_wav": save(f"{prefix}-mfa.wav", extract(start, end)),
            "phones_wav": save(f"{prefix}-phones.wav", silence(0.3).join(extract(p.start, p.end) for p in intervals)),
        })
    report = args.output / "metrics.json"
    report.write_text(json.dumps({
        "input": args.wav.as_posix(),
        "input_sha256": wav_sha256,
        "alignment": args.textgrid.as_posix(),
        "leading_silence_seconds": 0.5,
        "trailing_silence_seconds": 0.2,
        "between_phones_silence_seconds": 0.3,
        "words": metrics,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {report.resolve()}")


if __name__ == "__main__":
    main()
