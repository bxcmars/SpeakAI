"""Compare WebRTC VAD with a saved Silero run using one reference pause per recording."""

import argparse
import csv
from datetime import UTC, datetime
from hashlib import file_digest
from importlib.metadata import version
from itertools import pairwise
import json
from pathlib import Path
from time import perf_counter
import wave

import webrtcvad


SAMPLE_RATE = 16000
FRAME_MS = 20
MODE = 2


def web_rtc_pauses(input_path, expected_hash):
    with input_path.open("rb") as source:
        actual_hash = file_digest(source, "sha256").hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"Input changed since the Silero run: {input_path}")
        source.seek(0)
        with wave.open(source, "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {input_path}")
            pcm = audio.readframes(audio.getnframes())

    frame_bytes = SAMPLE_RATE * FRAME_MS // 1000 * 2
    started = perf_counter()
    vad = webrtcvad.Vad(MODE)
    voiced = [
        offset // frame_bytes
        for offset in range(0, len(pcm) - frame_bytes + 1, frame_bytes)
        if vad.is_speech(pcm[offset : offset + frame_bytes], SAMPLE_RATE)
    ]
    elapsed_ms = (perf_counter() - started) * 1000
    pauses = [
        ((left + 1) * FRAME_MS, right * FRAME_MS)
        for left, right in pairwise(voiced)
        if right > left + 1
    ]
    return pauses, elapsed_ms


def measure_overlap(pauses, reference):
    def overlap(pause):
        return min(pause[1], reference[1]) - max(pause[0], reference[0])

    match = max(pauses, key=overlap, default=None)
    if match is None or overlap(match) <= 0:
        return None
    delta_start = round(match[0] - reference[0], 3)
    delta_end = round(match[1] - reference[1], 3)
    return {
        "interval_ms": match,
        "delta_start_ms": delta_start,
        "delta_end_ms": delta_end,
        "delta_duration_ms": round(delta_end - delta_start, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silero-metrics", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("local/audio/pronunciation/pauses"))
    args = parser.parse_args()
    silero = json.loads(args.silero_metrics.read_text(encoding="utf-8"))
    if silero["sample_rate"] != SAMPLE_RATE:
        raise ValueError("Expected a Silero run at 16 kHz")
    min_pause_ms = silero["vad_options"]["min_silence_duration_ms"]
    report = {
        "silero_metrics": args.silero_metrics.as_posix(),
        "labels": args.labels.as_posix(),
        "webrtcvad_wheels": version("webrtcvad-wheels"),
        "mode": MODE,
        "frame_ms": FRAME_MS,
        "min_pause_ms": min_pause_ms,
        "samples": {},
    }
    with args.labels.open(encoding="utf-8-sig", newline="") as labels:
        for row in csv.DictReader(labels):
            sample_id = row["sample_id"]
            start_ms = float(row["start_seconds"]) * 1000
            end_ms = float(row["end_seconds"]) * 1000
            reference = (start_ms, end_ms)
            sample = silero["samples"][sample_id]
            if sample_id in report["samples"] or not 0 <= start_ms < end_ms <= sample["duration_seconds"] * 1000:
                raise ValueError(f"Expected one valid reference pause for {sample_id}")

            raw_pauses, elapsed_ms = web_rtc_pauses(Path(sample["input"]), sample["input_sha256"])
            webrtc_pauses = [pause for pause in raw_pauses if pause[1] - pause[0] >= min_pause_ms]
            silero_pauses = [
                (pause["start"] * 1000 / SAMPLE_RATE, pause["end"] * 1000 / SAMPLE_RATE)
                for pause in sample["pause_samples"]
            ]
            report["samples"][sample_id] = {
                "input": sample["input"],
                "input_sha256": sample["input_sha256"],
                "reference_ms": reference,
                "silero_match": measure_overlap(silero_pauses, reference),
                "webrtc_match": measure_overlap(webrtc_pauses, reference),
                "webrtc_raw_match": measure_overlap(raw_pauses, reference),
                "webrtc_pauses_ms": webrtc_pauses,
                "webrtc_elapsed_ms": round(elapsed_ms, 3),
            }
    if not report["samples"]:
        raise ValueError("No reference pauses in the label file")

    run = args.output / f"webrtc-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
    run.mkdir(parents=True)
    output = run / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
