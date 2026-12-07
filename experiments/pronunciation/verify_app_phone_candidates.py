"""Check production phone candidates against local recordings and a muted PCM control."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
from time import perf_counter
from uuid import uuid4
import wave

from server.asr import RATE, LocalAsr, clip_recording_samples
from server.pronunciation import PronunciationAnalyzer

from .calibrate_app_scores import reading_report


_READING = "I usually read aloud after class. It helps me notice the words I miss."


def _pcm(path):
    with wave.open(str(path), "rb") as input_audio:
        if (input_audio.getframerate(), input_audio.getnchannels(), input_audio.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected the saved recording format of 16 kHz mono PCM16")
        return input_audio.readframes(input_audio.getnframes())


def _replay(path, pcm, phone):
    context = phone["context"]
    first, last = context["start_sample"], context["end_sample"]
    if not 0 <= first <= round(phone["start_seconds"] * RATE) < round(phone["end_seconds"] * RATE) <= last <= len(pcm) // 2:
        raise ValueError("Phone candidate escaped the original reading timeline")
    with wave.open(BytesIO(clip_recording_samples(path, first, last)), "rb") as replay:
        if replay.readframes(replay.getnframes()) != pcm[first * 2:last * 2]:
            raise ValueError("Replay samples differ from the original recording")


def _muted_control(scratch, analyzer, pcm, reference, report, phone):
    first = round(phone["start_seconds"] * RATE)
    last = round(phone["end_seconds"] * RATE)
    control = scratch / f"phone-mute-{uuid4().hex}.wav"
    try:
        with wave.open(str(control), "wb") as output:
            output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            output.writeframes(pcm[:first * 2] + bytes((last - first) * 2) + pcm[last * 2:])
        muted = analyzer.analyze(control, report, reference)
        if any(first <= round(candidate["start_seconds"] * RATE) < round(candidate["end_seconds"] * RATE) <= last
               for candidate in muted["phones"]):
            raise ValueError("A phone candidate was retained on an entirely muted interval")
        return {"word": phone["word"], "observed_phone": phone["observed_phone"], "muted_range": [first, last],
                "candidate_retained_on_muted_interval": False}
    finally:
        control.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path,
                        default=Path("local/data/pronunciation/phone-evidence-cases.json"))
    args = parser.parse_args()
    local = Path("local")
    scratch = local / "reports"
    scratch.mkdir(exist_ok=True)
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))["recordings"]
    asr = LocalAsr(local / "models/asr/faster-whisper-base.en")
    analyzer = PronunciationAnalyzer(local)
    results = []
    for case in cases:
        wav = Path(case["wav"])
        identifier = case["id"]
        reference = _READING if identifier in ("R02", "R06") else Path(case["transcript"]).read_text(encoding="utf-8")
        pcm = _pcm(wav)
        report = reading_report(wav, len(pcm) / (2 * RATE), reference, asr)
        started = perf_counter()
        result = analyzer.analyze(wav, report, reference)
        elapsed = perf_counter() - started
        for phone in result["phones"]:
            _replay(wav, pcm, phone)
        record = {"id": identifier, "status": result["status"], "reason": result["reason"],
                  "score_status": result["score_status"], "score_reason": result["score_reason"],
                  "coverage": result["coverage"], "verified_replays": len(result["phones"]),
                  "seconds": round(elapsed, 3), "model": result.get("model")}
        if identifier == "R02" and result["phones"]:
            best = max(result["phones"], key=lambda phone: phone["posterior"])
            record["negative_control"] = _muted_control(scratch, analyzer, pcm, reference, report, best)
        results.append(record)
    print(json.dumps({"head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      "recordings": results}, indent=2, allow_nan=False))
    return 0 if any(record["verified_replays"] for record in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
