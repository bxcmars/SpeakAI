"""Compare two local English TTS engines on the same CPU inputs."""

import argparse
import hashlib
import io
import json
import os
import platform
import statistics
import sys
import time
import wave
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "local" / "models" / "tts"
OUTPUT = ROOT / "local" / "audio" / "tts-benchmark"
ASSET_MANIFEST = Path(__file__).with_name("assets.json")
SAMPLES = {
    "word": "Aloud.",
    "acceptance": "I usually read aloud after class. It helps me notice the words I miss.",
    "punctuation": "Dr. Green said, 'Don't rush.' Can we meet at 3:30 on Friday?",
    "paragraph": (
        "On Friday evening, Maya opened her notebook and read the first page aloud. "
        "She stopped at the window, listened to the rain, and began the second paragraph. "
        "Some sentences were short and direct. Others needed more time, especially when "
        "the author asked a question or paused before an important word. After a second "
        "reading, Maya knew where to breathe and which words to emphasize."
    ),
}
VOICES = {
    "kokoro": {"af_heart": "en-us", "bf_emma": "en-gb"},
    "piper": {"en_US-ljspeech-medium": "en-us", "en_GB-alba-medium": "en-gb"},
}


def assets_for(engine):
    assets = json.loads(ASSET_MANIFEST.read_text(encoding="utf-8"))
    return [asset for asset in assets if asset["engine"] == engine]


def inspect_asset(asset, path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty model asset: {path}. Run fetch_models.py first.")
    if asset["file"].endswith(".json"):
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            sample_rate = config["audio"]["sample_rate"]
            if not isinstance(sample_rate, int) or sample_rate <= 0 or not config["phoneme_id_map"]:
                raise ValueError("Invalid Piper parameters")
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid Piper model configuration: {path}") from exc

    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    if asset.get("sha256", checksum) != checksum:
        raise ValueError(f"SHA-256 mismatch: {path}. Run fetch_models.py to refresh it.")
    return {**asset, "bytes": path.stat().st_size, "sha256": checksum}


def check_assets(engine, directory):
    return [inspect_asset(asset, directory / asset["file"]) for asset in assets_for(engine)]


def wav_duration(wav):
    with wave.open(io.BytesIO(wav), "rb") as audio:
        frames = audio.getnframes()
        if frames <= 0:
            raise ValueError("The engine returned an empty WAV.")
        return frames / audio.getframerate()


def benchmark_voice(voice, synthesize, samples, speeds, repeats, output):
    results = []
    for sample_id, text in samples.items():
        for speed in speeds:
            wav_path = output / f"{voice}_{sample_id}_{speed:.2f}x.wav"
            times = []
            durations = []
            for repeat in range(repeats):
                started = time.perf_counter()
                wav = synthesize(text, speed)
                times.append(time.perf_counter() - started)
                durations.append(wav_duration(wav))
                if repeat == 0:
                    wav_path.write_bytes(wav)
            results.append({
                "voice": voice,
                "sample": sample_id,
                "speed": speed,
                "wav": wav_path.name,
                "audio_seconds": durations[0],
                "audio_seconds_by_repeat": durations,
                "synthesis_seconds": times,
                "median_seconds": statistics.median(times),
                "real_time_factor": statistics.median(
                    elapsed / duration for elapsed, duration in zip(times, durations)
                ),
            })
    return results


def load_kokoro(directory):
    import numpy as np
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    started = time.perf_counter()
    session = ort.InferenceSession(str(directory / "kokoro-v1.0.onnx"), providers=["CPUExecutionProvider"])
    model = Kokoro.from_session(session, str(directory / "voices-v1.0.bin"))
    load_seconds = time.perf_counter() - started

    def voice_synthesizer(voice, language):
        def synthesize(text, speed):
            samples, rate = model.create(text, voice=voice, speed=speed, lang=language)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                audio.writeframes(pcm)
            return buffer.getvalue()

        return synthesize

    return voice_synthesizer, load_seconds


def load_piper(directory):
    from piper import PiperVoice, SynthesisConfig

    def voice_synthesizer(voice, _language):
        model = PiperVoice.load(str(directory / f"{voice}.onnx"), use_cuda=False)

        def synthesize(text, speed):
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as audio:
                model.synthesize_wav(text, audio, syn_config=SynthesisConfig(length_scale=1 / speed))
            return buffer.getvalue()

        return synthesize

    return voice_synthesizer


def run(args, asset_records):
    import psutil

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output / f"{args.engine}-{stamp}"
    output.mkdir(parents=True)
    samples = {"acceptance": SAMPLES["acceptance"]} if args.quick else SAMPLES
    speeds = (1.0,) if args.quick else (1.0, 0.8)
    repeats = 1 if args.quick else args.repeats
    records = []
    voice_setup = []

    print(f"Run directory: {output}", flush=True)
    if args.engine == "kokoro":
        voice_synthesizer, shared_model_seconds = load_kokoro(args.models / "kokoro")
    else:
        voice_synthesizer = load_piper(args.models / "piper")
        shared_model_seconds = None
    for voice, language in VOICES[args.engine].items():
        print(f"Voice: {voice} ({language}), device: CPU", flush=True)
        started = time.perf_counter()
        synthesize = voice_synthesizer(voice, language)
        load_seconds = time.perf_counter() - started if args.engine == "piper" else None

        started = time.perf_counter()
        first_wav = synthesize(SAMPLES["acceptance"], 1.0)
        first_seconds = time.perf_counter() - started
        voice_setup.append({
            "voice": voice,
            "language": language,
            "model_load_seconds": load_seconds,
            "first_synthesis_seconds": first_seconds,
            "first_audio_seconds": wav_duration(first_wav),
        })
        records.extend(benchmark_voice(voice, synthesize, samples, speeds, repeats, output))
        del synthesize

    memory = psutil.Process().memory_info()
    summary = {
        "engine": args.engine,
        "command": [Path(sys.executable).name, *sys.argv],
        "mode": "quick" if args.quick else "benchmark",
        "device": "CPUExecutionProvider",
        "platform": platform.platform(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {
            pkg.metadata["Name"]: pkg.version for pkg in metadata.distributions()
        },
        "onnx_threads": "engine defaults",
        "peak_working_set_bytes": getattr(memory, "peak_wset", None),
        "final_rss_bytes": memory.rss,
        "gpu_memory_bytes": None,
        "assets": asset_records,
        "samples": samples,
        "repeats": repeats,
        "shared_model_load_seconds": shared_model_seconds,
        "voice_setup": voice_setup,
        "results": records,
    }
    summary_file = output / "metrics.json"
    summary_file.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved {len(records)} WAV files and {summary_file}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=tuple(VOICES))
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repeats", type=int, default=3, help="synthesis runs per case")
    parser.add_argument("--quick", action="store_true", help="one sample and rate per voice")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be at least 1")
    try:
        records = check_assets(args.engine, args.models)
    except ValueError as exc:
        parser.error(str(exc))
    run(args, records)


if __name__ == "__main__":
    main()
