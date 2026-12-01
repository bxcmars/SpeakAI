"""Compare two local CPU voices per accent on the same English passage."""
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
from random import SystemRandom
import sys
from tempfile import mkdtemp
from time import perf_counter
import wave

from models import ASSETS, LOCAL, MODELS, validate

TEXT = "I usually read aloud after class. It helps me notice the words I miss."
VOICES = {
    "US": [("kokoro", "af_sarah", "en-us"), ("piper", "en_US-lessac-medium", "en-us")],
    "UK": [("kokoro", "bf_emma", "en-gb"), ("piper", "en_GB-alba-medium", "en-gb")],
}


def load_renderer(engine, voice, language):
    if engine == "piper":
        from piper import PiperVoice

        model = PiperVoice.load(MODELS / (voice + ".onnx"), use_cuda=False)

        def render(output):
            model.synthesize_wav(TEXT, output)

    else:
        import numpy as np
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        session = ort.InferenceSession(str(MODELS / "kokoro-v1.0.onnx"),
                                       providers=["CPUExecutionProvider"])
        model = Kokoro.from_session(session, str(MODELS / "voices-v1.0.bin"))

        def render(output):
            samples, rate = model.create(TEXT, voice=voice, speed=1.0, lang=language)
            if not np.isfinite(samples).all():
                raise ValueError("Kokoro returned non-finite samples")
            pcm = (np.clip(samples, -1, 1) * 32767).round().astype("<i2")
            output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            output.writeframes(pcm.tobytes())

    return render


def measure(engine, voice, language, destination):
    start = perf_counter()
    render = load_renderer(engine, voice, language)
    ready = perf_counter()
    timings = {}
    for run in ("first", "warm"):
        buffer = BytesIO()
        begin = perf_counter()
        with wave.open(buffer, "wb") as output:
            render(output)
        elapsed = perf_counter() - begin

        buffer.seek(0)
        with wave.open(buffer, "rb") as audio:
            frames = audio.getnframes()
            rate = audio.getframerate()
            if not frames or not any(audio.readframes(frames)):
                raise ValueError(f"Empty or silent WAV produced by {voice}")
        duration = frames / rate
        timings[run] = {"render_s": elapsed, "audio_s": duration, "rtf": elapsed / duration,
                        "sample_rate_hz": rate}
        if run == "first":
            destination.write_bytes(buffer.getvalue())

    import psutil

    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", None)
    return {"engine": engine, "voice": voice, "language": language, "device": "CPU",
            "load_s": ready - start, "first_ready_s": ready - start + timings["first"]["render_s"],
            "peak_working_set_mib": peak / 2**20 if peak is not None else None, **timings}


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def main():
    assets = {}
    for name, (url, _) in ASSETS.items():
        path = MODELS / name
        if not path.is_file():
            sys.exit(f"Missing {name}. Run python experiments/tts/models.py first.")
        assets[name] = {"url": url, "sha256": validate(path, name)}

    root = LOCAL / "audio" / "tts"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=root))
    print("Output:", folder, flush=True)
    report = {"text": TEXT, "system": platform.platform(), "cpu": platform.processor(),
              "python": sys.version, "assets": assets, "status": "running", "samples": {},
              "packages": {p: version(p) for p in ("kokoro-onnx", "piper-tts", "onnxruntime", "numpy", "psutil")}}
    result = folder / "results.json"
    save_json(result, report)
    try:
        for accent, voices in VOICES.items():
            ordered = list(voices)
            SystemRandom().shuffle(ordered)
            for label, settings in zip(("A", "B"), ordered):
                sample = f"{accent}-{label}"
                print("Generating", sample, flush=True)
                with ProcessPoolExecutor(max_workers=1) as pool:
                    metrics = pool.submit(measure, *settings, folder / (sample + ".wav")).result()
                report["samples"][sample] = metrics
                save_json(result, report)

        with (folder / "listening.csv").open("w", newline="", encoding="utf-8-sig") as output:
            sheet = csv.writer(output)
            sheet.writerow(["样音", "aloud 是否清楚", "句间停顿", "自然度与具体理由", "同口音首选"])
            for sample in report["samples"]:
                sheet.writerow([sample, "", "", "", ""])
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_json(result, report)
    print("Listen to the four WAVs and fill in listening.csv before opening results.json.")


if __name__ == "__main__":
    main()
