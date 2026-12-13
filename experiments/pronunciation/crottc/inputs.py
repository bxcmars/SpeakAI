"""Prepare blinded PCM inputs with the existing SpeakAI decoder. Keep data under local/."""

import argparse
import json
from pathlib import Path
import subprocess
import wave

from server.asr import RATE, clip_recording_samples, save_recording
from ..pronunciada_eval import _hash, _init, _json_scalar, _record, RELEASE, WEIGHTS, MODEL_FOLDER
from ..pronunciada_holdout import check_split
from ..fetch_l2arctic_pilot import HOLDOUT_ROOT, ROOT

EPADB = Path("local/data/pronunciation/public/E032/EpaDB")
EPA_REV = "c697e2994d227e8fd7d48bc014e12777a0292424"
REPORTS = Path("local/reports/pronunciada")
OUTPUT = REPORTS / "E032"


def corpus(private):
    for key, speaker in sorted(check_split(HOLDOUT_ROOT, ROOT).items()):
        text = (HOLDOUT_ROOT / (key + ".txt")).read_text(encoding="utf-8-sig").strip()
        yield key, speaker, text, HOLDOUT_ROOT / "pcm16" / key / "reading.wav"
    git = ["git", "-C", str(EPADB)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"]).decode().strip() != EPA_REV:
        raise ValueError("Unexpected EpaDB revision")
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "test"], check=True)
    for src in sorted((EPADB / "test").glob("spkr*/waveforms/*_[1-6].wav")):
        folder = src.parent.parent
        text = (folder / "transcriptions" / (src.stem + ".lab")).read_text().strip()
        target = EPADB.parent / "pcm16" / src.stem
        target.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as stream:
            save_recording(stream, target)
        yield src.stem, folder.name, text, target / "reading.wav"
    if not private:
        return
    cases = json.loads((REPORTS / "product-six-microphones.json").read_text(encoding="utf-8-sig"))["cases"]
    for key in ("P01", "P02", "P03", "P04", "P06", "P05"):
        path = Path("local/audio/attempts") / cases[key]["attempt_id"] / "reading.wav"
        if key != "P05":
            yield key, "local", None, path
            continue
        receipt = json.loads((REPORTS / "E031-audit/P05.json").read_text(encoding="utf-8"))
        for i, window in enumerate(receipt["article"]["windows"]):
            if window["status"] == "scored":
                name = f"P05-{i:02d}"
                clip = OUTPUT / (name + ".wav")
                clip.write_bytes(clip_recording_samples(path, window["start_sample"], window["end_sample"]))
                yield name, "local", None, clip


def prepare(private):
    from hashlib import sha256

    manifest = OUTPUT / "inputs.json"
    if manifest.exists() or any(OUTPUT.glob("*.jsonl")):
        raise FileExistsError("Archive the previous E032 run before preparing new recordings")
    seen, rows = set(), []
    for key, speaker, text, path in corpus(private):
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                raise ValueError(f"Expected mono PCM16 at {RATE} Hz for {key}")
            size = wav.getnframes()
            digest = sha256(wav.readframes(size)).hexdigest()
        if digest in seen:
            raise ValueError(f"Repeated PCM at {key}")
        seen.add(digest)
        rows.append(dict(id=key, speaker=speaker, reference=text, samples=size,
                         wav=path.as_posix(), sha256=_hash(path)))
    if (sum(r["id"].startswith("spkr") for r in rows) != 98
            or sum("_arctic_" in r["id"] for r in rows) != 108):
        raise ValueError("Incomplete public corpus")
    manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def baseline(rows):
    from importlib.metadata import version
    import os

    cache = Path("local/models/pronunciada").resolve()
    if version("pronunciada") != RELEASE or _hash(cache / MODEL_FOLDER / WEIGHTS["fp16"][0]) != WEIGHTS["fp16"][1]:
        raise ValueError("Pronunciada version or model mismatch")
    os.environ["PRONUNCIADA_CACHE"] = str(cache)
    _init("fp16", 2)
    with (OUTPUT / "baseline.jsonl").open("x", encoding="utf-8") as output:
        for row in rows:
            if row["reference"]:
                if _hash(Path(row["wav"])) != row["sha256"]:
                    raise ValueError("Input changed")
                item = _record(row, Path("."), True)
                print(json.dumps(item, default=_json_scalar, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true", help="Include cached P01–P06 and E031 windows")
    parser.add_argument("--baseline", action="store_true", help="Run in the original SpeakAI environment")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    recordings = prepare(args.private)
    print("Unique input files:", len(recordings), flush=True)
    if args.baseline:
        baseline(recordings)
