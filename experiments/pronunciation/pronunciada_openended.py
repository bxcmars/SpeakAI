"""Reproduce the OpenEnded spontaneous transfer comparison from prepared real audio."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from server.asr import RATE, LocalAsr, RecordingError, save_recording
from server.pronunciada_provider import PronunciadaProvider

from .pronunciada_metrics import _pearson, _ranks


_AXES = {"fluency": "fluency", "prosody": "prosodic"}


def _correlations(pairs):
    if len(pairs) < 2:
        return {"n": len(pairs), "pearson": None, "spearman": None, "speaker_bootstrap_spearman_ci": None}
    first, second = zip(*pairs, strict=True)
    weights = [1] * len(pairs)
    random = Random(20261208)
    bootstraps = []
    for _ in range(600):
        a, b = zip(*random.choices(pairs, k=len(pairs)), strict=True)
        correlation = _pearson(_ranks(a), _ranks(b), weights)
        if correlation is not None:
            bootstraps.append(correlation)
    bootstraps.sort()
    interval = [bootstraps[int((len(bootstraps) - 1) * q)] for q in (.025, .975)] if bootstraps else None
    return {"n": len(pairs), "pearson": _pearson(first, second, weights),
            "spearman": _pearson(_ranks(first), _ranks(second), weights), "speaker_bootstrap_spearman_ci": interval}


def run(manifest, cache, asr_model):
    samples = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    if len({row["speaker"] for row in samples}) != len(samples):
        raise ValueError("This bootstrap requires one retained sample per speaker")
    asr = LocalAsr(asr_model)
    provider = PronunciadaProvider(cache)
    rows = []
    try:
        for row in samples:
            wav = (manifest.parent / row["wavname"]).resolve()
            if wav.parent != manifest.parent.resolve():
                raise ValueError("Prepared WAV must be next to the OpenEnded manifest")
            with wav.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != row["audio_sha256"]:
                    raise ValueError(f"Prepared WAV hash mismatch: {wav.name}")
            outcome = {"id": wav.stem, "predictions": {}, "reason": None,
                       "human": {axis: float(row[axis.capitalize()]) for axis in _AXES}}
            try:
                with TemporaryDirectory(dir=manifest.parent) as directory, wav.open("rb") as stream:
                    location = Path(directory)
                    length = save_recording(stream, location)
                    normalized = location / "reading.wav"
                    transcript = asr.transcribe(normalized).text
                    result = provider.score(normalized, [{"text": transcript, "start_sample": 0,
                                                         "end_sample": round(length * RATE)}])["probes"][0]
                raw = result.get("raw") or {}
                if result.get("error") or raw.get("audio", {}).get("retry_recommended"):
                    outcome["reason"] = result.get("error") or "native_retry_recommended"
                else:
                    outcome["predictions"] = {axis: raw["scores"][field] * 100 for axis, field in _AXES.items()
                                              if raw.get("scores", {}).get(field) is not None}
            except RecordingError as error:
                outcome["reason"] = str(error)
            rows.append(outcome)
    finally:
        provider.close()
    comparisons = {axis: _correlations([(row["human"][axis], row["predictions"][axis])
                                        for row in rows if axis in row["predictions"]]) for axis in _AXES}
    return {"basis": "free_reply_with_own_local_asr_as_reference", "release_evidence": False,
            "rank_comparison_only": True, "comparison": comparisons, "recordings": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("local/models/pronunciada"))
    parser.add_argument("--asr-model", type=Path, default=Path("local/models/asr/faster-whisper-base.en"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    result = run(args.manifest, args.cache, args.asr_model)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(result, destination, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result["comparison"], indent=2))


if __name__ == "__main__":
    main()
