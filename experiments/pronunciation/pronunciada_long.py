"""Compare direct and sentence-window processing on natural public recordings."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from server.asr import RATE, TOKEN
from server.pronunciada_provider import PronunciadaProvider
from server.pronunciada_shadow import _window, assess, evaluate
from server.reading import ReadingAttempts
from server.speech import configured_providers
from server.storage import ArticleStore


def _performance(probes):
    measurements = [row["timings"] for row in probes if "timings" in row]
    return {"calls": len(probes), "successful": len(measurements),
            "elapsed_seconds": sum(row["elapsed_seconds"] for row in measurements),
            "cpu_seconds": sum(row["cpu_seconds"] for row in measurements),
            "peak_rss_bytes": max((row.get("peak_rss_bytes", 0) for row in measurements), default=0)}


def run(manifest, output, cache, local):
    document = json.loads(manifest.read_text(encoding="utf-8"))
    store = ArticleStore(local / "benchmark.sqlite3")
    providers = configured_providers(Path("local").resolve(), os.environ)
    attempts = ReadingAttempts(local, providers.asr, providers.pauses)
    results = []
    for item in document["recordings"]:
        wav = manifest.parent / item["wav"]
        reference = item["reference"]
        version = store.create(item["id"], reference)
        with wav.open("rb") as source:
            start = perf_counter()
            report = attempts.create(store, version, source)
            asr_elapsed = perf_counter() - start
        audio = attempts.audio_path(report["attempt_id"])
        provider = PronunciadaProvider(cache)
        try:
            direct = _window(reference, 0, len(reference), 0, report["duration_seconds"], "whole")
            raw = provider.score(audio, [direct])
            whole = raw["probes"][0]
            if "raw" in whole:
                whole["scoring"] = assess(direct, report, whole["raw"], whole["audio"])
        finally:
            provider.close()
        provider = PronunciadaProvider(cache)
        try:
            segmented = evaluate(provider, audio, reference, report)
        finally:
            provider.close()
        record = {"id": item["id"], "duration_seconds": report["duration_seconds"],
                  "reference_words": len(TOKEN.findall(reference)), "asr_and_save_seconds": asr_elapsed,
                  "direct": {"probe": direct, "result": whole, "model_load_seconds": raw["model_load_seconds"],
                             "performance": _performance([whole])},
                  "segmented": segmented | {"performance": _performance(segmented.get("probes", []))},
                  "sample_rate": RATE}
        results.append(record)
        print(f"{item['id']}: {record['direct']['performance']} / {record['segmented']['performance']}", flush=True)
    with output.open("x", encoding="utf-8") as result:
        json.dump({"basis": document["label_scope"], "recordings": results}, result, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--local", type=Path, default=Path("local/reports/pronunciada/long-run"))
    parser.add_argument("--cache", type=Path, default=Path("local/models/pronunciada"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve existing results")
    args.local.mkdir(parents=True, exist_ok=True)
    run(args.manifest, args.output, args.cache, args.local)


if __name__ == "__main__":
    main()
