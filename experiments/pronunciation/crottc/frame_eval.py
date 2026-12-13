"""Compare E033 frame captures against E032 on identical inputs. Local metrics only."""

import argparse
from collections import Counter
import json

import numpy as np

from .alignment import evaluate_case
from .annotations import lexicon, read_rows
from .bundle import digest, REVISION
from .compare import (compare_devices, frozen_trials, gates, GOALS, group_report, GROUPS,
                      THRESHOLD, validate)
from .frame_decode import inventory, replay
from .frame_review import audit, screen
from .inputs import OUTPUT
from .performance import signature, summarize
from .worker import FRAMES


def capture(path, device, manifest, labels):
    raw = read_rows(path)
    meta = validate(manifest, raw, device, frames_only=True)
    if (meta["labels"] != labels or not meta.get("capture") or "P05" in raw
            or any(r.get("failed") or (r["meta"] and r["meta"] != meta) for r in raw.values())):
        raise ValueError("Require one complete supervised frame run without whole articles")
    return raw


def costs(rows, keys, samples):
    subset = [rows[k] for k in keys]
    metrics = summarize(subset, sum(samples[k] for k in keys) / 16000)
    metrics["p95"] = float(np.quantile([r["elapsed_s"] for r in subset], .95))
    return metrics


def evaluate(gpu_name, cpu_name, old_name, bench_name=None):
    manifest = json.loads((OUTPUT / "inputs.json").read_text(encoding="utf-8"))
    samples = {r["id"]: r["samples"] for r in manifest if r["id"] != "P05"}
    paths = [OUTPUT / (old_name + ".jsonl"), FRAMES / (gpu_name + ".jsonl"),
             FRAMES / (cpu_name + ".jsonl"), OUTPUT / "baseline.jsonl", OUTPUT / "inputs.json"]
    old = read_rows(paths[0])
    labels = validate(manifest, old, "cuda:0")["labels"]
    phones = inventory(labels)
    gpu = capture(paths[1], "cuda:0", manifest, labels)
    cpu = capture(paths[2], "cpu", manifest, labels)
    baseline = read_rows(paths[3])
    if old.keys() != gpu.keys() or any(r.get("failed") for r in old.values()):
        raise ValueError("Incomplete reference batch")
    dictionary = lexicon()
    primary, secondary, other, reviews = {}, {}, {}, {}
    for key, size in samples.items():
        primary[key], secondary[key], probabilities = replay(gpu[key], size, labels)
        other[key], _, _ = replay(cpu[key], size, labels)
        if key in baseline:
            reviews[key] = screen(baseline[key]["native"], dictionary, primary[key]["peaks"],
                                  probabilities, phones)

    # Load annotations only after both decoders and the review queue are fixed.
    public, trials = frozen_trials(manifest)
    systems = {"original": old, "direct": primary, "smooth": secondary}
    rows = {name: [evaluate_case(t, batch[t["id"]]) for t in trials] for name, batch in systems.items()}
    metrics = {name: group_report(results) for name, results in rows.items()}
    for name in GROUPS:
        paired = metrics["original"][name]["paired"]
        if any(m[name]["paired"] != paired or m[name]["failed"] for m in metrics.values()):
            raise ValueError("Changed denominator or empty prediction")
    comparison = {}
    for name in GROUPS:
        counts, misses = Counter(), Counter()
        for i, trial in enumerate(trials):
            if trial["group"] != name and not (name == "mixed18" and trial["group"] != "epa"):
                continue
            review, shared = reviews[trial["id"]]
            changes, labels_missed = audit(rows["original"][i], rows["direct"][i], rows["smooth"][i],
                                           review, trial["projection"], shared)
            counts.update(changes)
            misses.update(labels_missed)
        comparison[name] = dict(counts=counts, misses=misses.most_common())
    splits = dict(public=[r["id"] for r in public],
                  windows=[k for k in samples if k.startswith("P05-")],
                  short=[r["id"] for r in manifest if r["speaker"] == "local"
                         and not r["id"].startswith("P05")])
    speed = {name: {device: costs(batch, keys, samples)
                    for device, batch in (("old_gpu", old), ("gpu", gpu), ("cpu", cpu))}
             for name, keys in splits.items() if keys}
    if bench_name:
        paths.append(OUTPUT / (bench_name + ".jsonl"))
        bench = read_rows(paths[-1])
        validate([r for r in manifest if r["speaker"] == "local"], bench, "cuda:0")
        if "P05" in bench or any(r.get("failed") or r["sequence"] != old[k]["sequence"]
                                 for k, r in bench.items()):
            raise ValueError("Joint decoder rerun differs from the reference")
        for name in ("short", "windows"):
            speed[name]["rerun_gpu"] = costs(bench, splits[name], samples)
    return dict(revision=REVISION, release=False, threshold=THRESHOLD, goals=GOALS,
                inputs=[(path.name, digest(path)) for path in paths], methods=metrics,
                comparisons=comparison, costs=speed, devices=compare_devices(trials, primary, other),
                gates={k: gates(metrics["direct"][k]["predicted"]) for k in ("epa", "upstream6")},
                same_peaks=sum(signature(gpu[k]) == signature(old[k]) for k in gpu),
                same_devices=sum(signature(gpu[k]) == signature(cpu[k]) for k in gpu), n=len(gpu))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="gpu-direct")
    parser.add_argument("--cpu", default="cpu-direct")
    parser.add_argument("--original", default="gpu-full")
    parser.add_argument("--bench", help="Optional short and windowed rerun of the joint decoder")
    args = parser.parse_args()
    if not all(stem.replace("-", "").isalnum() for stem in vars(args).values() if stem is not None):
        parser.error("Use simple run names")
    data = evaluate(args.gpu, args.cpu, args.original, args.bench)
    print(json.dumps(data, allow_nan=False))
