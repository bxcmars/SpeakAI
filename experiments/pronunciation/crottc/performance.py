"""Summarize completed worker calls without treating a stopped stress test as a scored window."""

import json
from statistics import median

from .annotations import read_rows
from .compare import validate, ratio
from .inputs import OUTPUT, REPORTS


def summarize(rows, seconds, native=False):
    if any(r.get("failed") and "peak_rss" not in r for r in rows):
        raise ValueError("Incomplete timing batch. Check the worker failure rows.")
    calls = [r["elapsed_seconds" if native else "elapsed_s"] for r in rows]
    card = [r["peak_gpu"] for r in rows if r.get("peak_gpu")]
    return dict(calls=len(rows), failed=sum(bool(r.get("failed") or r.get("reason")) for r in rows),
                duration=seconds, total=sum(calls), median=median(calls), rtf=ratio(sum(calls), seconds),
                rss=max(r["peak_rss_bytes" if native else "peak_rss"] for r in rows),
                gpu=max(card, default=None), peaks=None if native or any(r.get("peaks") is None for r in rows)
                else sum(len(r["peaks"]) for r in rows),
                tokens=None if native else sum(sum(t != 9 for t in r.get("tokens", [])) for r in rows))


def signature(row):
    if row.get("peaks") is None:
        return None
    return [(p["phone"], p["start"], p["end"]) for p in row["peaks"]]


def benchmarks(gpu_path, cpu_path, probes, cpu_public=None):
    manifest = json.loads((OUTPUT / "inputs.json").read_text(encoding="utf-8"))
    private = [r for r in manifest if r["speaker"] == "local"]
    public = [r["id"] for r in manifest if r["reference"]]
    gpu, cpu = read_rows(gpu_path), read_rows(cpu_path)
    native = read_rows(OUTPUT / "baseline.jsonl")
    sizes = {r["id"]: r["samples"] for r in manifest}
    meta = {"gpu": validate(manifest, gpu, "cuda:0"), "cpu": validate(private, cpu, "cpu")}
    if cpu_public:
        other = read_rows(cpu_public)
        meta["cpu_public"] = validate([r for r in manifest if r["reference"]], other, "cpu")
    meta["native"] = dict(load_s=next(iter(native.values()))["model_load_seconds"])
    groups = {"public": public, "short": ["P01", "P02", "P03", "P04", "P06"],
              "windows": [r["id"] for r in private if r["id"].startswith("P05-")]}
    if "P05" in sizes:  # Historical E032 manifests only.
        groups["whole"] = ["P05"]
    extra = {}
    for device, path in probes.items():
        name = "cpu_frames" if device == "cpu" else "gpu_frames"
        extra[name] = read_rows(path)
        meta[name] = validate(manifest, extra[name], device, frames_only=True)
    timings = {}
    for group, keys in groups.items():
        seconds = sum(sizes[k] for k in keys) / 16000
        devices = {"gpu": gpu, "native": native} if group == "public" else {"gpu": gpu, "cpu": cpu}
        if group == "public" and cpu_public:
            devices["cpu_public"] = other
        if group == "whole":
            devices = {device: rows for device, rows in devices.items() if "P05" in rows}
        timings[group] = {device: summarize([rows[k] for k in keys], seconds, device == "native")
                          for device, rows in devices.items()}
        if group != "public" and "gpu" in devices and "cpu" in devices:
            timings[group]["identical"] = sum(gpu[k].get("tokens") == cpu[k].get("tokens")
                                              and "tokens" in gpu[k] for k in keys)
        for name, frame_rows in extra.items():
            if group == "whole" and "P05" not in frame_rows:
                continue
            original = gpu
            if name == "cpu_frames":
                original = cpu if group != "public" else (other if cpu_public else gpu)
            stats = summarize([frame_rows[k] for k in keys], seconds)
            stats["tokens"] = None
            comparable = [k for k in keys if k in original and signature(original[k]) is not None
                          and signature(frame_rows[k]) is not None]
            stats["comparable"] = len(comparable)
            stats["matching"] = sum(signature(frame_rows[k]) == signature(original[k]) for k in comparable)
            timings[group][name] = stats
    article = json.loads((REPORTS / "E031-audit/P05.json").read_text(encoding="utf-8"))
    valid = [w for w in article["article"]["windows"] if w["status"] == "scored"]
    if [w["end_sample"] - w["start_sample"] for w in valid] != [sizes[k] for k in groups["windows"]]:
        raise ValueError("P05 windows differ from PR #26")
    checks = dict(samples=len(gpu), both_match=sum(len(r.get("ctc_paths", [])) == 2 and
                  all(b["wrapper"] for b in r["ctc_paths"]) for r in gpu.values()),
                  verified_frames=sum(r.get("peaks") is not None for r in gpu.values()))
    return dict(meta=meta, series=timings, checks=checks, old_windows=article["performance"])
