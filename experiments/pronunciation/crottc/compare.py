"""Score the preregistered comparison and two sensitivity checks. No server writes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from statistics import fmean

import numpy as np

from .alignment import evaluate_case
from .annotations import cases, read_rows
from .bundle import REVISION, digest
from .inputs import OUTPUT, REPORTS
from ..pronunciada_holdout import SEED, THRESHOLD

GROUPS = ("epa", "upstream6", "overlap12", "mixed18")
PUBLIC_INPUTS = "a3b038654715b8995de54e7addadcdc581b0572a562486eb4572e054e0203d5a"
GOALS = {"precision": .80, "recall": .65, "f1": .70}


def gates(v):
    return {k: v[k] is not None and v[k] >= target for k, target in GOALS.items()}


def ratio(a, b):
    return a / b if b else None


def confusion(phones, field):
    counts = Counter()
    for p in phones:
        if p[field] is None:
            continue
        positive = p["tag"] in {"s", "d"}
        counts[("t" if positive == p[field] else "f") + ("p" if p[field] else "n")] += 1
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    return dict(n=tp + fp + fn + tn, tp=tp, fp=fp, fn=fn, tn=tn,
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


def bootstrap(by_speaker):
    # Same draw for both systems and their difference. Never sample phones independently.
    counts = np.asarray([[[r[field][key] for key in ("tp", "fp", "fn")]
                          for field in ("baseline", "predicted")] for r in by_speaker])
    draw = np.random.default_rng(SEED).integers(len(counts), size=(10000, len(counts)))
    tp, fp, fn = counts[draw].sum(axis=1).transpose(2, 0, 1)
    bounds = {}
    for name, denominator in (("precision", tp + fp), ("recall", tp + fn), ("f1", tp + .5 * (fp + fn))):
        values = np.divide(tp, denominator, out=np.full(tp.shape, np.nan), where=denominator != 0)
        bars = {}
        for key, array in (("baseline", values[:, 0]), ("predicted", values[:, 1]),
                           ("difference", values[:, 1] - values[:, 0])):
            valid = array[np.isfinite(array)]
            bars[key] = dict(n=len(valid), ci=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None)
        bounds[name] = bars
    return bounds


def timing(phones, key):
    offsets = []
    eligible = 0
    for p in phones:
        if p["tag"] == "d" or not p["time"]:
            continue
        a, b = p["time"]
        if not 0 <= a < b:
            continue
        eligible += 1
        span = p.get(key)
        if not span:
            continue
        x, y = (span["start"], span["end"]) if key == "frame" else span
        if x is None or y is None or not 0 <= x < y:
            continue
        offsets.append((abs(a - x), abs(b - y), max(a, x) >= min(b, y)))
    return dict(eligible=eligible, n=len(offsets), disjoint=sum(o[2] for o in offsets),
                start_ms=1000 * fmean(o[0] for o in offsets) if offsets else None,
                end_ms=1000 * fmean(o[1] for o in offsets) if offsets else None)


def audit_status(p):
    if not p["comparable"]:
        return "abstain"
    if not p["agreement"]:
        return "disagree"
    if not p["predicted"]:
        return "no_alert"
    if not p["stable"] or not p["text_stable"]:
        return "ambiguous_or_variant"
    if not p["frame"] or not p.get("native_time"):
        return "no_time"
    a, b = p["native_time"]
    if a is None or b is None or max(a, p["frame"]["start"]) >= min(b, p["frame"]["end"]):
        return "no_overlap"
    return "listen_only"


def summary(rows):
    phones = [p for r in rows for p in r["details"]]
    pairs = [p for p in phones if p["comparable"]]
    good = [r for r in rows if not r["failed"]]
    errors = sum(p["tag"] in {"s", "d"} for p in phones)
    heard = sum(r["actual_count"] for r in good)
    edits = {k: sum(r["edits"][k] for r in good) for k in ("s", "d", "a")}
    additions = {k: sum(r["added"][k] for r in rows) for k in ("actual", "predicted", "at_gap", "exact")}
    stats = dict(n=len(rows), speakers=len({r["speaker"] for r in rows}), failed=len(rows) - len(good),
                 targets=len(phones), errors=errors, paired=len(pairs), baseline=confusion(pairs, "baseline"),
                 predicted=confusion(pairs, "predicted"), projected=confusion(pairs, "projected"),
                 matched=sum(p["baseline"] is not None for p in phones),
                 aligned=sum(p["stable"] for p in phones), text_stable=sum(p["text_stable"] for p in phones),
                 heard=heard, edits=edits, per=ratio(sum(edits.values()), heard), additions=additions,
                 repetitions=sum(r["repeated_pairs"] > 0 for r in good),
                 unknown=sum(r["unknown"] for r in good), unknown_output=sum(r["unknown_output"] for r in good),
                 output=sum(r["output_count"] for r in good), collapsed=sum(
                     p["tag"] == "s" and p["target"] == p["actual"] for p in phones),
                 baseline_time=timing(phones, "native_time"), frame_time=timing(phones, "frame"),
                 decisions=dict(Counter(audit_status(p) for p in phones)))
    for field in ("baseline", "predicted"):
        stats[field]["all_recall"] = ratio(confusion(phones, field)["tp"], errors)
    common = [p for p in phones if p.get("native_time") and p["frame"]
              and None not in p["native_time"] and 0 <= p["native_time"][0] < p["native_time"][1]]
    stats["common_native"] = timing(common, "native_time")
    stats["common_frame"] = timing(common, "frame")
    for tag in ("s", "d"):
        subset = [p for p in pairs if p["tag"] == tag]
        stats[tag] = dict(n=len(subset), baseline=sum(p["baseline"] for p in subset),
                          predicted=sum(p["predicted"] for p in subset),
                          flagged=sum(p["predicted_tag"] == tag for p in pairs),
                          typed=sum(p["predicted_tag"] == tag for p in subset),
                          named=sum(p["predicted_tag"] == tag and p["recognized"] == p["actual"]
                                    and p["actual"] != p["target"] for p in subset))
    both = [dict(p, joint=p["baseline"] and p["predicted"],
                 listen=audit_status(p) == "listen_only") for p in pairs]
    for field in ("joint", "listen"):
        stats[field] = confusion(both, field)
    stats["conflicts"] = sum(not p["agreement"] for p in pairs)
    stats["stable_pairs"] = confusion((p for p in pairs if p["stable"]), "predicted")
    return stats


def group_report(rows):
    groups = {}
    for name in GROUPS:
        subset = [r for r in rows if (r["group"] != "epa" if name == "mixed18" else r["group"] == name)]
        stats = summary(subset)
        for key in ("speaker", "language"):
            stats[key] = {k: summary([r for r in subset if r[key] == k]) for k in sorted({r[key] for r in subset})}
        for r in subset:
            stats["speaker"][r["speaker"]]["language_name"] = r["language"]
        stats["bootstrap"] = bootstrap(list(stats["speaker"].values()))
        groups[name] = stats
    return groups


def validate(inputs, results, device, frames_only=False):
    # Whole P05 is an independent stress test. Every window and public case is mandatory.
    if "P05" not in results:
        inputs = [r for r in inputs if not (r["id"] == "P05" and r.get("speaker") == "local")]
    keys = {r["id"]: r["sha256"] for r in inputs}
    if not keys or len(keys) != len(inputs) or results.keys() != keys.keys():
        raise ValueError("Trial incomplete or duplicate")
    meta = next(iter(results.values()))["meta"]
    if (not meta["offline"] or meta["revision"] != REVISION or meta["device"] != device
            or meta.get("frames_only", False) != frames_only):
        raise ValueError("Wrong revision, device or mode")
    for key, row in results.items():
        if row["sha256"] != keys[key]:
            raise ValueError(f"Input mismatch for {key}")
        if row.get("failed") or frames_only:
            continue
        if row["sequence"].split() != [meta["labels"][i] for i in row["tokens"]]:
            raise ValueError("Inconsistent decoding")
    return meta


def ctc_result(row):
    # Reject absent/ambiguous probes. Do not borrow logits from a different path.
    paths = [p["sequence"] for p in row.get("ctc_paths", []) if p["wrapper"]]
    if not paths or any(p != paths[0] for p in paths):
        return {"failed": "No verified CTC output"}
    return dict(row, sequence=" ".join(paths[0]))


def compare_devices(trials, gpu, cpu):
    """A secondary reproducibility check. The candidate gates remain on the main run."""
    results = {}
    for name in GROUPS:
        subset = [r for r in trials if (r["group"] != "epa" if name == "mixed18" else r["group"] == name)]
        rows, same, comparable, changed = [], 0, 0, 0
        for trial in subset:
            k = trial["id"]
            a, b = evaluate_case(trial, gpu[k]), evaluate_case(trial, cpu[k])
            rows.append(b)
            if a["failed"] or b["failed"]:
                continue
            same += gpu[k]["tokens"] == cpu[k]["tokens"]
            for x, y in zip(a["details"], b["details"], strict=True):
                if x["comparable"] and y["comparable"]:
                    comparable += 1
                    changed += x["predicted"] != y["predicted"]
        results[name] = dict(summary(rows), identical=same, comparable=comparable, changed=changed)
    return results


def frozen_trials(manifest):
    public = [{k: r[k] for k in ("id", "speaker", "reference", "sha256")} for r in manifest if r["reference"]]
    if sha256(json.dumps(public, sort_keys=True).encode()).hexdigest() != PUBLIC_INPUTS:
        raise ValueError("Frozen public inputs changed")
    trials = list(cases())
    if {r["id"]: r["speaker"] for r in trials} != {r["id"]: r["speaker"] for r in public}:
        raise ValueError("Baseline cases or speakers changed")
    check = json.loads((REPORTS / "holdout-v1.json").read_text(encoding="utf-8"))
    result = confusion([dict(tag=p["tag"], baseline=p["score"] <= THRESHOLD)
                        for case in trials if case["group"] != "epa" for p in case["gold"]
                        if p.get("score") is not None], "baseline")
    if (THRESHOLD != check["threshold_le"] or any(result[k] != v
            for k, v in check["pooled"]["counts"].items())):
        raise ValueError("Paired comparison does not reproduce PR #26")
    return public, trials


def evaluate(run, cpu_public=None):
    raw = read_rows(run)
    manifest = json.loads((OUTPUT / "inputs.json").read_text(encoding="utf-8"))
    validate(manifest, raw, "cuda:0")
    if "P05" in raw:
        whole = {"status": "failed" if raw["P05"].get("failed") else "returned"}
    else:
        whole = {"status": "not_measured"}
    public, trials = frozen_trials(manifest)
    data = {"whole_gpu": whole}
    for path in ("main", "ctc"):
        results = [evaluate_case(r, raw[r["id"]] if path == "main" else ctc_result(raw[r["id"]]))
                   for r in trials]
        data[path] = group_report(results)
        with (OUTPUT / f"{run.stem}-{path}-audit.jsonl").open("w", encoding="utf-8") as out:
            for row in results:
                print(json.dumps(dict(row, revision=REVISION, mode=path, baseline_version="1.3.0-fp16",
                                      sha256=raw[row["id"]]["sha256"], threshold=THRESHOLD,
                                      release=False, details=[dict(p, status=audit_status(p)) for p in row["details"]]),
                                 allow_nan=False), file=out)
    data["goals"] = GOALS
    data["checks"] = {group: gates(data["main"][group]["predicted"]) for group in ("epa", "upstream6")}
    data["release"] = False
    data["inputs"] = {p.name: digest(p) for p in (run, OUTPUT / "inputs.json", OUTPUT / "baseline.jsonl")}
    if cpu_public:
        cpu = read_rows(cpu_public)
        validate(public, cpu, "cpu")
        data["devices"] = compare_devices(trials, raw, cpu)
        data["inputs"][cpu_public.name] = digest(cpu_public)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="gpu-full")
    parser.add_argument("--cpu", help="Optional serial P01–P06 benchmark stem")
    parser.add_argument("--cpu-public", help="Optional independent CPU decoding of all public recordings")
    parser.add_argument("--cpu-frames", help="Optional CPU frame-only run stem")
    parser.add_argument("--gpu-frames", help="Optional CUDA frame-only run stem")
    parser.add_argument("--stopped-whole", action="store_true", help="Verify and include the local P05 stop receipt")
    args = parser.parse_args()
    if (args.cpu_frames or args.gpu_frames) and not args.cpu:
        parser.error("Supply --cpu to validate the additional frame runs")
    for stem in (args.run, args.cpu, args.cpu_public, args.cpu_frames, args.gpu_frames):
        if stem is not None and not stem.replace("-", "").isalnum():
            parser.error("Use a simple run name")
    path = OUTPUT / (args.run + ".jsonl")
    cpu_public = OUTPUT / (args.cpu_public + ".jsonl") if args.cpu_public else None
    data = evaluate(path, cpu_public)
    if args.stopped_whole:
        evidence = OUTPUT.parents[2] / "evidence/E032-P05-stop.json"
        stop = json.loads(evidence.read_text(encoding="utf-8-sig"))
        if (data["whole_gpu"]["status"] != "not_measured" or stop["case_id"] != "P05"
                or stop["status"] != "performance_failure" or not stop["process_exit_confirmed"]
                or stop["gpu_sha256"] != data["inputs"][path.name] or stop["device"] != "cuda:0"):
            raise ValueError("Stop receipt does not match this run")
        data["whole_gpu"] = stop
        data["inputs"][evidence.name] = digest(evidence)
    if args.cpu:
        from .performance import benchmarks

        cpu = OUTPUT / (args.cpu + ".jsonl")
        probes = {device: OUTPUT / (stem + ".jsonl")
                  for device, stem in (("cpu", args.cpu_frames), ("cuda:0", args.gpu_frames)) if stem}
        data["performance"] = benchmarks(path, cpu, probes, cpu_public)
        data["inputs"].update({p.name: digest(p) for p in probes.values()})
        data["inputs"][cpu.name] = digest(cpu)
    output = OUTPUT / (args.run + "-summary")
    output.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    print(output.with_suffix(".json"))
