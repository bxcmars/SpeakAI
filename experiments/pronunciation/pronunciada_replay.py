"""Recheck the fixed natural recordings from read-only saved ASR reports."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from server.pronunciada_provider import IDENTITY, PronunciadaProvider
from server.pronunciada_shadow import POLICY, _results, evaluate, verify_receipt
from .pronunciada_acceptance import collect
from .pronunciada_long import _performance


def originals(local):
    def connect(path):
        return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))

    query = """SELECT v.title, v.body, a.report FROM attempts a
               JOIN article_versions v ON v.id=a.version_id"""
    with connect(local / "db/pronunciada-acceptance.sqlite3") as db:
        case = collect(db, local)["cases"]["P05"]
        key = case["attempt_id"]
        _, body, raw = db.execute(query + " WHERE a.id=?", (key,)).fetchone()
        yield "P05", local / "audio/attempts" / key / "reading.wav", body, json.loads(raw)
    with connect(local / "reports/pronunciada/long-run-final/benchmark.sqlite3") as db:
        for title, body, raw in db.execute(query):
            if title in {"1089-134686-0003", "1221-135767-0003"}:
                yield title, local / "data/pronunciation/public/librispeech-long" / (title + ".wav"), body, json.loads(raw)


def recount(path, body, report):
    """Apply today's word checks to the original windows without moving their boundaries."""
    previous = json.loads(path.read_text(encoding="utf-8"))
    probes = [row["probe"] for row in previous["probes"]]
    if any(p["text"] != body[p["start_offset"]:p["end_offset"]] for p in probes):
        raise ValueError("Unexpected baseline article")
    targets = [dict(window, issue=next(iter(window["issues"]), None)) for window in previous["article"]["windows"]]
    audited = _results(probes, targets, previous, body, report)["article"]
    return {"original": previous["article"]["covered_words"], "audited": audited["covered_words"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--local", type=Path, default=Path("local"))
    parser.add_argument("--cache", type=Path, default=Path("local/models/pronunciada"))
    parser.add_argument("--baseline", type=Path, help="Directory of PR #25 evaluate() results named <key>.json")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(args.local.resolve()):
        parser.error("Keep private replay receipts under local/")
    args.output.mkdir(parents=True, exist_ok=False)
    total = 0
    with closing(PronunciadaProvider(args.cache)) as provider:
        for key, path, body, report in originals(args.local):
            receipt = evaluate(provider, path, body, report)
            probes = receipt.get("probes", [])
            article = receipt["article"]
            bounds = [(row["probe"]["start_sample"], row["probe"]["end_sample"]) for row in probes]
            if (not verify_receipt(receipt, body, report) or receipt["status"] != "complete"
                    or any(b > c for (_, b), (c, _) in zip(bounds, bounds[1:]))
                    or sum(w["target_words"] for w in article["windows"]) != article["target_words"]):
                raise ValueError(f"Invalid timeline or coverage for {key}")
            performance = _performance(probes)
            receipt.update(policy=POLICY, model=IDENTITY, performance=performance)
            if args.baseline:
                receipt["baseline"] = recount(args.baseline / (key + ".json"), body, report)
                print(key, receipt["baseline"])
            with (args.output / (key + ".json")).open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, allow_nan=False)
            print(key, article["covered_words"], article["target_words"], article["scored_windows"], performance)
            total += 1
    if total != 3:
        raise ValueError("Expected P05 and both public recordings")


if __name__ == "__main__":
    main()
