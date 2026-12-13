"""Collect the six Pronunciada browser acceptance receipts without modifying SpeakAI data."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3


MATERIALS = Path(__file__).with_name("pronunciada-acceptance")
_GROUPS = {
    "short": (("P01", "article"), ("P02", "article"), ("P03", "sentence"), ("P04", "article")),
    "article": (("P05", "article"), ("P06", "sentence")),
}
_RETRIES = {
    "P03": ("P02", "We packed fresh fruit for the morning walk."),
    "P06": ("P05", "I copied two facts into my notebook and checked their dates."),
}


def _receipt(local, attempt_id):
    if not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
        raise ValueError("Unexpected attempt ID in the local acceptance database")
    directory = local / "reports" / "pronunciada" / "shadow"
    try:
        shadow = json.loads((directory / f"{attempt_id}.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        shadow = None
    audio = local / "audio" / "attempts" / attempt_id / "reading.wav"
    return {
        "audio_available": audio.is_file(),
        "shadow_available": shadow is not None,
        "shadow_status": shadow.get("status") if shadow else None,
        "shadow_scoring": shadow.get("scoring") if shadow else None,
        "shadow_timings": shadow.get("timings") if shadow else None,
    }


def collect(db, local):
    groups, cases = {}, {}
    for group, expected in _GROUPS.items():
        title = f"Pronunciada E2E {group.title()}"
        source = (MATERIALS / f"{group}.txt").read_text(encoding="utf-8").strip()
        entries = db.execute("""
            SELECT a.id, v.id, v.body, a.report
            FROM attempts a JOIN article_versions v ON a.version_id = v.id
            WHERE v.title = ? ORDER BY a.rowid
        """, (title,)).fetchall()
        issue = None
        if len(entries) != len(expected):
            issue = "attempt_count"
        elif len({row[1] for row in entries}) != 1 or any(row[2].strip() != source for row in entries):
            issue = "article_version"
        reports = [json.loads(row[3]) for row in entries] if issue is None else []
        if issue is None and [report["scope"] for report in reports] != [scope for _, scope in expected]:
            issue = "scope_order"
        groups[group] = {"expected": len(expected), "found": len(entries), "issue": issue}
        if issue is not None:
            continue
        for (case_id, scope), entry, report in zip(expected, entries, reports, strict=True):
            attempt_id = entry[0]
            case = {
                "attempt_id": attempt_id,
                "version_id": entry[1],
                "scope": scope,
                "duration_seconds": report.get("duration_seconds"),
                "recognized_word_count": len(report.get("recognized_words", [])),
                **_receipt(local, attempt_id),
            }
            if case_id in _RETRIES:
                parent, sentence = _RETRIES[case_id]
                case["linked_to_expected_first_read"] = report.get("first_attempt_id") == cases[parent]["attempt_id"]
                case["requested_sentence_matches"] = report.get("sentence_text") == sentence
            if case_id == "P02":
                case["fresh_finding"] = next((finding for finding in report.get("findings", [])
                                               if finding.get("expected") == "fresh"), None)
            if case_id == "P03":
                case["fresh_comparison"] = next((item for item in report.get("comparison", [])
                                                  if item.get("expected") == "fresh"), None)
            cases[case_id] = case
    return {"groups": groups, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=Path("local"))
    parser.add_argument("--db", type=Path, help="defaults to <local>/db/pronunciada-acceptance.sqlite3")
    args = parser.parse_args()
    db_file = args.db or args.local / "db" / "pronunciada-acceptance.sqlite3"
    if not db_file.is_file():
        parser.exit(1, f"Acceptance recordings are pending. Database not found: {db_file}\n")
    with closing(sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        result = collect(db, args.local)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(any(group["issue"] for group in result["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
