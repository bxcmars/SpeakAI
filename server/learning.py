"""Personal practice derived only from immutable first readings and their linked retries."""
from collections import Counter, defaultdict
import re

from .comparison import _recorded_model
from .progress import _practice_items, _same_word, _segment_for, recommended_practice
from .text import retry_segment_spans


def _outcome(first, retries, item):
    """Use only the latest retry covering this exact word, including sentence retries."""
    start, end = item["start_offset"], item["end_offset"]
    for retry in retries:
        if (retry.get("scope") != "sentence" or retry.get("first_attempt_id") != first["attempt_id"]
                or retry.get("version_id") != first["version_id"] or retry.get("article_id") != first["article_id"]
                or type(retry.get("start_offset")) is not int or type(retry.get("end_offset")) is not int
                or not (retry["start_offset"] <= start < end <= retry["end_offset"])):
            continue
        result = {"retry_id": retry["attempt_id"], "change": "unconfirmed"}
        if (any(f.get("user_disputed") and _same_word(item, f) for f in retry.get("findings") or [])
                or not _recorded_model(first) or _recorded_model(first) != _recorded_model(retry)
                or first.get("assessment_version") is None
                or first["assessment_version"] != retry.get("assessment_version")
                or retry.get("findings_version", 1) < first.get("findings_version", 1)
                or retry.get("anchor_review") == "unavailable"
                or item.get("word_id") is None):
            return result
        for row in retry.get("comparison") or []:
            if not all(row.get(k) == item.get(k) for k in ("word_id", "start_offset", "expected")):
                continue
            if row.get("first_status", item["kind"]) != item["kind"]:
                continue
            if row.get("retry_status") in ("matched", "suspected_omission"):
                result["change"] = row["retry_status"]
                result["retry_audio"] = row.get("retry_context_audio_url")
            break
        return result
    return {"change": "pending"}


def overview(db, read_report):
    tasks = []
    marks = {(r["attempt_id"], r["segment_id"]): dict(focus=bool(r["focus"]), skipped=bool(r["skipped"]))
             for r in db.execute("SELECT * FROM practice_tasks WHERE focus OR skipped")}
    marked = {key[0] for key in marks}
    words = defaultdict(list)
    counts = Counter()
    changes = Counter()
    for version in db.execute("""SELECT v.* FROM article_versions v
            WHERE NOT EXISTS (SELECT 1 FROM deleted_articles d WHERE d.article_id=v.article_id)
            AND EXISTS (SELECT 1 FROM attempts a WHERE a.version_id=v.id) ORDER BY v.id DESC"""):
        body = version["body"]
        segments = [dict(id=a, start=a, end=b) for a, b in retry_segment_spans(body)]
        retries = defaultdict(list)
        for row in db.execute("""SELECT a.report, r.first_attempt_id FROM attempts a
                LEFT JOIN attempt_retries r ON a.id=r.attempt_id WHERE a.version_id=? ORDER BY a.rowid DESC""",
                              (version["id"],)):
            report = read_report(row["report"])
            if row["first_attempt_id"]:
                retries[row["first_attempt_id"]].append(report)
                continue
            if report.get("scope") not in ("article", "selection") or not report.get("attempt_id"):
                continue
            attempt = report["attempt_id"]
            if attempt in marked:
                article = dict(article_id=version["article_id"], title=version["title"],
                               version_id=version["id"], retry_segments=[
                                   seg | {"text": body[seg["start"]:seg["end"]]} for seg in segments])
                for task in recommended_practice(article, report, retries[attempt][::-1], limit=None):
                    flags = marks.get((attempt, task["segment_id"]))
                    if flags:
                        tasks.append(task | flags)
            seen = set()
            for item in _practice_items(report):
                segment = _segment_for(segments, item)
                if not segment:
                    continue
                start, end = item["start_offset"], item["end_offset"]
                key = (start, end, item["kind"], item.get("spoken"))
                if key in seen:
                    continue
                seen.add(key)
                counts[item["kind"]] += 1
                expected = item.get("expected") or ""
                if (not re.fullmatch(r"[a-zA-Z]+(?:['’\-][a-zA-Z]+)*", expected)
                        or expected != body[start:end] or item["kind"] == "suspected_addition"):
                    continue
                word = expected.lower().replace("’", "'")
                comparison = _outcome(report, retries[attempt], item)
                if item["kind"] in ("suspected_omission", "suspected_substitution", "alignment_review"):
                    changes[comparison["change"]] += 1
                words[word].append(dict(article_id=version["article_id"], title=version["title"],
                    version=version["version"], version_id=version["id"], attempt_id=attempt,
                    segment_id=segment["id"], text=body[segment["start"]:segment["end"]],
                    created_at=report.get("created_at"), kind=item["kind"], audio=item.get("audio_url"),
                    **comparison))
    return words, counts, changes, tasks
