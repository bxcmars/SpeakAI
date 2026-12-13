"""Build practice recommendations and comparable history from saved evidence."""

from collections import Counter, defaultdict
from math import isfinite

from .comparison import _incompatible, _recorded_model


ISSUE_KINDS = {"suspected_omission", "suspected_substitution", "suspected_repetition", "suspected_addition"}


def _segment_for(segments: list[dict], finding: dict) -> dict | None:
    start, end = finding.get("start_offset"), finding.get("end_offset")
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        return None
    for segment in segments:
        if segment["start"] <= start < segment["end"] and end <= segment["end"]:
            return segment
    if start == end and segments:
        return min(segments, key=lambda segment: min(abs(start - segment["start"]), abs(start - segment["end"])))
    return None


def _issues(report: dict) -> list[dict]:
    return [item for item in (report.get("findings") or []) if item.get("kind") in ISSUE_KINDS]


def _practice_items(report: dict) -> list[dict]:
    # Timing conflicts belong in the listening queue only, never in error trends.
    return [item for item in report.get("findings") or [] if not item.get("user_disputed")
            and (item.get("kind") in ISSUE_KINDS or item.get("kind") == "alignment_review")]


def _same_word(item, row):
    return all(item.get(key) is not None and item[key] == row.get(key)
               for key in ("word_id", "start_offset", "expected"))


def recommended_practice(article: dict, first: dict, retries: list[dict], *, limit=8) -> list[dict]:
    segments = article["retry_segments"]
    targets = defaultdict(list)
    for finding in _practice_items(first):
        segment = _segment_for(segments, finding)
        if segment is not None:
            targets[segment["id"]].append(finding)

    queues = []
    for segment in segments:
        issues = targets.get(segment["id"])
        if not issues:
            continue
        latest = next((retry for retry in reversed(retries)
                       if retry.get("retry_segment_id") == segment["id"] or
                       (retry.get("start_offset"), retry.get("end_offset")) == (segment["start"], segment["end"])), None)
        if (latest and latest.get("first_attempt_id", first["attempt_id"]) == first["attempt_id"]
                and latest.get("version_id") == first.get("version_id")
                and _recorded_model(first) is not None and _recorded_model(first) == _recorded_model(latest)
                and first.get("assessment_version") == latest.get("assessment_version")
                and latest.get("recognized_words") and isinstance(latest.get("findings"), list)):
            original = issues
            issues = _practice_items(latest)
            older = latest.get("findings_version", 1) < first.get("findings_version", 1)
            for item in original:
                if any(other.get("user_disputed") and _same_word(item, other) for other in latest["findings"]):
                    continue
                if item["kind"] == "alignment_review":
                    if any(_same_word(item, other) for other in issues):
                        continue
                    if not older and any(_same_word(item, row) and row.get("retry_status") == "matched"
                                         for row in latest.get("comparison", [])):
                        continue
                    issues.append(item)
                elif older and item["kind"] != "suspected_omission":
                    issues.append(item)
                elif (any(row.get("retry_status") == "unconfirmed" and row["expected"] == item.get("expected")
                          for row in latest.get("comparison", []))
                      and not any(other.get("expected") == item.get("expected") for other in issues)):
                    issues.append(item)
        if not issues:
            continue
        queues.append({
            "article_id": article["article_id"], "title": article["title"], "version_id": article["version_id"],
            "attempt_id": first["attempt_id"], "segment_id": segment["id"], "text": segment["text"],
            "issues": [{"kind": item["kind"], "expected": item.get("expected"), "spoken": item.get("spoken"),
                        "audio_url": item.get("audio_url")} for item in issues],
        })
    return sorted(queues, key=lambda row: (-len(row["issues"]), row["segment_id"]))[:limit]


def _measure(value) -> float | None:
    return value if type(value) in (int, float) and isfinite(value) and value >= 0 else None


def _pause_identity(report: dict) -> tuple | None:
    pauses = report.get("pause_analysis") or {}
    if pauses.get("status") != "measured" or not isinstance(pauses.get("pauses"), list):
        return None
    if not pauses.get("basis") or _measure(pauses.get("minimum_seconds")) is None:
        return None
    return pauses["basis"], pauses["minimum_seconds"]


def _recent_comparable_basis(identities):
    usable = [identity for identity in identities if identity is not None]
    counts = Counter(usable)
    return next((identity for identity in usable if counts[identity] >= 2), usable[0] if usable else None)


def _validated_article_scores(analysis):
    scores = analysis.get("scores") or {}
    if (analysis.get("score_status") != "validated" or analysis.get("score_scope") != "article"
            or scores.get("scope") != "article" or not scores.get("calibration_id")):
        return {}
    result = {"calibration_id": scores["calibration_id"], "dimensions": {}}
    for key in ("pronunciation_accuracy", "overall", "vowels", "consonants"):
        if (scores.get("basis", {}).get(key, {}).get("source") != "independent_human_ratings"
                or key in analysis.get("score_axis_reasons", {})):
            continue
        dimension = key in ("vowels", "consonants")
        value = _measure((scores.get("dimensions", {}) if dimension else scores).get(key))
        if value is not None and value <= 100:
            (result["dimensions"] if dimension else result)[key] = value
    return result if len(result) > 2 or result["dimensions"] else {}


def progress_series(reports: list[dict], acoustic: dict[str, dict]) -> dict:
    groups: list[list[dict]] = []
    for report in reports:
        if not report.get("created_at") or _incompatible(report, report) is not None:
            continue
        group = next((group for group in groups if _incompatible(group[0], report) is None), None)
        if group is None:
            groups.append([report])
        else:
            group.append(report)
    if not groups:
        return {"points": [], "excluded": len(reports)}
    comparable = next((group for group in groups if len(group) >= 2), groups[0])
    pause_basis = _recent_comparable_basis(_pause_identity(report) for report in comparable)
    stored_scores = [_validated_article_scores(acoustic.get(report["attempt_id"], {})) for report in comparable]
    score_basis = _recent_comparable_basis(score.get("calibration_id") for score in stored_scores)
    points = []
    for report, score in zip(reversed(comparable), reversed(stored_scores), strict=True):
        duration = _measure(report.get("duration_seconds"))
        words = report.get("recognized_words")
        pause_seconds = None
        if pause_basis and _pause_identity(report) == pause_basis:
            measured = [_measure(pause.get("duration_seconds")) for pause in report["pause_analysis"]["pauses"]]
            if all(value is not None for value in measured):
                pause_seconds = round(sum(measured), 3)
        score = score if score_basis and score.get("calibration_id") == score_basis else {}
        dimensions = score.get("dimensions") or {}
        issues = _issues(report) if isinstance(report.get("findings"), list) else None
        finding_version = report.get("findings_version", 1)
        points.append({
            "attempt_id": report["attempt_id"], "created_at": report["created_at"],
            "recognized_wpm": round(60 * len(words) / duration, 1) if duration and isinstance(words, list) else None,
            "omission_count": sum(item["kind"] == "suspected_omission" for item in issues) if issues is not None else None,
            "issue_count": len(issues) if issues is not None and finding_version == 2 else None,
            "pause_seconds": pause_seconds,
            "pronunciation_accuracy": score.get("pronunciation_accuracy"), "overall": score.get("overall"),
            "vowels": dimensions.get("vowels"), "consonants": dimensions.get("consonants"),
        })
    return {"points": points, "excluded": len(reports) - len(comparable)}
