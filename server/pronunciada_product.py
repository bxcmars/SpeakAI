"""Translate sealed shadow receipts to the local Pronunciada learning preview."""

from .asr import TOKEN, normalize_token
from .pronunciada_provider import IDENTITY, valid_native_timing
from .pronunciada_shadow import POLICY, _phone_evidence, verify_receipt
from .text import article_segments


_AXES = ("pronunciation_accuracy", "overall", "fluency", "completeness", "prosody", "vowels", "consonants")
_RECEIPT_POLICIES = ("pronunciada_shadow_evidence_v1", "pronunciada_shadow_evidence_v2", POLICY)
_SHORT_ACCURACY_AFFINE = (5.1948375574984595, .9205289774300605)
_SHORT_ACCURACY_SUPPORT = (30.222865778704012, 96.0611085253344)
_ARTICLE_MIN_COVERAGE = .70
_ARTICLE_MIN_WINDOWS = 3
_CONTENT_REASONS = ("reference_mismatch", "missing_reference_content", "content_difference_detected",
                    "content_alignment_ambiguous", "insufficient_reference_alignment", "no_reliable_speech",
                    "recording_too_short", "native_audio_retry", "low_recording_level", "background_noise",
                    "insufficient_phone_evidence", "native_score_unavailable")


def _score(value):
    return type(value) in (int, float) and 0 <= value <= 100


def _valid_short(attempt, text):
    start, stop = attempt.get("start_offset"), attempt.get("end_offset")
    duration = attempt.get("duration_seconds")
    return (type(start) is int and type(stop) is int and type(duration) in (float, int) and .8 <= duration <= 15
            and any((start, stop) == (a, b) for kind, a, b in article_segments(text) if kind == "sentence")
            and 5 <= len(TOKEN.findall(text, start, stop)) <= 20)


def _short(attempt, text, receipt):
    if not _valid_short(attempt, text):
        return {}, "short_sentence_out_of_scope"
    scoring = _object(receipt.get("scoring"))
    if scoring.get("status") != "eligible" or scoring.get("issues") or attempt.get("findings"):
        issues = scoring.get("issues") if isinstance(scoring.get("issues"), list) else ()
        return {}, next((reason for reason in _CONTENT_REASONS if reason in issues), "insufficient_recording_evidence")
    raw = _object(receipt.get("raw"))
    words = raw.get("words")
    if not valid_native_timing(words, attempt["duration_seconds"]):
        return {}, "insufficient_recording_evidence"
    expected = TOKEN.findall(text, attempt["start_offset"], attempt["end_offset"])
    if (len(words) != len(expected) or any(not isinstance(word.get("text"), str)
            or normalize_token(word["text"]) != normalize_token(token) for word, token in zip(words, expected))):
        return {}, "insufficient_recording_evidence"
    try:
        count, _, _, supported = _phone_evidence(raw, attempt["duration_seconds"])
    except (TypeError, AttributeError, OverflowError):
        return {}, "insufficient_recording_evidence"
    if len(supported) != len(expected) or sum(item["phones"] for item in supported) < max(8, .60 * count):
        return {}, "insufficient_phone_evidence"
    score = _object(scoring.get("scores")).get("pronunciation_accuracy")
    low, high = _SHORT_ACCURACY_SUPPORT
    native = _object(raw.get("scores")).get("accuracy")
    if not _score(score) or not _score(native) or native * 100 != score:
        return {}, "insufficient_recording_evidence"
    if not low <= score <= high:
        return {}, "outside_feature_range"
    intercept, slope = _SHORT_ACCURACY_AFFINE
    return {"pronunciation_accuracy": intercept + slope * score}, None


def _article(result, receipt, text):
    article = _object(receipt.get("article"))
    covered, target = article.get("covered_words"), article.get("target_words")
    windows, planned = article.get("scored_windows"), article.get("target_windows")
    candidates = article.get("reference_candidates")
    if (receipt.get("policy") != POLICY or type(covered) is not int or type(target) is not int
            or not 0 <= covered <= target or not target or target != len(TOKEN.findall(text))):
        return {}, "article_reanalysis_required"
    if (article.get("scope") != "article_experiment" or type(windows) is not int or type(planned) is not int or not 0 <= windows <= planned
            or not isinstance(candidates, dict) or article.get("coverage_ratio") != covered / target):
        return {}, "article_reanalysis_required"
    result["coverage"] = {"covered_words": covered, "target_words": target}
    if windows < _ARTICLE_MIN_WINDOWS or covered / target < _ARTICLE_MIN_COVERAGE:
        return {}, "insufficient_article_coverage"
    score = candidates.get("pronunciation_accuracy")
    return ({"pronunciation_accuracy": score}, None) if _score(score) else ({}, "insufficient_recording_evidence")


def _object(value):
    return value if isinstance(value, dict) else {}


def public_assessment(attempt: dict, text: str, receipt: dict | None) -> dict:
    """Return only approved preview fields. Formal Pronunciada scores have no published policy."""
    is_short = attempt.get("scope") == "sentence"
    result = {"status": "unavailable", "scope": "short_sentence" if is_short else "article",
              "dimensions": {axis: {"tier": "unavailable"} for axis in _AXES}}
    if receipt is None:
        return result | {"reason": "no_receipt"}
    if (attempt.get("scope") not in ("sentence", "article") or not isinstance(receipt, dict)
            or receipt.get("model") != IDENTITY or receipt.get("mode") != "shadow"
            or receipt.get("policy") not in _RECEIPT_POLICIES
            or any(not attempt.get(key) or attempt[key] != receipt.get(key)
                   for key in ("attempt_id", "article_id", "version_id", "scope"))
            or attempt.get("first_attempt_id") != receipt.get("first_attempt_id")
            or attempt.get("created_at") != receipt.get("created_at")):
        return result | {"reason": "receipt_mismatch"}
    if receipt.get("status") == "queued":
        return result | {"status": "pending"}
    if receipt.get("status") != "complete" and not (not is_short and receipt.get("status") == "skipped"
                                                    and _object(receipt.get("article")).get("covered_words") == 0):
        return result | {"reason": "analysis_unavailable"}
    if receipt.get("policy") == POLICY and not verify_receipt(receipt, text, attempt):
        return result | {"reason": "receipt_mismatch"}
    # The recording stays an article for history and retry links. Only a verified
    # whole take of one complete sentence can use the existing short rubric.
    if (not is_short and not attempt.get("first_attempt_id") and receipt.get("policy") == POLICY
            and receipt.get("status") == "complete" and len(receipt.get("probes", [])) == 1):
        spans = [(a, b) for kind, a, b in article_segments(text) if kind == "sentence"]
        if len(spans) == 1 and receipt["probes"][0]["probe"]["strategy"] == "whole":
            start, stop = spans[0]
            attempt = attempt | {"start_offset": start, "end_offset": stop}
            is_short = True
            result.update(scope="short_sentence", origin="single_sentence_article")
    scores, reason = _short(attempt, text, receipt) if is_short else _article(result, receipt, text)
    if reason:
        return result | {"reason": reason}
    result["status"] = "ready"
    result["method"] = "short_accuracy_affine_v1" if is_short else "covered_article_words_native_v2"
    for key, score in scores.items():
        result["dimensions"][key] = {"tier": "reference", "score": score}
    return result
