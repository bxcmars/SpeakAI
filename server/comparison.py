"""Read-only comparison of saved whole-article reports on a common basis."""

from math import isfinite
import re


def _sha256(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", value))


def _recorded_model(report: dict) -> dict | None:
    model = report.get("asr")
    if not isinstance(model, dict) or not _sha256(model.get("weights_sha256")):
        return None
    for name in ("engine", "version", "model", "device", "language", "word_timing"):
        if not isinstance(model.get(name), str) or not model[name]:
            return None
    if model["engine"] == "parakeet":
        if (model.get("decoding") != "greedy_search" or model.get("compute_type") != "int8"
                or type(model.get("threads")) is not int or model["threads"] < 1):
            return None
        return model
    if any(type(model.get(name)) is not int or model[name] < 1 for name in ("beam_size", "threads")):
        return None
    if model["engine"] == "faster-whisper":
        assets = model.get("assets_sha256")
        if (not model.get("compute_type") or not model.get("ctranslate2") or not isinstance(assets, dict)
                or assets.get("model.bin") != model["weights_sha256"]
                or not {"config.json", "tokenizer.json"} <= assets.keys()
                or not {"vocabulary.txt", "vocabulary.json"} & assets.keys()
                or not all(_sha256(digest) for digest in assets.values())):
            return None
    elif model["engine"] == "whisper.cpp":
        runtime = model.get("runtime_sha256")
        if not _sha256(model.get("cli_sha256")) or not isinstance(runtime, dict) or not all(
                _sha256(digest) for digest in runtime.values()):
            return None
    else:
        return None
    return model


def _incompatible(baseline: dict, candidate: dict) -> str | None:
    if any(reading.get("scope") != "article" or reading.get("mode") != "independent"
           for reading in (baseline, candidate)):
        return "scope"
    if baseline.get("version_id") is None or baseline["version_id"] != candidate.get("version_id"):
        return "version"
    if baseline.get("assessment_version") is None or baseline["assessment_version"] != candidate.get("assessment_version"):
        return "assessment"
    original, newer = _recorded_model(baseline), _recorded_model(candidate)
    if original is None or newer is None:
        return "model_unknown"
    if original != newer:
        return "model"
    return None


def _omissions(report: dict) -> dict | None:
    findings = report.get("findings")
    if not isinstance(findings, list):
        return None
    return {(item["start_offset"], item["end_offset"], item["word_id"]): item
            for item in findings if item["kind"] == "suspected_omission"}


def _word_excerpts(report: dict) -> dict:
    return {(item["start_offset"], item["end_offset"], item["word_id"]): item["audio_url"]
            for item in report.get("word_timings") or [] if item.get("audio_url")}


def _metrics(report: dict, omissions: dict | None) -> dict:
    seconds = report.get("duration_seconds")
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 1 / 16_000:
        seconds = None
    words = report.get("recognized_words")
    count = len(words) if isinstance(words, list) else None
    return {
        "duration_seconds": seconds, "recognized_words": count,
        "recognized_wpm": round(count * 60 / seconds, 1) if seconds is not None and count is not None else None,
        "omission_count": len(omissions) if omissions is not None else None,
        "audio_url": report.get("audio_url"),
    }


def compare_readings(baseline: dict, candidate: dict) -> dict:
    reason = _incompatible(baseline, candidate)
    if reason:
        return {"comparable": False, "reason": reason}

    first = _omissions(baseline)
    second = _omissions(candidate)
    differences = None
    if first is not None and second is not None:
        first_excerpts, second_excerpts = _word_excerpts(baseline), _word_excerpts(candidate)
        differences = []
        for position in sorted(first.keys() | second.keys()):
            original, newer = first.get(position), second.get(position)
            status = "both" if original and newer else "baseline_only" if original else "candidate_only"
            differences.append({
                "expected": (original or newer)["expected"], "status": status,
                "start_offset": position[0], "end_offset": position[1], "word_id": position[2],
                "baseline_audio_url": original.get("audio_url") if original else first_excerpts.get(position),
                "candidate_audio_url": newer.get("audio_url") if newer else second_excerpts.get(position),
            })
    return {"comparable": True, "baseline": _metrics(baseline, first), "candidate": _metrics(candidate, second),
            "omissions": differences}
