"""Construct technical controls from existing audio and probe the loopback reading API."""

import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from server.asr import RATE, TOKEN, normalize_token
from .pronunciada_cases import PROMPT, _RUNS, _read, _write


LOCAL = Path("local")
REPORTS = Path("reports/pronunciada")
CORPUS = LOCAL / REPORTS / "robustness-input" / "manifest.json"
WRONG_PROMPT = "Green apples grow beside a wooden fence. Fresh rain covers every leaf."
PAUSE_SECONDS = 2.5
PUBLIC_CONTROL_ID = "013090179"


def _frames(words, sample_count):
    reference = [normalize_token(match.group()) for match in TOKEN.finditer(PROMPT)]
    observed = [normalize_token(word["text"]) for word in words]
    if observed != reference:
        raise ValueError("Source word boundaries must match the original R01 transcript")
    frames = []
    previous = 0
    for word in words:
        start, stop = word["start"], word["end"]
        if not all(isinstance(value, (int, float)) and isfinite(value) for value in (start, stop)):
            raise ValueError("Source word boundaries must be finite numbers")
        first, last = round(start * RATE), round(stop * RATE)
        if not previous <= first < last <= sample_count:
            raise ValueError("Source word boundaries must be ordered and within the recording")
        frames.append((first, last))
        previous = last
    return frames


def _seconds(first, last):
    return [round(first / RATE, 6), round(last / RATE, 6)]


def _with_gain(samples, settings):
    return np.clip(np.rint(samples * settings), -32768, 32767).astype("<i2").tobytes()


def _mix_noise(samples, region, snr_db, seed):
    signal = samples.astype(np.float64)
    noise = np.random.default_rng(seed).standard_normal(len(signal))
    first, last = region
    level = np.sqrt(np.mean(signal[first:last] ** 2))
    scale = level / np.sqrt(np.mean(noise[first:last] ** 2)) / 10 ** (snr_db / 20)
    return _with_gain(signal + noise * scale, 1)


def build_cases(pcm, words, directory, *, positive=None):
    """Build a clean control and edited controls without assigning human grades."""
    samples = np.frombuffer(pcm, dtype="<i2")
    frames = _frames(words, len(samples))
    tokens = list(TOKEN.finditer(PROMPT))
    directory.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(key, data, *, reference=PROMPT, media_type="audio/wav", source="constructed_from_existing_human", **expected):
        path = directory / f"{key}.wav"
        if path.exists():
            raise FileExistsError(path)
        if media_type == "audio/wav":
            _write(path, data)
            duration = round(len(data) / (2 * RATE), 6)
        else:
            path.write_bytes(data)
            duration = None
        rows.append({"id": key, "wav": path.name, "reference": reference, "seconds": duration,
                     "media_type": media_type, "sha256": sha256(path.read_bytes()).hexdigest(),
                     "source": source, "expected": expected})

    def audio(first, last):
        return pcm[2 * first:2 * last]

    def boundary(position):
        return (frames[position - 1][1] + frames[position][0]) // 2

    def edit_key(index):
        return {"text": tokens[index].group(), "reference_offsets": list(tokens[index].span()),
                "source_region_seconds": _seconds(*frames[index])}

    notice = next(i for i, token in enumerate(tokens) if token.group() == "notice")
    first, last = frames[notice]
    before, after = boundary(notice), boundary(notice + 1)
    pause_frames = round(.14 * RATE)
    join_silence = bytes(pause_frames * 2)
    clip = audio(first, last)
    donor_index = next(i for i, token in enumerate(tokens) if token.group() == "class")
    donor = audio(*frames[donor_index])
    stop = len(samples)
    delete = {"event": "suspected_omission", **edit_key(notice)}
    content_issues = ["content_difference_detected", "missing_reference_content", "insufficient_reference_alignment"]
    unusable = ["recording_too_short", "no_reliable_speech", "native_audio_retry", "low_recording_level",
                "insufficient_reference_alignment", "insufficient_phone_evidence", "reference_mismatch",
                "missing_reference_content", "content_difference_detected"]

    add("intact", pcm, source="existing_human", action="withhold",
        reasons=["content_difference_detected", "insufficient_reference_alignment"],
        note="Known ASR false rejection of a genuine unedited reading")
    add("omit_word", audio(0, before) + audio(after, stop), **delete, output_region_seconds=_seconds(before, before),
        action="localize")
    repeated = last - first
    add("repeat_word", audio(0, last) + join_silence + clip + audio(last, stop),
        event="suspected_repetition", spoken="notice notice", **edit_key(notice),
        output_region_seconds=_seconds(first, last + pause_frames + repeated), action="localize")
    insert = join_silence + donor + join_silence
    add("insert_word", audio(0, before) + insert + audio(before, stop), **(edit_key(notice) | {
        "event": "suspected_addition", "spoken": "class", "reference_offsets": [tokens[notice].start()] * 2,
        "donor_region_seconds": _seconds(*frames[donor_index]),
        "output_region_seconds": _seconds(before + pause_frames, before + pause_frames + len(donor) // 2),
        "action": "localize"}))
    add("replace_word", audio(0, before) + join_silence + donor + join_silence + audio(after, stop),
        event="suspected_substitution", spoken="class", **edit_key(notice),
        donor_region_seconds=_seconds(*frames[donor_index]),
        output_region_seconds=_seconds(before + pause_frames, before + pause_frames + len(donor) // 2),
        action="localize")
    add("wrong_reference", pcm, reference=WRONG_PROMPT, action="withhold",
        reasons=["reference_mismatch", "missing_reference_content", "insufficient_reference_alignment"])

    split = boundary(donor_index + 1)
    add("skip_sentence", audio(0, split), action="withhold", reasons=content_issues + ["reference_mismatch"],
        missing_reference_offsets=[tokens[donor_index + 1].start(), len(PROMPT)],
        source_region_seconds=_seconds(split, stop))
    add("partial_content", audio(split, after), action="withhold", reasons=content_issues + ["reference_mismatch"],
        source_region_seconds=_seconds(split, after), missing_reference_offsets=[[0, tokens[donor_index + 1].start()],
                                                                                [tokens[notice].end(), len(PROMPT)]])
    pause = round(PAUSE_SECONDS * RATE)
    add("extended_pause", audio(0, split) + bytes(pause * 2) + audio(split, stop), action="pause",
        output_region_seconds=_seconds(split, split + pause), added_seconds=PAUSE_SECONDS)
    add("background_noise", _mix_noise(samples, (frames[0][0], frames[-1][1]), -5, 982), action="withhold",
        reasons=["background_noise", "native_audio_retry", "no_reliable_speech"], target_snr_db=-5, noise_seed=982)
    add("silence", bytes(len(pcm)), action="silence",
        reasons=["no_reliable_speech", "native_audio_retry", "low_recording_level"])
    add("low_volume", _with_gain(samples, 10 ** (-48 / 20)), action="withhold", reasons=unusable, gain_db=-48)
    end = sum(frames[2]) // 2
    add("truncated", audio(0, end), action="withhold", reasons=unusable, source_region_seconds=_seconds(0, end))
    short = min(stop, frames[0][0] + round(RATE * .28))
    add("very_short", audio(frames[0][0], short), action="withhold", reasons=["recording_too_short"],
        source_region_seconds=_seconds(frames[0][0], short))
    add("invalid_format", b"This is not a WAV container.\r\n", media_type="application/octet-stream", action="reject_format")
    if positive:
        public_pcm, reference, partition = positive
        add("public_positive", public_pcm, reference=reference, source="public_human_functional_control",
            action="eligible", corpus_id=PUBLIC_CONTROL_ID, corpus_split=partition)
    return rows


def _service(value):
    service = urlsplit(value)
    if (service.scheme != "http" or service.hostname not in {"127.0.0.1", "::1"}
            or service.username or service.password or service.path not in {"", "/"} or service.query or service.fragment):
        raise ValueError("Use the trusted local SpeakAI origin, for example http://127.0.0.1:8765")
    return service.hostname, service.port or 80


def _request(service, method, route, content=None, media_type=None, *, raw=False):
    connection = HTTPConnection(*service, timeout=120)
    try:
        headers = {"Content-Type": media_type} if media_type else {}
        connection.request(method, route, body=content, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        if raw:
            return response.status, payload
        try:
            return response.status, json.loads(payload)
        except ValueError:
            return response.status, {"detail": payload.decode("utf-8", errors="replace")}
    finally:
        connection.close()


def _upload(service, article, data, media_type):
    boundary = uuid4().hex
    fields = []
    for key in ("article_id", "version_id"):
        fields.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{article[key]}\r\n'.encode())
    upload = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="probe.wav"\r\n'
              f'Content-Type: {media_type}\r\n\r\n').encode()
    body = b"".join(fields) + upload + data + f"\r\n--{boundary}--\r\n".encode()
    return _request(service, "POST", "/api/attempts", body, "multipart/form-data; boundary=" + boundary)


def _private_receipt(local, attempt_id, timeout):
    path = local / REPORTS / "shadow" / (attempt_id + ".json")
    until = monotonic() + timeout
    while monotonic() < until:
        if path.is_file():
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if receipt.get("status") not in {None, "queued"}:
                return receipt
        sleep(.2)
    return {"status": "worker_timeout"}


def assess(expected, status, report, receipt):
    action = expected.get("action", "control")
    scoring = receipt.get("scoring") or {}
    issues = scoring.get("issues") or []
    findings = report.get("findings") or []
    checks = {"app_route": status == 422 if action == "reject_format" else 200 <= status < 300}
    if action == "reject_format":
        checks["no_attempt"] = not report.get("attempt_id")
        return checks, []
    if action == "silence" and status == 422:
        checks["app_route"] = True
        checks["silence_rejected"] = not report.get("attempt_id") and "没有声音" in (report.get("detail") or "")
        return checks, []
    checks["worker_completed"] = receipt.get("status") == "complete"
    checks["no_public_shadow_meta"] = not {"shadow", "pronunciada", "shadow_score"}.intersection(report)
    if action in {"withhold", "silence"}:
        checks["withheld"] = scoring.get("status") == "withheld" and not scoring.get("scores")
        checks["reason_matches"] = bool(set(issues).intersection(expected["reasons"]))
    if action == "eligible":
        checks["eligible_shadow_grades"] = scoring.get("status") == "eligible" and bool(scoring.get("scores"))
    if action == "pause":
        start, end = expected["output_region_seconds"]
        pauses = (report.get("pause_analysis") or {}).get("pauses") or []
        checks["pause_localized"] = any(min(pause["end_seconds"], end) - max(pause["start_seconds"], start) >= 2
                                        for pause in pauses)
    matched = []
    if action == "localize":
        for finding in findings:
            if (finding.get("kind") == expected["event"]
                    and [finding.get(key) for key in ("start_offset", "end_offset")] == expected["reference_offsets"]
                    and (not expected.get("spoken") or finding.get("spoken") == expected["spoken"])):
                matched.append(finding)
        start, end = expected["output_region_seconds"]
        checks["event_localized"] = bool(matched)
        checks["original_audio_window"] = any(
            finding.get("audio_url") and (context := finding.get("context"))
            and context["start_seconds"] <= end and context["end_seconds"] >= start for finding in matched)
    return checks, matched


def _run_manifest(manifest, service, local, timeout):
    rows = json.loads(manifest.read_text(encoding="utf-8"))["recordings"]
    health, _ = _request(service, "GET", "/api/health")
    if health != 200:
        raise ValueError("SpeakAI local service did not report healthy")
    output = []
    for row in rows:
        source = (manifest.parent / row["wav"]).resolve()
        if not source.is_relative_to(manifest.parent.resolve()):
            raise ValueError("Constructed control audio must be within the manifest directory")
        data = source.read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Control checksum mismatch: {row['id']}")
        article_payload = json.dumps({"title": "Pronunciada technical probe " + row["id"], "body": row["reference"]}).encode()
        article_status, article = _request(service, "POST", "/api/articles", article_payload, "application/json; charset=utf-8")
        if not 200 <= article_status < 300:
            raise ValueError(f"Sample article creation failed: {article_status} ({row['id']})")
        status, report = _upload(service, article, data, row["media_type"])
        key = report.get("attempt_id")
        receipt = _private_receipt(local, key, timeout) if key else {}
        checks, found = assess(row["expected"], status, report, receipt)
        if checks.get("original_audio_window"):
            replays = [_request(service, "GET", finding["audio_url"], raw=True)
                       for finding in found if finding.get("audio_url")]
            checks["original_audio_endpoint"] = any(status == 200 and clip[:4] == b"RIFF"
                                                     and clip[8:12] == b"WAVE" and len(clip) > 44
                                                     for status, clip in replays)
        audit = {"id": row["id"], "http": status, "attempt_id": key, "checks": checks,
                 "shadow_status": receipt.get("status"), "scoring": receipt.get("scoring"),
                 "events": found, "observed_findings": report.get("findings", []),
                 "transcript": report.get("transcript"), "pause_analysis": report.get("pause_analysis"),
                 "detail": report.get("detail")}
        output.append(audit)
        print(f"{row['id']}: {status} {receipt.get('status', '')} {checks}", flush=True)
    return output


def _save_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, ensure_ascii=False, allow_nan=False)
        target.write("\n")


def _positive(manifest):
    records = json.loads(manifest.read_text(encoding="utf-8"))["recordings"]
    row = next((item for item in records if item["id"] == PUBLIC_CONTROL_ID), None)
    if row is None:
        raise ValueError(f"Missing official functional control {PUBLIC_CONTROL_ID}")
    path = (manifest.parent / row["wav"]).resolve()
    if not path.is_relative_to(manifest.parent.resolve()):
        raise ValueError("The public functional control WAV must be within the official manifest directory")
    return _read(path), row["reference"], row["split"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    make = modes.add_parser("build", help="derive labeled technical fixtures and keep the original audio unchanged")
    make.add_argument("--source", type=Path, default=LOCAL / "audio/asr/runs" / _RUNS["R01"])
    make.add_argument("--word-times", type=Path, default=LOCAL / REPORTS / "extended-fp16.jsonl")
    make.add_argument("--manifest", type=Path, default=CORPUS)
    make.add_argument("--positive-manifest", type=Path,
                      help="official SpeechOcean762 manifest for a known clean functional control")
    run = modes.add_parser("run", help="send fixtures to an isolated loopback app with shadow scoring enabled")
    run.add_argument("--manifest", type=Path, default=CORPUS)
    run.add_argument("--service", type=_service, required=True)
    run.add_argument("--local-dir", type=Path, required=True, help="same isolated data root used by the running application")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--timeout", type=float, default=40)
    args = parser.parse_args(argv)
    if args.command == "build":
        if args.manifest.exists():
            raise FileExistsError(args.manifest)
        with args.word_times.open(encoding="utf-8") as source:
            row = next((item for item in map(json.loads, source) if item["id"] == "R01"), None)
        if row is None or row["native"]["text"] != PROMPT:
            raise ValueError("R01 native word times for the known prompt are required")
        result = build_cases(_read(args.source), row["native"]["words"], args.manifest.parent,
                             positive=_positive(args.positive_manifest) if args.positive_manifest else None)
        _save_json(args.manifest, {"schema_version": 1, "purpose": "robustness_without_human_grades", "source_id": "R01",
                                  "timing_basis": "pronunciada_fp16_r01_word_intervals", "recordings": result})
        print(f"Saved {len(result)} cases to {args.manifest}")
        return 0
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = _run_manifest(args.manifest, args.service, args.local_dir, args.timeout)
    _save_json(args.output, {"schema_version": 1, "kind": "reading_api_robustness", "cases": rows})
    print(f"Saved observed results to {args.output}")
    return int(not all(all(row["checks"].values()) for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
