"""Measure pauses on the same PCM timeline used by recording playback."""

from itertools import pairwise

from .asr import RATE, Word, read_pcm_samples


_MIN_GAP_MS = 350
_CONTEXT_FRAMES = RATE * 350 // 1_000
_MIN_GAP_FRAMES = RATE * _MIN_GAP_MS // 1_000
_MAX_ANCHOR_DISTANCE = 0.60
_ANCHOR_AUDIO_FRAMES = RATE * 120 // 1_000

Anchor = tuple[int | None, int | None, Word]


def _sentence_boundary(left, right, anchors):
    left_start, left_end = (frame / RATE for frame in left)
    right_start, right_end = (frame / RATE for frame in right)
    before = max(
        (anchor for anchor in anchors if anchor[2].start < left_end and left_start < anchor[2].end <= right_start
         and anchor[2].end >= left_end - _MAX_ANCHOR_DISTANCE),
        key=lambda anchor: anchor[2].end, default=None,
    )
    after = min(
        (anchor for anchor in anchors if left_end <= anchor[2].start < right_end and anchor[2].end > right_start
         and anchor[2].start <= right_start + _MAX_ANCHOR_DISTANCE),
        key=lambda anchor: anchor[2].start, default=None,
    )
    if (before and after and before[0] is not None and after[0] is not None
            and before[0] < after[0] and before[2].end <= after[2].start):
        if before[1] == after[1]:
            return "within_sentence", before, after
        if before[0] + 1 == after[0]:
            return "between_sentences", before, after
    return "unclassified", None, None


def summarize_pauses(speech: list[tuple[int, int]], frames: int,
                     anchors: list[Anchor], attempt_url: str) -> dict:
    timed = [anchor for anchor in anchors if anchor[2].has_interval(frames / RATE)]
    pauses = []
    for left, right in pairwise(speech):
        start, end = left[1], right[0]
        if end - start < _MIN_GAP_FRAMES:
            continue
        kind, before, after = _sentence_boundary(left, right, timed)
        first = max(0, start - _CONTEXT_FRAMES)
        last = min(frames, end + _CONTEXT_FRAMES)
        if before and after:
            # Keep the nearby word endings and beginnings audible when their estimated times sit outside the default padding.
            first = min(first, max(round(before[2].start * RATE), round(before[2].end * RATE) - _ANCHOR_AUDIO_FRAMES))
            last = max(last, min(round(after[2].end * RATE), round(after[2].start * RATE) + _ANCHOR_AUDIO_FRAMES))
        pause_id = len(pauses) + 1
        pauses.append({
            "id": pause_id, "kind": kind, "start_seconds": start / RATE, "end_seconds": end / RATE,
            "duration_seconds": (end - start) / RATE, "left_sentence_id": before[1] if before else None,
            "right_sentence_id": after[1] if after else None,
            "context": {"start_seconds": first / RATE, "end_seconds": last / RATE,
                        "start_sample": first, "end_sample": last},
            "audio_url": f"{attempt_url}/pauses/{pause_id}/audio",
        })
    return {"status": "measured" if speech else "no_reliable_speech", "basis": "silero_vad_v6",
            "minimum_seconds": _MIN_GAP_MS / 1_000,
            "speech_seconds": sum(end - start for start, end in speech) / RATE, "pauses": pauses}


def analyze_pauses(wav, anchors: list[Anchor], attempt_url: str) -> dict:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    samples = read_pcm_samples(wav)
    options = VadOptions(threshold=0.50, neg_threshold=0.35, min_speech_duration_ms=120,
                         min_silence_duration_ms=_MIN_GAP_MS, speech_pad_ms=0)
    detected = get_speech_timestamps(samples, options, sampling_rate=RATE)
    speech = [(item["start"], item["end"]) for item in detected]
    return summarize_pauses(speech, len(samples), anchors, attempt_url)
