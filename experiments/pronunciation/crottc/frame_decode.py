"""Replay a pinned CROTTC-IF projection. No labels, prompts or scores enter decoding."""

from base64 import b64decode
from itertools import groupby
from math import log

import numpy as np

from .worker import extract_peaks, MAX_SAMPLES
from ..pronunciada_eval import _IPA

SEPARATORS = (0, 9, 42, 43)
GEOMETRY = dict(conv_kernel=[10, 3, 3, 3, 3, 2, 2], conv_stride=[5, 2, 2, 2, 2, 2, 2])


def inventory(labels):
    phones = [s.upper() for s in labels]
    if (len(set(phones)) != 44 or len(phones) != 44 or phones[37] != "ERR"
            or [phones[i] for i in SEPARATORS] != ["<BLANK>", "SIL", "<BOS>", "<EOS>"]
            or not set(_IPA).issubset(phones)):
        raise ValueError("Unexpected CROTTC-IF vocabulary")
    return phones


def smooth(logits):
    """Maximize acoustic log likelihood with a fixed log(2) transition cost.

    The best predecessor is the same phone or the previous global maximum.
    Pin separators to the acoustic argmax so even identical phones on either
    side remain distinct. Never invent a new silence or control token.
    """
    raw = logits.argmax(axis=1)
    scores = logits.astype(np.float64, copy=True)
    scores[:, SEPARATORS] = -np.inf
    for t in np.flatnonzero(np.isin(raw, SEPARATORS)):
        scores[t] = -np.inf
        scores[t, raw[t]] = 0
    previous = np.empty_like(scores, dtype=np.int32)
    indices = np.arange(scores.shape[1])
    for t in range(1, len(scores)):
        before = scores[t - 1]
        best = before.argmax()
        switch = before[best] - log(2)
        previous[t] = np.where(before >= switch, indices, best)
        scores[t] += np.maximum(before, switch)
    path = np.empty(len(raw), dtype=np.int32)
    path[-1] = scores[-1].argmax()
    for t in range(len(path) - 1, 0, -1):
        path[t - 1] = previous[t, path[t]]
    return path


def collapse(path, labels):
    return [labels[i].upper() for i, _ in groupby(path) if i not in SEPARATORS]


def replay(row, samples, labels):
    """Check direct peaks against raw logits. Smoothed paths have no measured timing."""
    count = 1 + (samples - 400) // 320
    if not 400 <= samples <= MAX_SAMPLES or row["frames"] != [1, count, 44]:
        raise ValueError("Invalid projection shape")
    logits = np.frombuffer(b64decode(row["logits_f32"], validate=True), dtype="<f4").reshape(count, 44)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite frame")
    prob = np.exp(logits.astype(np.float64) - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    path = logits.argmax(axis=1)
    peaks = extract_peaks(path.tolist(), prob.max(axis=1).tolist(), labels, samples, GEOMETRY)
    if not peaks or len(peaks) != len(row["peaks"]):
        raise ValueError("Missing or shifted peaks")
    for a, b in zip(peaks, row["peaks"], strict=True):
        if (any(a[k] != b[k] for k in ("phone", "start", "end"))
                or not np.isclose(a["peak"], b["peak"], atol=1e-6, rtol=0)):
            raise ValueError("Frame mismatch")
    greedy = dict(sequence=" ".join(collapse(path, labels)), peaks=peaks, tokens=path.tolist())
    secondary = dict(sequence=" ".join(collapse(smooth(logits), labels)), peaks=[])
    return greedy, secondary, prob


def competition(peak, probabilities, phones):
    """Relative mass of the strongest other phone on a single observed run."""
    start = round(peak["start"] * 50)
    stop = round((peak["end"] - .025) * 50) + 1
    target = phones.index(peak["phone"])
    if not 0 <= start < stop <= len(probabilities):
        raise ValueError("Invalid frame interval")
    mass = probabilities[start:stop].sum(axis=0)
    support = mass[target]
    mass[[*SEPARATORS, 37, target]] = 0
    alt = mass.argmax()
    if not 0 < mass[alt] < support:
        return None
    return dict(alternate=phones[alt], relative_mass=float(mass[alt] / support))
