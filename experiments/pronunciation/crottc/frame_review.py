"""Separate optional review ranking from the subsequent audit against human labels."""

from collections import Counter

from server.pronunciation import _edit_paths
from .annotations import INVERSE, text_targets
from .frame_decode import competition
from ..pronunciada_eval import _IPA, _phone_key, _word_key, unique_matches
from ..pronunciada_holdout import THRESHOLD


def shared_runs(expected, native_phones, matched, peaks):
    """One acoustic run could belong to either of two identical text phones.

    Two aligned Pronunciada targets do not prove there were two realizations.
    Withhold the pair rather than duplicating a peak or diagnosing a deletion.
    """
    if not any(x == y for x, y in zip(expected, expected[1:])):
        return set()
    _, choices = _edit_paths([p["phone"] for p in peaks], expected)
    blocked = set()
    for i, phone in enumerate(expected[:-1]):
        if (phone != expected[i + 1] or i not in matched
                or matched.get(i + 1) != matched[i] + 1):
            continue
        left, right = choices[i:i+2]
        if None not in left or None not in right:
            continue
        first, second = (native_phones[matched[j]][1] for j in (i, i + 1))
        a, b = first.get("start"), first.get("end")
        c, d = second.get("start"), second.get("end")
        if None in (a, b, c, d) or not 0 <= a < b <= c < d:
            continue
        for j, label in (left & right) - {None}:
            if label == phone and peaks[j]["start"] < b and peaks[j]["end"] > c:
                blocked.add((i, i + 1))
    return blocked


def screen(native, dictionary, peaks, probabilities, phones):
    """Rank at most one unflagged phone per clip. No manual labels or manual times."""
    expected, locations = text_targets(native["text"], dictionary)
    words = native["words"]
    native_phones = [(w["text"], p) for w in words for p in w["phones"]]
    engine = [INVERSE.get(_phone_key(p.get("ipa")), "?") for _, p in native_phones]
    native_map = unique_matches(expected, engine)
    peak_map = unique_matches(expected, [p["phone"] for p in peaks])
    shared = shared_runs(expected, native_phones, native_map, peaks)
    blocked = {pos for pair in shared for pos in pair}
    candidates = []
    for i in sorted((native_map.keys() & peak_map.keys()) - blocked):
        word, evidence = native_phones[native_map[i]]
        location = locations[i]
        if location["variants"] != 1 or _word_key(word) != _word_key(location["word"]):
            continue
        score = evidence.get("score")
        left, right = evidence.get("start"), evidence.get("end")
        peak = peaks[peak_map[i]]
        if (score is None or not THRESHOLD < score <= 1 or left is None or right is None
                or not 0 <= left < right or max(left, peak["start"]) >= min(right, peak["end"])):
            continue
        other = competition(peak, probabilities, phones)
        if other:
            candidates.append(dict(text_index=i, location=location, target=expected[i],
                                   ipa=_IPA[expected[i]], frame=peak, status="review_only", **other))
    return max(candidates, key=lambda c: c["relative_mass"], default=None), shared


def distinction(p):
    if p["tag"] == "d":
        return "deletion"
    if p["actual"] not in _IPA or p["target"] not in _IPA:
        return "outside"
    if p["tag"] == "s" and p["target"] == p["actual"]:
        return "collapsed"
    return "in_inventory"


def audit(old, direct, smooth, review, projection, shared=()):
    """Decompose misses using the same paired positions, never just the successes."""
    counts = Counter()
    misses = Counter()
    selected = review["text_index"] if review else None
    if review:
        counts["ranked"] += 1
    gold = {j: direct["details"][i] for i, j in projection.items()}
    for i, j in shared:
        counts["shared_runs"] += 1
        if i in gold and j in gold:
            counts["shared_mapped"] += 1
            counts["both_correct"] += int(gold[i]["tag"] == gold[j]["tag"] == "correct")
    for a, b, c in zip(old["details"], direct["details"], smooth["details"], strict=True):
        if not (a["comparable"] and b["comparable"] and c["comparable"]):
            continue
        positive = b["tag"] in {"s", "d"}
        quiet = not (b["baseline"] or b["predicted"])
        if not b["baseline"]:
            if positive:
                counts["old_miss"] += int(not a["predicted"])
                counts["recovered"] += int(not a["predicted"] and b["predicted"])
                counts["lost"] += int(a["predicted"] and not b["predicted"])
                counts["new_miss"] += int(quiet)
                counts["smooth_miss"] += int(not c["predicted"])
                if quiet:
                    counts[distinction(b)] += 1
                    misses[b["raw_target"], b["raw_actual"]] += 1
            else:
                counts["extra_fp"] += int(not a["predicted"] and b["predicted"])
                counts["removed_fp"] += int(a["predicted"] and not b["predicted"])
        if selected is not None and projection.get(b["index"]) == selected:
            counts["paired_ranked"] += 1
            if not quiet:
                counts["already_flagged"] += 1
            elif positive:
                counts["hit"] += 1
                counts["exact"] += int(distinction(b) == "in_inventory"
                                       and b["actual"] == review["alternate"])
            else:
                counts["false"] += 1
    return counts, misses
