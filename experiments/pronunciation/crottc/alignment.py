"""Unit-cost diagnostic alignment for the offline comparison only."""

from collections import Counter

from server.pronunciation import _edit_paths
from ..pronunciada_eval import _IPA, unique_matches
from ..pronunciada_holdout import THRESHOLD


def align(reference, hypothesis):
    """Trace from the end. Keep insertions at gaps, not on neighboring targets."""
    costs = [list(range(len(hypothesis) + 1))]
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(costs[-1][j-1] + (a != b), costs[-1][j] + 1, row[-1] + 1))
        costs.append(row)
    i, j = len(reference), len(hypothesis)
    index, inserted, edits = [None] * i, Counter(), Counter(s=0, d=0, a=0)
    while i or j:
        if i and j and costs[i][j] == costs[i-1][j-1] + (reference[i-1] != hypothesis[j-1]):
            i, j = i-1, j-1
            index[i] = j
            edits["s"] += int(reference[i] != hypothesis[j])
        elif i and costs[i][j] == costs[i-1][j] + 1:
            i -= 1
            edits["d"] += 1
        else:
            j -= 1
            inserted[i, hypothesis[j]] += 1
            edits["a"] += 1
    return index, inserted, edits


def evaluate_case(case, result):
    targets, heard, additions = [], [], Counter()
    for p in case["gold"]:
        if p["target"]:
            targets.append(p)
        elif p["actual"]:
            additions[len(targets), p["actual"]] += 1
        if p["actual"]:
            # Keep out-of-inventory human phones distinct, even from the model's generic err.
            heard.append(p["actual"] if p["actual"] in _IPA else "unknown:" + p["actual"])
    reference = [p["target"] for p in targets]
    output = [p.upper() for p in result.get("sequence", "").split()
              if p.lower() not in {"sil", "<blank>", "<bos>", "<eos>"}]
    failed = bool(result.get("failed") or not output)
    _, _, per = align(heard, output)
    idx, added, _ = align(reference, output)
    _, choices = _edit_paths(output, reference)
    text_idx, _, _ = align(case["expected"], output)
    _, text_choices = _edit_paths(output, case["expected"])
    peaks = result.get("peaks") or []
    matches = unique_matches(output, [p["phone"] for p in peaks])
    details = []
    for i, p in enumerate(targets):
        j = idx[i]
        actual = output[j] if j is not None else None
        tag = "d" if j is None else "s" if actual != reference[i] else "correct"
        scoring = p.get("score")
        baseline = scoring <= THRESHOLD if scoring is not None else None
        pos = case["projection"].get(i)
        projected = None
        if pos is not None and not failed:
            k = text_idx[pos]
            projected = k is None or output[k] != case["expected"][pos]
        stable = len(choices[i]) == 1 and not failed
        frame = peaks[matches[j]] if stable and j in matches and actual in _IPA else None
        predicted = None if failed else tag != "correct"
        comparable = baseline is not None and predicted is not None
        text_stable = (pos is not None and stable and len(text_choices[pos]) == 1
                       and text_idx[pos] == j and p["location"]["variants"] == 1)
        # Agreement is an audit slice, never a published diagnosis.
        row = dict(p, predicted=predicted, recognized=actual, index=i, baseline=baseline,
                   target_ipa=_IPA.get(reference[i]), recognized_ipa=_IPA.get(actual),
                   predicted_tag=None if failed else tag, projected=projected, comparable=comparable,
                   stable=stable, frame=frame, agreement=comparable and baseline == predicted,
                   text_stable=text_stable)
        details.append(row)
    hit = sum(n for (_, phone), n in (additions & added).items() if phone in _IPA)
    repeated_pairs = sum(output[i:i+2] == output[i+2:i+4] for i in range(len(output)-3))

    def gap(counts):
        return Counter(g for (g, phone), count in counts.items() for _ in range(count))

    return dict(id=case["id"], group=case["group"], speaker=case["speaker"], language=case["language"],
                failed=failed, target_count=len(targets), actual_count=len(heard),
                unknown=sum(p not in _IPA for p in heard), edits=None if failed else per, details=details,
                output_count=len(output), unknown_output=sum(p not in _IPA for p in output),
                repeated_pairs=repeated_pairs,
                added=dict(actual=sum(additions.values()), predicted=sum(added.values()), exact=hit,
                           at_gap=sum((gap(additions) & gap(added)).values())))
