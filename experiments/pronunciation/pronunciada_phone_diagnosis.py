"""Audit cached phone evidence and test frozen exploratory thresholds by speaker."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from .fetch_l2arctic_pilot import ROOT, SPEAKERS
from .pronunciada_eval import RELEASE, WEIGHTS, _IPA, _hash, _phone_key, _score, _word_key, unique_matches
from .pronunciada_l2arctic import human_phones


REPORTS = Path('local/reports/pronunciada')
PROTOCOL = 'SpeakAI-PR24-phone-diagnosis-v1'
FIELDS = ('probability', 'model_score')


def speaker_split():
    ordered = sorted(SPEAKERS, key=lambda speaker: sha256(f'{PROTOCOL}:{speaker}'.encode()).hexdigest())
    return {'development': ordered[:3], 'held_out': ordered[3:]}


def read_rows(path, split, speakers=None):
    with path.open(encoding='utf-8-sig') as source:
        rows = [row for line in source if line.strip() and (row := json.loads(line))['split'] == split
                and (speakers is None or row['speaker'] in speakers)]
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError(f'Expected nonempty, unique recordings in {path} for split {split}')
    if speakers is not None and set(speakers) != {row['speaker'] for row in rows}:
        raise ValueError(f'Missing speakers in {path} for split {split}')
    return rows


def classified_pairs(rows, field):
    for row in rows:
        for phone in row['phones']:
            if type(phone.get('error')) is not bool or row.get('reason'):
                continue
            key = 'prediction' if field == 'model_score' and 'model_score' not in phone else field
            scale = 100 if key == 'prediction' else 1
            value = phone.get(key)
            if field == 'predicted_error':
                if type(value) is bool:
                    yield phone['error'], value
            elif (value := _score(value, scale)) is not None:
                yield phone['error'], value / scale


def metrics(actual_and_flags):
    counts = dict.fromkeys(('tp', 'fp', 'fn', 'tn'), 0)
    for actual, flag in actual_and_flags:
        counts[('tp' if actual else 'fp') if flag else ('fn' if actual else 'tn')] += 1
    tp, fp, fn, tn = counts.values()
    return {'counts': counts, 'evaluated': tp + fp + fn + tn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def threshold_metrics(pairs, threshold):
    return metrics((error, value <= threshold) for error, value in pairs)


def fit_threshold(pairs):
    labels, values = zip(*pairs, strict=True)
    if set(labels) != {False, True}:
        raise ValueError('Threshold selection needs at least one positive and negative development label')
    precision, recall, cuts = precision_recall_curve(labels, [-x for x in values], drop_intermediate=False)
    # precision_recall_curve gives the inclusive -value >= cut decision at each tied value.
    # Among equal F1 points prefer precision, then the stricter low-value cutoff.
    index = max(range(len(cuts)), key=lambda i: (2 * precision[i] * recall[i] / (precision[i] + recall[i])
                                                  if precision[i] + recall[i] else 0,
                                                  precision[i], cuts[i]))
    return float(-cuts[index])


def ranking(pairs):
    labels, values = zip(*pairs, strict=True)
    error_score = [-x for x in values]
    return {'positive_rate': fmean(labels),
            'roc_auc': roc_auc_score(labels, error_score) if len(set(labels)) == 2 else None,
            'average_precision': average_precision_score(labels, error_score) if any(labels) else None,
            'by_human_label': {
                label: {'q10_median_q90': np.quantile(subset, [.1, .5, .9]).tolist(),
                        'at_least_0.9': sum(value >= .9 for value in subset),
                        'at_least_0.99': sum(value >= .99 for value in subset)}
                for code, label in ((False, 'correct'), (True, 'error'))
                if (subset := [value for actual, value in pairs if actual == code])}}


def coverage(rows):
    by_label = {}
    for row in rows:
        for phone in row['phones']:
            label = phone.get('annotation_type', str(phone.get('error')).lower())
            bucket = by_label.setdefault(label, Counter())
            bucket['reference'] += 1
            if phone['candidate'] is None:
                bucket['unmapped'] += 1
            else:
                bucket['mapped'] += 1
                bucket['with_legacy_decision'] += type(phone.get('predicted_error')) is bool
                bucket['with_native_score'] += _score(phone.get('model_score', phone.get('prediction')), 100) is not None
    return {'recordings': len(rows), 'speakers': len({row['speaker'] for row in rows}),
            'abstained': sum(bool(row.get('reason')) for row in rows), 'by_human_label': by_label}


def timing(rows):
    by_label = {}
    for label in ('correct', 's', 'd'):
        intervals = [(p['human_interval'], p['predicted_interval']) for row in rows for p in row['phones']
                     if p['annotation_type'] == label and p['probability'] is not None and p['predicted_interval']]
        durations = [end - start for _, (start, end) in intervals]
        bucket = {'paired_intervals': len(intervals), 'model_zero_width': durations.count(0),
                  'median_model_duration_ms': 1000 * float(np.median(durations)) if durations else None}
        if label != 'd' and intervals:
            overlaps = [max(0, min(b, d) - max(a, c)) for (a, b), (c, d) in intervals]
            bucket.update(nonzero_model_windows_without_overlap=sum(length > 0 and overlap == 0
                                                                     for length, overlap in zip(durations, overlaps)),
                          onset_mae_ms=1000 * fmean(abs(a - c) for (a, _), (c, _) in intervals),
                          offset_mae_ms=1000 * fmean(abs(b - d) for (_, b), (_, d) in intervals),
                          median_iou=float(np.median([overlap / (max(b, d) - min(a, c))
                                                      for ((a, b), (c, d)), overlap in zip(intervals, overlaps)])))
        by_label[label] = bucket
    return by_label


def audit_textgrids(root, rows):
    from pronunciada.text import get_g2p, prepare_text

    if version('pronunciada') != RELEASE:
        raise ValueError(f'The text mapping audit requires Pronunciada {RELEASE}')
    cases = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))['cases']
    comparable = {row['id']: row for row in rows}
    if len(cases) != len(rows) or set(comparable) != {case['id'] for case in cases}:
        raise ValueError('L2 manifest and phone prediction recording IDs differ')
    exclusions, unmatched, variants = Counter(), {}, Counter()
    g2p = get_g2p('en')
    for case in cases:
        for kind in ('annotation', 'text'):
            if _hash(root / case[f'{kind}_path']) != case[f'{kind}_sha256']:
                raise ValueError(f'L2 {kind} checksum mismatch for {case["id"]}')
        words, phones, counts = human_phones(case, root)
        exclusions.update(counts)
        row = comparable[case['id']]
        text = (root / case['text_path']).read_text(encoding='utf-8-sig').strip()
        reference = g2p(prepare_text(text, 'en'))
        word_pairs = unique_matches([_word_key(word.label) for word in words],
                                    [_word_key(word.text) for word in reference.words])
        expected_rows = []
        for position, entries in phones.items():
            start, stop = reference.words[word_pairs[position]].phones if position in word_pairs else (0, 0)
            ipa = [phone.ipa for phone in reference.phones[start:stop]]
            normalized = list(map(_phone_key, ipa))
            matches = unique_matches([_IPA[base] for _, base, _ in entries], normalized)
            for index, (phone, base, label) in enumerate(entries):
                paired = index in matches
                expected_rows.append((base, label, [phone.start, phone.end], label in {'s', 'd'}, paired))
                if not paired:
                    cause = ('word_unmatched' if position not in word_pairs else
                             'canonical_phone_absent' if _IPA[base] not in normalized else 'ambiguous_edit_path')
                    unmatched.setdefault(cause, Counter())[f'{label}:{base}'] += 1
                elif _IPA[base] != ipa[matches[index]]:
                    variants[f'{ipa[matches[index]]} -> {_IPA[base]}'] += 1
        stored_rows = [(p['reference'], p['annotation_type'], p['human_interval'], p['error'], p['candidate'] is not None)
                       for p in row['phones']]
        if expected_rows != stored_rows or row['speaker'] != case['speaker']:
            raise ValueError(f'Text and annotation audit does not reproduce the cached mapping for {case["id"]}')
    return {'exclusions': exclusions, 'unmatched_by_cause_status_and_phone': unmatched,
            'paired_after_ipa_normalization': variants, 'verified_cached_recordings': len(cases)}


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(serialized + '\n')


def check_speech_receipt(path, split):
    receipt_path = path.with_suffix(path.suffix + '.meta.json')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    expected = {'release': RELEASE, 'precision': 'fp16', 'weights_sha256': WEIGHTS['fp16'][1],
                'split': split, 'limit': None}
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Expected the full PR22 {split} FP16 receipt at {receipt_path}')
    return receipt['manifest_sha256']


def freeze(l2_predictions, speech_train):
    split = speaker_split()
    l2 = read_rows(l2_predictions, 'test', split['development'])
    manifest_hash = check_speech_receipt(speech_train, 'train')
    speech = read_rows(speech_train, 'train')
    candidates = [('l2_' + field, field, l2) for field in FIELDS]
    candidates.append(('speechocean_score', 'model_score', speech))
    rules = {}
    for name, field, recordings in candidates:
        pairs = list(classified_pairs(recordings, field))
        threshold = fit_threshold(pairs)
        rules[name] = {'field': field, 'threshold_le': threshold,
                       'fit_operating_point': threshold_metrics(pairs, threshold)}
    return {'protocol': PROTOCOL, 'l2_speakers': split, 'release_evidence': False,
            'criterion': 'inclusive lower native value, max F1, tie: precision then lower threshold',
            'l2_predictions_sha256': _hash(l2_predictions), 'speechocean_train_sha256': _hash(speech_train),
            'speechocean_manifest_sha256': manifest_hash, 'speechocean_train_speakers': sorted({r['speaker'] for r in speech}),
            'rules': rules}


def evaluate(policy, l2_root, speech_test):
    expected_rules = {'l2_probability': 'probability', 'l2_model_score': 'model_score', 'speechocean_score': 'model_score'}
    if (policy['protocol'] != PROTOCOL or policy['l2_speakers'] != speaker_split()
            or set(policy['rules']) != set(expected_rules)
            or any(rule['field'] != expected_rules[name] or _score(rule['threshold_le'], 1) is None
                   for name, rule in policy['rules'].items())):
        raise ValueError('Frozen protocol, speaker partition or rule differs from this study')
    l2_predictions = l2_root / 'predictions.jsonl'
    if _hash(l2_predictions) != policy['l2_predictions_sha256']:
        raise ValueError('L2 source differs from the receipt pinned at freeze time')
    if check_speech_receipt(speech_test, 'test') != policy['speechocean_manifest_sha256']:
        raise ValueError('SpeechOcean train and test manifests differ')
    speech = read_rows(speech_test, 'test')
    if {row['speaker'] for row in speech} & set(policy['speechocean_train_speakers']):
        raise ValueError('SpeechOcean train and test speakers overlap')
    all_l2 = read_rows(l2_predictions, 'test', SPEAKERS)
    held_out = [row for row in all_l2 if row['speaker'] in policy['l2_speakers']['held_out']]
    results = {'protocol': PROTOCOL, 'release_evidence': False, 'frozen_policy': policy,
               'speechocean_test_sha256': _hash(speech_test), 'l2_annotations': audit_textgrids(l2_root, all_l2)}
    for label, rows, fields in (('l2_pilot_legacy', all_l2, FIELDS), ('l2_held_out', held_out, FIELDS),
                                ('speechocean_official_test', speech, ('model_score',))):
        pairs = {field: list(classified_pairs(rows, field)) for field in fields}
        output = {'coverage': coverage(rows), 'legacy_probability_lt_0.5': metrics(classified_pairs(rows, 'predicted_error')),
                  'ranking': {field: ranking(values) for field, values in pairs.items()}}
        if label.startswith('l2_'):
            output['timing_by_annotation'] = timing(rows)
        if label != 'l2_pilot_legacy':
            output['frozen_operating_points'] = {
                name: threshold_metrics(pairs[rule['field']], rule['threshold_le']) for name, rule in policy['rules'].items()
                if label == 'l2_held_out' or name == 'speechocean_score'}
        results[label] = output
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--l2-root', type=Path, default=ROOT)
    commands = parser.add_subparsers(dest='command', required=True)
    development = commands.add_parser('freeze', help='write development-only threshold receipt')
    development.add_argument('policy', type=Path)
    development.add_argument('--speech-train', type=Path, default=REPORTS / 'train-fp16.jsonl')
    test = commands.add_parser('evaluate', help='check frozen thresholds on held-out speakers')
    test.add_argument('policy', type=Path)
    test.add_argument('output', type=Path)
    test.add_argument('--speech-test', type=Path, default=REPORTS / 'final-fp16.jsonl')
    args = parser.parse_args(argv)
    destination = args.policy if args.command == 'freeze' else args.output
    if destination.exists():
        parser.error(f'Output already exists: {destination}')
    if args.command == 'freeze':
        result = freeze(args.l2_root / 'predictions.jsonl', args.speech_train)
    else:
        result = evaluate(json.loads(args.policy.read_text(encoding='utf-8')), args.l2_root, args.speech_test)
    write_json(destination, result)
    print(destination)


if __name__ == '__main__':
    main()
