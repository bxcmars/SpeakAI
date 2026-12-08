"""Local FP16 phone evidence pilot against v5.0 manual TextGrid annotations."""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import fmean

from server.asr import save_recording

from .convert_speechocean762 import _VOWELS, _base_phone
from .fetch_l2arctic_pilot import ROOT
from .pronunciada_eval import (
    MODEL_FOLDER, RELEASE, WEIGHTS, _IPA, _hash, _init, _phone_key,
    _record, _score, _time_slice, _word_key, unique_matches,
)
from .pronunciada_metrics import build_report


def parse_phone_label(raw):
    label, *mutation = (part.strip() for part in raw.split(','))
    return _base_phone(label.upper()), mutation[-1].lower() if mutation else 'correct'


def human_phones(case, root):
    from praatio import textgrid

    grid = textgrid.openTextgrid(str(root / case['annotation_path']), includeEmptyIntervals=False)
    words = tuple(grid.getTier('words').entries)
    phones = defaultdict(list)
    counts = Counter()
    for phone in grid.getTier('phones').entries:
        base, status = parse_phone_label(phone.label)
        if status == 'a':
            counts['annotation_insertion'] += 1
            continue
        if base is None:
            if phone.label.split(',')[0].strip().lower() not in {'sil', 'sp', 'spn'}:
                counts['noncanonical_label'] += 1
            continue
        if status not in {'correct', 's', 'd'}:
            counts['unknown_label_status'] += 1
            continue
        center = (phone.start + phone.end) / 2
        positions = [index for index, word in enumerate(words) if word.start <= center < word.end]
        if len(positions) != 1:
            counts['phone_without_unique_word'] += 1
            continue
        phones[positions[0]].append((phone, base, status))
    return words, phones, counts


def evaluate_case(case, root):
    for kind in ('audio', 'text', 'annotation'):
        source = root / case[kind + '_path']
        if _hash(source) != case[kind + '_sha256']:
            raise ValueError(f'L2-ARCTIC {kind} checksum differs for {case["id"]}')
    target = root / 'pcm16' / case['id']
    target.mkdir(parents=True, exist_ok=True)
    with (root / case['audio_path']).open('rb') as source:
        save_recording(source, target)
    words, phones, counts = human_phones(case, root)
    native_row = _record({**case, 'reference': (root / case['text_path']).read_text(encoding='utf-8-sig').strip(),
                          'wav': str(target / 'reading.wav'), 'split': 'test'}, root, True)
    native = native_row.pop('native', {})
    model_words = native.get('words') or []
    outcome = {**native_row, 'labels': {}, 'predictions': {}, 'word_pairs': [], 'phones': []}
    word_match = unique_matches([_word_key(word.label) for word in words],
                                [_word_key(word.get('text')) for word in model_words])
    for position, expected in phones.items():
        candidates = model_words[word_match[position]].get('phones', []) if position in word_match else []
        align = unique_matches([_IPA.get(base, '') for _, base, _ in expected],
                               [_phone_key(phone.get('ipa')) for phone in candidates])
        for index, (phone, base, tag) in enumerate(expected):
            model = candidates[align[index]] if index in align else {}
            probability = _score(model.get('prob'), 1) if not native_row['reason'] else None
            outcome['phones'].append({'reference': base, 'candidate': base if model else None,
                                      'error': tag in {'d', 's'}, 'annotation_type': tag,
                                      'human_interval': [phone.start, phone.end],
                                      'predicted_interval': _time_slice(model),
                                      'probability': probability,
                                      'model_score': _score(model.get('score'), 1) if probability is not None else None,
                                      'predicted_error': probability < .5 if probability is not None else None,
                                      'phone_status': 'paired' if model else 'canonical_target_unmatched'})
    return outcome, counts


def main(argv=None):
    from sklearn.metrics import average_precision_score, roc_auc_score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT)
    parser.add_argument('--cache', type=Path, default=Path('local/models/pronunciada'))
    args = parser.parse_args(argv)
    root = args.input.resolve()
    corpus = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    cache = args.cache.resolve()
    filename, expected = WEIGHTS['fp16']
    if version('pronunciada') != RELEASE or _hash(cache / MODEL_FOLDER / filename) != expected:
        raise ValueError('Expected the pinned Pronunciada version and FP16 weights')
    os.environ['PRONUNCIADA_CACHE'] = str(cache)
    os.environ['PRONUNCIADA_KEEP_DOWNLOAD'] = '1'
    _init('fp16', 2)
    outcomes, excluded = [], Counter()
    for case in corpus['cases']:
        result, counts = evaluate_case(case, root)
        outcomes.append(result)
        excluded.update(counts)
    predicted = [phone for item in outcomes for phone in item['phones'] if phone['predicted_error'] is not None]
    timings = [phone for phone in predicted if phone['predicted_interval'] and phone['annotation_type'] != 'd']
    metrics = build_report(outcomes)['splits']['test']['phone_errors']
    actual = [phone['error'] for phone in predicted]
    metrics['roc_auc_prob'] = roc_auc_score(actual, [1 - phone['probability'] for phone in predicted])
    metrics['average_precision_prob'] = average_precision_score(actual, [1 - phone['probability'] for phone in predicted])
    scores = [phone for phone in predicted if phone['model_score'] is not None]
    metrics['roc_auc_score'] = roc_auc_score([phone['error'] for phone in scores], [1 - phone['model_score'] for phone in scores])
    for is_vowel in (True, False):
        name = 'vowels' if is_vowel else 'consonants'
        by_class = [dict(item, phones=[phone for phone in item['phones'] if (phone['reference'] in _VOWELS) == is_vowel])
                    for item in outcomes]
        metrics[name] = build_report(by_class)['splits']['test']['phone_errors']
    metrics.update(
        version=RELEASE,
        hypothesis='native phone prob < 0.5',
        clips=len(outcomes),
        speakers=len({item['speaker'] for item in outcomes}),
        abstained_clips=sum(bool(item['reason']) for item in outcomes),
        manual_status_counts=Counter(phone['annotation_type'] for item in outcomes for phone in item['phones']),
        compared_status_counts=Counter(phone['annotation_type'] for phone in predicted),
        found_status_counts=Counter(phone['annotation_type'] for phone in predicted if phone['predicted_error']),
        reference_exclusions=excluded,
        valid_timing_pairs=len(timings),
        onset_mae_ms=1000 * fmean(abs(phone['predicted_interval'][0] - phone['human_interval'][0]) for phone in timings),
        offset_mae_ms=1000 * fmean(abs(phone['predicted_interval'][1] - phone['human_interval'][1]) for phone in timings),
    )
    (root / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    with (root / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for result in outcomes:
            print(json.dumps(result), file=stream)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
