import json
from pathlib import Path
import unittest
from unittest.mock import mock_open, patch

from experiments.pronunciation.pronunciada_phone_diagnosis import (
    classified_pairs, fit_threshold, read_rows, speaker_split, threshold_metrics, timing,
)


class PhoneDiagnosisTests(unittest.TestCase):
    def test_frozen_threshold_counts_all_ties_and_breaks_f1_ties_by_precision(self):
        points = [(True, .4), (False, .6), (False, .6), (True, .6)]
        self.assertEqual(fit_threshold(points), .4)
        self.assertEqual(threshold_metrics(points, .6)['counts'], {'tp': 2, 'fp': 2, 'fn': 0, 'tn': 0})
        with self.assertRaisesRegex(ValueError, 'positive and negative'):
            fit_threshold([(False, .1), (False, .9)])

    def test_cached_grade_units_and_abstention(self):
        speech = {'phones': [{'error': True, 'prediction': 92, 'predicted_error': False},
                             {'error': None, 'prediction': 40, 'predicted_error': True}]}
        l2 = {'phones': [{'error': True, 'model_score': .92, 'probability': .98, 'predicted_error': False}]}
        abstained = l2 | {'reason': 'native_retry_recommended'}
        self.assertEqual(list(classified_pairs([speech, l2, abstained], 'model_score')), [(True, .92), (True, .92)])
        self.assertEqual(list(classified_pairs([speech, l2], 'probability')), [(True, .98)])
        self.assertEqual(list(classified_pairs([speech, l2], 'predicted_error')), [(True, False), (True, False)])

    def test_speaker_filter_excludes_held_out_rows_from_development(self):
        split = speaker_split()
        self.assertEqual(len(split['development']), 3)
        self.assertEqual(len(split['held_out']), 3)
        self.assertFalse(set(split['development']) & set(split['held_out']))
        records = '\n'.join(json.dumps({'id': speaker, 'speaker': speaker, 'split': 'test'})
                            for group in split.values() for speaker in group)
        with patch.object(Path, 'open', mock_open(read_data=records)):
            rows = read_rows(Path('predictions.jsonl'), 'test', split['development'])
            self.assertEqual({row['speaker'] for row in rows},
                             set(split['development']))

    def test_timing_quantifies_empty_windows_and_excludes_deleted_phone_endpoint_error(self):
        rows = [{'phones': [
            {'annotation_type': 's', 'probability': .5, 'human_interval': [.1, .2], 'predicted_interval': [.2, .2]},
            {'annotation_type': 's', 'probability': .5, 'human_interval': [.3, .4], 'predicted_interval': [.5, .6]},
            {'annotation_type': 'd', 'probability': .5, 'human_interval': [.5, .6], 'predicted_interval': [.5, .55]},
        ]}]
        result = timing(rows)
        self.assertEqual(result['s']['model_zero_width'], 1)
        self.assertEqual(result['s']['nonzero_model_windows_without_overlap'], 1)
        self.assertEqual(result['d']['paired_intervals'], 1)
        self.assertNotIn('onset_mae_ms', result['d'])
