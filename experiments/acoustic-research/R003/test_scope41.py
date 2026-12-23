"""Regression fixtures use the previous engineering archive, never human scores."""
import copy,json,unittest
from pathlib import Path
from passage_records import read_back
from scope41 import scope,render
D=Path(__file__).resolve().parent/'passage34'
def frozen(key):
    data=json.loads((D/'final40'/(key+'.json')).read_text('utf8'))
    return data.get('result',data)
def attempt(ref):
    return read_back(ref['receipt'])['measurement']
def long(key):
    return attempt(json.loads((D/'long40/cuda/report.json').read_text('utf8'))[key])
class Coverage(unittest.TestCase):
    def test_three_words_do_not_represent_all(self):
        r=frozen('n106');s=scope(r)
        self.assertEqual(s['reference'],69)
        self.assertEqual(s['acoustic'],3)
        self.assertEqual(s['observed_without_evidence'],66)
        self.assertEqual(s['sentence_local'],1)
        self.assertIn('single_sentence_only',s['warnings'])
        self.assertIn('mostly_unmeasured',s['warnings'])
        self.assertIsNone(s['whole_score'])
        self.assertIn('3 / 69',render(s))
        self.assertNotIn('82.32',render(s))
        self.assertEqual(s['unmeasured_by_reason'],{'unreliable_speech_spectrum':66})
    def test_skips_are_visible_not_quality_rejections(self):
        z=scope(long('changed'))
        self.assertEqual(z['reference'],624)
        self.assertEqual(z['acoustic'],574)
        self.assertEqual(z['no_reference_alignment'],50)
        self.assertEqual(z['observed_without_evidence'],0)
        self.assertEqual(z['unlocated_sentences'],[33,34,35,36,37,63])
        self.assertEqual(z['retry_cues'],1)
        self.assertEqual(z['warnings'],[])
        self.assertEqual(z['sentence_local'],78)
        self.assertIsNone(z['whole_score'])
        self.assertEqual(scope(long('intact'))['acoustic'],624)
    def test_review_is_not_credit(self):
        s=scope(frozen('n196'))
        self.assertEqual(s['review_only_sentences'],[1])
        self.assertEqual(s['acoustic'],66)
        self.assertEqual(s['unlocated_sentences'],[1])
        self.assertEqual(s['sentence_local'],3)
        self.assertEqual(sum(x['acoustic'] for x in s['per_sentence']),66)
    def test_reject_count_drift_duplicate_evidence_and_credit_on_gaps(self):
        a=long('changed')
        for key in ('acoustic_words','reference_words'):
            b=copy.deepcopy(a);b['overview'][key]+=1
            with self.assertRaises(ValueError):scope(b)
        b=copy.deepcopy(a);b['segments'][0]['word_evidence'].append(b['segments'][0]['word_evidence'][0])
        with self.assertRaises(ValueError):scope(b)
        b=copy.deepcopy(a);b['content']['links'][0]['mode']='omitted'
        with self.assertRaises(ValueError):scope(b)
    def test_invalid_recording_in_denominator(self):
        f=json.loads((D/'field40/cpu/report.json').read_text('utf8'))
        for name in ('silence','wrong_reference','invalid_format','very_short'):
            s=scope(attempt(f['cases'][name]))
            self.assertTrue(s['warnings'])
            self.assertEqual(s['acoustic'],0)
            self.assertEqual(s['unassessable'],s['reference'])
            self.assertIsNone(s['whole_score'])
if __name__=='__main__':unittest.main()
