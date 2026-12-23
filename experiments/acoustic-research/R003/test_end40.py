"""End-to-end assertions against the actual local CLI outputs, including original media provenance."""
from frames import OUT,sha,json,np
from pathlib import Path
from passage_records import read_back,find_window,comparison
from receipts38 import check
from rated40 import descriptors
import unittest,copy
D=OUT/'passage34'
def actual(i):
    p=OUT/f'cli40-n{i}.json'
    w=D/f'natural/{i}.wav'
    return check(p,w,[['word-3','no_attested_window']] if i==196 else [])
class Real(unittest.TestCase):
    def test_only_clip(self):
        r=actual(196)['measurement']
        self.assertEqual(r['review_only_sentences'],[0])
        self.assertIsNone(find_window(r,'word-3'))
        self.assertTrue(find_window(r,'sentence-1'))
        self.assertIsNone(r['sentences'][0]['source_range_seconds'])
        self.assertEqual(r['sentences'][0]['acoustic_words'],0)
        self.assertEqual(r['overview']['located_sentences'],3)
        self.assertIsNone(r['whole_score'])
    def test_interference(self):
        r=actual(210)['measurement']
        self.assertEqual(r['interference_check']['line_hz'],50)
        self.assertEqual(r['interference_check']['original_state'],'withheld')
        self.assertFalse(r['interference_check']['waveform_replaced'])
        self.assertGreaterEqual(r['audio']['frame_contrast_db'],12.)
        self.assertEqual(r['overview']['acoustic_words'],69)
        self.assertEqual(len(descriptors(r)),18)
        self.assertIsNone(r['whole_score'])
    def test_stability_limits(self):
        rows=json.loads((D/'field40/cpu/report.json').read_text('utf8'))['cases']
        r1=read_back(rows['R01']['receipt'])
        self.assertEqual(len(rows),22)
        for k,s in rows.items():
            r=read_back(s['receipt'])
            self.assertEqual(r['measurement']['model'],'speakai-en-article-R003.40')
            self.assertIsNone(r['measurement']['official_score'])
            if s['group']=='local':
                self.assertTrue(s['script_match'])
                self.assertEqual(r['first_recording_id'],r1['recording_id'])
                self.assertIsNone(comparison(r1,r)['verified_progress'])
            else:
                self.assertTrue(s['same_state_as_earlier'])
                self.assertTrue(s['same_grade_eligibility'])
        for k in ('R02','R06'):
            m=rows[k]['manual']
            self.assertTrue(m['includes_anchor'])
            self.assertLessEqual(np.max(np.abs(m['delta'])),.05)
    def test_version(self):
        plan=json.loads((D/'protocol40.json').read_text('utf8'))
        self.assertEqual(sha(D/'protocol40.json'),'c802b37efd13119130cb4a6a7b86e1ef7922d53f6410e408393aa8597fbaba92')
        for f,h in (plan['program']|plan['config']['versions']).items():self.assertEqual(sha(OUT/f),h)
        self.assertEqual(actual(196)['measurement']['code'],plan['config']['versions'])
if __name__=='__main__':unittest.main()
