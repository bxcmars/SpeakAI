import unittest
from gap44 import budget
from capture44 import sources
class TimeEvidence(unittest.TestCase):
    def test_unresolved_pair(self):
        gaps=[]
        for k,_,_,r in sources('contrast'):
            for c in r['independent_skip_cues']:
                if c['cue']=='unresolved':
                    z=budget(r,c['sentences'])
                    self.assertRegex(z['evidence'],'shorter_than_ctc_capacity')
                    self.assertGreater(z['expected_phones'],z['frame_upper_bound'])
                    gaps.append(z)
        self.assertEqual(len(gaps),2)
    def test_negative_controls(self):
        for _,_,_,r in sources('dev'):
            for t in r['sentences']:
                self.assertFalse(budget(r,[t['index']])['supports_gap'])
    def test_too_much_speech_or_unknown(self):
        for k,_,_,r in sources('contrast'):
            for c in r['independent_skip_cues']:
                if c['cue']!='unresolved' or c['sentences'][-1]+1!=len(r['sentences']):continue
                r['audio']['seconds']+=1.
                self.assertFalse(budget(r,c['sentences'])['supports_gap'])
                r['audio']['seconds']-=1.
                r['phonetic_coverage']['sentences'][-1]['unknown']=7
                self.assertFalse(budget(r,c['sentences'])['supports_gap'])
                r['phonetic_coverage']['sentences'][-1]['unknown']=0
                r['segments'][-1]['word_evidence'].clear()
                self.assertFalse(budget(r,c['sentences'])['supports_gap'])
                return
        self.fail('test recording unavailable')
if __name__=='__main__':unittest.main()
