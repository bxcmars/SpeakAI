"""Physical silence and linked local phone peaks may correct a missing transcript anchor only."""
from pathlib import Path
import sys,json,unittest,copy
from frames import read,OUT
from article_signal34 import Tracks
from pauses35 import refine
D=OUT/'passage34'
def dev(k):
    row=json.loads((D/'full_dev2'/(k+'.json')).read_text('utf8'))
    return row,Tracks(read(D/'edited'/(k+'.wav')))
class Checks(unittest.TestCase):
    def test_anchors(self):
        r,t=dev('HKK_intact');z=copy.deepcopy(r)
        self.assertEqual(r['transitions'][0]['quiet_seconds'],0)
        q=refine(r,t)
        self.assertEqual(q,[0])
        self.assertAlmostEqual(r['transitions'][0]['quiet_seconds'],.26,delta=.04)
        self.assertEqual(z['segments'],r['segments']);self.assertEqual(z['content'],r['content'])
        self.assertEqual(z['transitions'][0],r['transitions'][0]['original'])
        self.assertEqual(r['whole_score'],None)
        after=copy.deepcopy(r)
        refine(r,t);self.assertEqual(r,after)
    def test_without_acoustic_anchor(self):
        r,t=dev('HJK_intact');r['segments'][0]['word_evidence'].clear()
        self.assertFalse(refine(r,t))
    def test_canonical(self):
        r,t=dev('ABA_intact');before=copy.deepcopy(r)
        self.assertFalse(refine(r,t))
        self.assertEqual(r,before)
if __name__=='__main__':unittest.main()
