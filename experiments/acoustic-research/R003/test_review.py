"""Fail-closed panel audit and rubric reproduction using existing expert grades only."""
import sys,unittest
from pathlib import Path
from corpus import *
from prepare_review import clips,R
import rate
class Review(unittest.TestCase):
    def test_frozen(self):
        meta=clips()
        self.assertEqual(meta['clips'],160)
        self.assertEqual(meta['clips_sha256'],rate.CLIPS)
        self.assertNotEqual(rate.order('A'),rate.order('B'))
        self.assertEqual(set(rate.inventory()),{r['key'] for r in rate.assignment()})
    def test_rubric(self):
        tested=0
        diffs=[]
        for r in load_rows():
            raw=r['raw']
            row={'text':r['reference']}
            n=rate.wordcount(row)
            if n!=len(raw['words']):continue
            for j in range(5):
                num=sum(w['accuracy'][j]>=2 for w in raw['words'])
                a=rate.check_inputs(row,[int(raw[k][j]) for k in ['accuracy','fluency','prosodic']]+[num])
                diffs.append(abs(rate.overall(row,a)-r['raters'][0,j]))
                tested+=1
        self.assertGreaterEqual(tested,24500)
        self.assertLessEqual(max(diffs),.041)
    def test_no_duplicate(self):
        with self.assertRaises(ValueError):rate.distinct('Reviewer1','reviewer1')
        with self.assertRaises(ValueError):rate.distinct('SAME','SAME')
        self.assertIsNone(rate.distinct('Alpha','Beta'))
    def test_reject_invalid(self):
        q=rate.assignment()[0]
        for data in ([],[11,0,0,0],[True,True,True,True],[0,0,0,rate.wordcount(q)+1]):
            with self.assertRaises(ValueError):rate.check_inputs(q,data)
if __name__=='__main__':unittest.main()
