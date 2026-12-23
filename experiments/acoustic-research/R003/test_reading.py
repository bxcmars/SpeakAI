"""Regression checks for the content-only ASR. All reference edits are separate from acoustic scores."""
from pathlib import Path
import sys,unittest
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
from reading import compare
def check(ref,heard):
    seq=[dict(text=t,start=.12+i*.35,end=.36+i*.35) for i,t in enumerate(heard.split())]
    return compare(ref,seq,5.2)
class Reference(unittest.TestCase):
    def test_missing_interior(self):
        z=check('I usually read aloud after class.','i usually read after class')
        self.assertIsNone(z['block'])
        self.assertEqual(z['issues'][0]['kind'],'possible_omission')
        self.assertEqual(z['issues'][0]['reference_index'],3)
        s,e=z['issues'][0]['replay_seconds']
        self.assertLessEqual(s,.82)
        self.assertGreaterEqual(e,1.41)
    def test_repetition(self):
        z=check('It helps me notice the words','it helps me notice notice the words')
        self.assertEqual(z['issues'][0]['kind'],'possible_repeat')
        self.assertEqual(z['issues'][0]['heard'],'notice')
    def test_insert(self):
        z=check('It helps me notice words','it helps me quickly notice words')
        self.assertEqual(z['issues'][0]['kind'],'possible_addition')
    def test_swap(self):
        z=check('It helps me notice words','it helps me count words')
        self.assertEqual(z['issues'][0]['kind'],'possible_substitution')
    def test_invalid(self):
        self.assertTrue(check('I usually read aloud after class','i usually read')['block'])
        self.assertTrue(check('I usually read aloud after class','green trees in the winter sun')['block'])
        self.assertTrue(check('I usually read aloud after class','')['block'])
    def test_interjection_does_not_replace_lost_tail(self):
        self.assertTrue(check('We can go to the train station','we can uh go to')['block'])
    def test_small_errors(self):
        self.assertIsNone(check('I read books','i read')['block'])
        self.assertFalse(check("We're in class!","we're in class")['issues'])
    def test_no_grades(self):
        z=check('Please come to London','please come to paris')
        self.assertNotIn('score',z)
        self.assertNotIn('confidence',z)
if __name__=='__main__':unittest.main()
