import unittest,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
from score import boundaries,split_text
class Split(unittest.TestCase):
    def test_scope(self):
        s="I usually read aloud after class. It helps me notice the words I miss."
        self.assertEqual(len(split_text(s)),2)
        for wrong in [None,"Only one sentence.","The red fox. Hi!","The red fox. I like 4 pens.","A single English sentence. "*12]:
            self.assertFalse(split_text(wrong))
    def test_cut(self):
        x=np.ones(64000,dtype='float32')*.125
        x[28000:32200]=0.
        b=boundaries(x,[1.4,1.5,2.4,2.6],[2,2])
        self.assertEqual(b[0],0)
        self.assertEqual(b[-1],len(x))
        self.assertLess(b[1],32200)
        self.assertGreater(b[1],28000)
    def test_incorrect_order(self):
        x=np.zeros(64000,dtype='float32')
        self.assertFalse(boundaries(x,[1.5,1.3,2.4],[2,1]))
        self.assertFalse(boundaries(x,[1.5,1.7,2.4],[2,2]))
if __name__=='__main__':unittest.main()
