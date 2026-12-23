import unittest,numpy as np
from edges18 import framed
class Edges(unittest.TestCase):
    def test_no_outside_words(self):
        x=np.ones(16000,np.float32)
        def rec(y):
            self.assertEqual(len(y),23680)
            self.assertTrue(np.array_equal(y[2560:-5120],x))
            self.assertFalse(y[:2560].any() or y[-5120:].any())
            return dict(transcript="a b c d",words=[dict(start=s,end=e,text=t) for s,e,t in
              [(0.,.12,'a'),(.1,.28,'b'),(1.1,1.4,'c'),(1.25,1.28,'d')]])
        a=framed(rec,x)
        self.assertEqual(a['outside'],2)
        self.assertEqual(a['transcript'],'b c')
        self.assertEqual(a['words'][0]['start'],0.)
        self.assertAlmostEqual(a['words'][0]['end'],.12)
        self.assertEqual(a['words'][1]['end'],1.)
    def test_untimed_not_evidence(self):
        a=framed(lambda y:dict(transcript='a',words=[dict(start=None,end=None,text='a')]),np.zeros(16000))
        self.assertFalse(a['words'])
        self.assertEqual(a['outside'],1)
if __name__=='__main__':unittest.main()
