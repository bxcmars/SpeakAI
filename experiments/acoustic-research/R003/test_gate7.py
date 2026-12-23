import unittest,numpy as np,sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'templates7'))
from gate7 import veto,decode_gate
class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cut=np.load(D/'support_trial.npz')['cuts']
    def test_empty_signal(self):
        self.assertTrue(veto('no_spoken_words',1.,self.cut))
        self.assertTrue(veto(None,float('nan'),self.cut))
    def test_more_evidence_required(self):
        a,b,c,d=self.cut
        self.assertTrue(.1<a<b<c<d)
        self.assertFalse(veto(None,a,self.cut))
        self.assertTrue(veto('reading_needs_reference_check',(a+b)/2,self.cut))
        self.assertFalse(veto('reading_needs_reference_check',b,self.cut))
        self.assertTrue(veto('possible_incomplete_reading',b,self.cut))
    def test_correctly_distinguishes_resolved(self):
        self.assertEqual(decode_gate('reading_needs_reference_check',.95,self.cut),
            dict(asr_alert='reading_needs_reference_check',block=None))
        self.assertEqual(decode_gate('no_spoken_words',1.,self.cut)['block'],'no_spoken_words')
        self.assertTrue(veto('unknown_alert',1.,self.cut))
if __name__=='__main__':unittest.main()
