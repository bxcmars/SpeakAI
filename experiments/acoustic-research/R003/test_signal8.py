import unittest
from signal8 import phonation
import numpy as np
class TestVoicing(unittest.TestCase):
    def test_silence(self):
        self.assertTrue(np.all(phonation(np.zeros(16000))==0))
    def test_noise_and_pitch(self):
        t=np.arange(24000)/16000.
        white=np.random.default_rng(5043).normal(size=len(t))
        self.assertLess(phonation(white)[0],.15)
        for f in [77,120,200,280,330,450,520]:
            a=np.sin(2*np.pi*f*t)
            self.assertGreater(phonation(a)[0],1.3)
            b=phonation(a*.001)
            np.testing.assert_allclose(phonation(a),b,atol=.025)
    def test_zero_padding(self):
        t=np.arange(16000)/16000.
        a=np.sin(2*np.pi*280*t)
        b=np.r_[a*0,a,a*0]
        self.assertAlmostEqual(phonation(b)[0],phonation(a)[0],delta=.08)
if __name__=='__main__':unittest.main()
