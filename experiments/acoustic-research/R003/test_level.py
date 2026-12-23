from pathlib import Path
import sys,unittest
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
from level import controlled_gain,flat_peak_fraction
class Levels(unittest.TestCase):
    def test_silence_and_underresolution(self):
        for x in [np.zeros(48000,dtype=np.float32),np.random.default_rng(0).normal(size=48000).astype('float32')*.000025]:
            t,g=controlled_gain(x)
            self.assertIs(t,x)
            self.assertEqual(g,0.)
    def test_stationary_noise(self):
        x=np.random.default_rng(1).normal(size=48000).astype('float32')*.003
        t,g=controlled_gain(x)
        self.assertIs(t,x)
        self.assertEqual(g,0.)
    def test_quiet_modulated_signal_is_not_mutated(self):
        x=np.zeros(48000,dtype=np.float32)
        x[10000:30000]=np.sin(np.arange(20000)/10.)*.006
        copy=x.copy()
        t,g=controlled_gain(x)
        np.testing.assert_array_equal(x,copy)
        self.assertEqual(t.dtype,np.float32)
        self.assertTrue(0.<g<=30.)
        self.assertLessEqual(float(abs(t).max()),.95)
        np.testing.assert_allclose(t,x*10**(g/20.),atol=1e-6)
        self.assertEqual(controlled_gain(t)[1],0.)
    def test_no_peak_amplification(self):
        x=np.zeros(56000,dtype=np.float32)
        x[1000]=.997
        x[20000:35000]=.01
        t,g=controlled_gain(x)
        self.assertEqual(g,0.)
        self.assertIs(t,x)
    def test_damaged_before_attenuation(self):
        x=np.sin(np.arange(48000)/13.0)
        bad=np.clip(x*3,-1,1)
        quiet=np.rint(bad*.005*32768)/32768
        self.assertGreater(flat_peak_fraction(quiet),.01)
        self.assertEqual(flat_peak_fraction(np.zeros_like(quiet)),0.)
    def test_valid_rare_peaks(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=64000)
        x=x/np.max(abs(x))*.6
        self.assertLess(flat_peak_fraction(x),.01)
    def test_normal(self):
        x=np.zeros(48000,dtype=np.float32)
        x[10000:30000]=np.sin(np.arange(20000)/10.)*.17
        self.assertIs(controlled_gain(x)[0],x)
if __name__=='__main__':unittest.main()

