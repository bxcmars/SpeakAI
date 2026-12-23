"""Known additive disturbances. No new pronunciation grades and no changes to real files."""
import unittest,numpy as np
from line39 import clean
class Line(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(16000*4)/16000
        self.source=.012*np.sin(2*np.pi*self.t*111)+.010*np.sin(2*np.pi*self.t*206)
    def test_boundaries(self):
        for x in [self.source,np.zeros(len(self.t)),.1*np.sin(2*np.pi*self.t*90),np.random.default_rng(703).normal(0,.07,len(self.t))]:
            self.assertIsNone(clean(x.astype('float32'),'insufficient_level_contrast'))
        for reason in (None,'silence','clipping','attenuated_clipping','level_too_low'):
            self.assertIsNone(clean((self.source+.046).astype('float32'),reason))
    def test_dc(self):
        x=(self.source-.031).astype('float32')
        y,r=clean(x,'insufficient_level_contrast')
        self.assertLess(abs(y.mean()),1e-6)
        self.assertIsNone(r['line_hz'])
        self.assertTrue(np.allclose(self.source,y,atol=1e-7))
        self.assertAlmostEqual(float(np.mean(x)),-.031,5)
    def test_mains(self):
        for hz in (49.9,60):
            x=(self.source+.03*np.sin(2*np.pi*hz*self.t+.3)).astype('float32')
            z=x.copy()
            y,r=clean(x,'insufficient_level_contrast')
            self.assertTrue(np.array_equal(x,z))
            self.assertEqual(y.dtype,x.dtype)
            self.assertEqual(y.shape,x.shape)
            self.assertEqual(r['line_hz'],round(hz))
            self.assertLess(np.mean((y-self.source)**2)/np.mean((x-self.source)**2),.05)
    def test_transient(self):
        x=self.source+.12*np.sin(2*np.pi*50*self.t)*(self.t<.5)
        self.assertIsNone(clean(x.astype('float32'),'insufficient_level_contrast'))
if __name__=='__main__':unittest.main()
