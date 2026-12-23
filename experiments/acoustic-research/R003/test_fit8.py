"""Check nuisance-penalty derivative and sensitivity before running the study."""
import unittest,numpy as np
from fit8 import paired_penalty
class Differential(unittest.TestCase):
    def test_gradient(self):
        rand=np.random.default_rng(8882)
        w=rand.normal(size=17)
        d=rand.normal(size=(90,17))
        q=rand.uniform(.7,2,size=90)
        a,g=paired_penalty(d,w,q)
        self.assertGreater(a,0)
        e=np.eye(len(w))*1.e-6
        h=np.array([(paired_penalty(d,w+v,q)[0]-paired_penalty(d,w-v,q)[0])/2e-6 for v in e])
        np.testing.assert_allclose(g,h,atol=1.e-6)
    def test_zero(self):
        a,b=paired_penalty(np.zeros((11,12)),np.ones(12),np.ones(11))
        self.assertEqual(a,0.)
        self.assertFalse(b.any())
if __name__=='__main__':unittest.main()
