import unittest,numpy as np
from missing_features15 import word_effects
class Missing(unittest.TestCase):
    def test_no_context_leak(self):
        p=np.array([[.7,.2,.1],[.85,.05,.1],[.1,.1,.8],[.5,.4,.1],[.3,.2,.5]])
        a=word_effects(p,np.array([0,0,1,0,0]),np.array([3,2]),np.array([2,1]))
        b=word_effects(p[:3],np.array([0,0,1]),np.array([3]),np.array([2]))
        c=word_effects(p[3:],np.array([0,0]),np.array([2]),np.array([1]))
        np.testing.assert_allclose(a,np.r_[b,c])
        self.assertAlmostEqual(a[0,0],.1)
        self.assertAlmostEqual(a[1,0],.8)
        self.assertAlmostEqual(a[2,0],.3)
if __name__=='__main__':unittest.main()
