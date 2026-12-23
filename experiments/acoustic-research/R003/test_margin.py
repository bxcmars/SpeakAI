import unittest
import numpy as np,itertools
from phone_margin import monotone_cost,margin_inputs,word_margins
class TestMargins(unittest.TestCase):
    def test_against_exhaustive(self):
        q=np.random.default_rng(54).normal(size=(7,4))
        odds=monotone_cost(q)
        self.assertEqual(odds.shape,(8,5))
        for m in range(5):
            expected=max(sum(q[t,j] for j,t in enumerate(p)) for p in itertools.combinations(range(7),m))
            self.assertAlmostEqual(odds[-1,m],expected)
    def test_omitted_or_substituted(self):
        # An audible alternative should cost more than a supported phone. Silence has no competing phone.
        a=np.full((14,43),-10.)
        a[:,40]=0
        a[3,1]=5
        a[6,10]=5
        a[10,9]=5
        tar=np.array([1,10,9]);wi=np.array([0,1,1])
        x=margin_inputs(a,tar,wi,'hub')
        b=a.copy();b[6,10]=-10.;b[6,8]=5
        y=margin_inputs(b,tar,wi,'hub')
        c=b.copy();c[6,8]=-10.
        z=margin_inputs(c,tar,wi,'hub')
        self.assertTrue(y[1,0]>x[1,0])
        self.assertTrue(y[1,1]>z[1,1])
        self.assertLess(x[0,0],y[1,0])
    def test_low_frames_still_finite(self):
        x=np.zeros((2,41));z=np.zeros((2,127))
        v=word_margins(x,z,np.arange(6),np.array([0,0,0,1,1,1]),np.zeros((2,42)))
        self.assertTrue(np.isfinite(v).all())
        self.assertEqual(len(v),2)
    def test_edit_distance_irrelevant(self):
        g=np.random.default_rng(40)
        h=g.normal(size=(24,43));z=g.normal(size=(24,127));w=g.normal(size=(2,42))
        x=[h,z,np.arange(6),np.repeat([0,1],3)]
        a=word_margins(*x,w)
        w[:,4]+=1000
        np.testing.assert_equal(word_margins(*x,w),a)
if __name__=='__main__':unittest.main()
