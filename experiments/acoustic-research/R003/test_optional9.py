from optional9 import soft_match,activity
import itertools as it
import unittest,numpy as np
class Alignment(unittest.TestCase):
    def test_all_alignments(self):
        w=np.array([[.6,1.,.7,.5],[.1,3.,5.,1.],[4.,0.,.6,.3]])
        a,b=w.shape
        z=0.;truth=np.zeros_like(w);gap=0.
        for n in range(min(a,b)+1):
            for u,v in it.product(it.combinations(range(a),n),it.combinations(range(b),n)):
                q=np.prod(w[list(u),list(v)])
                z+=q;truth[list(u),list(v)]+=q
                if not {1,2}&set(v):gap+=q
        observed,empty=soft_match(w,[1],[3])
        np.testing.assert_allclose(truth/z,observed)
        self.assertAlmostEqual(float(empty[0]),gap/z)
    def test_competition(self):
        w=np.full((1,2),100.)
        m,p=soft_match(w,[0,1],[1,2])
        self.assertLessEqual(float(m.sum()),1.)
        self.assertAlmostEqual(float(m[0,1]),float(m[0,0]))
        self.assertTrue((p>.50).all())
    def test_noise(self):
        q=np.zeros((101,43))
        q[:,40]=25
        wi=np.arange(20)//4
        v=activity(q,np.arange(20),wi,'hub')
        self.assertTrue(np.isfinite(v).all())
        self.assertTrue((v[:,0]>.99).all())
if __name__=='__main__':unittest.main()
