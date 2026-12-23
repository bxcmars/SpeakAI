import unittest,numpy as np
from types15 import make_inputs,distribution
class Evidence(unittest.TestCase):
    def test_record_boundaries(self):
        rng=np.random.default_rng(49)
        x=dict(n=np.array([4,5]),nw=np.array([2,2]),tar=rng.integers(0,39,9),wi=np.array([0,0,1,1,0,0,0,1,1]),
            num=rng.normal(size=(9,57)),margins=rng.normal(size=(4,173)),zip=rng.random((9,1407)))
        full=make_inputs(x)
        for k in ('tar','num','zip'):x[k][:4]*=0
        x['margins'][:2]+=77;x['margins'][:,4]=401
        v=make_inputs(x)
        np.testing.assert_allclose(full[4:],v[4:])
        self.assertTrue(np.isfinite(v).all())
    def test_probs(self):
        s=np.array([0,.3,.8,1]);d=np.flip(s)
        q=distribution(s,d)
        self.assertTrue(np.allclose(q.sum(1),1.))
        self.assertTrue(np.all(q>=0.))
        self.assertTrue(np.allclose(q[:,2],d))
if __name__=='__main__':unittest.main()
