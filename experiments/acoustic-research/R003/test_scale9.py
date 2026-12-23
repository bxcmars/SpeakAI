import unittest,numpy as np
import scale9 as s
class Monotone(unittest.TestCase):
    def test_increasing_coverage(self):
        x=np.random.default_rng(62)
        n=101
        d=dict(pred=np.tile([67,72,77,69,97],(n,1)),nw=np.full(n,5),ordinal=np.tile(x.uniform(0,1,(1,20,5)),(n,1,1)),aux=np.tile([.7,.5,.1],(n,1)))
        a=s.basis(d,np.arange(101))
        w=np.r_[.8*np.diff(s.KNOTS),1.,-x.uniform(0,8,size=a.shape[1]-len(s.KNOTS))]
        v=s.apply(d,np.arange(101),dict(weights=w))
        self.assertTrue((np.diff(v)>=0).all())
        d['ordinal'][:,5:]=1
        self.assertTrue(np.array_equal(a,s.basis(d,np.arange(101))))
        d['ordinal'][:,:5]=1
        self.assertTrue((s.apply(d,np.arange(101),dict(weights=w))<=v+.000001).all())
    def test_sparse(self):
        q=dict(pred=np.full((1,5),60.),nw=np.ones(1,int),ordinal=np.zeros((1,20,5)),aux=np.zeros((1,3)))
        self.assertTrue(np.isfinite(s.basis(q,np.array([100]))).all())
if __name__=='__main__':unittest.main()
