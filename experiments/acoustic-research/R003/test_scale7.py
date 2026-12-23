import unittest,numpy as np
from scale7 import tone_features,word_signal,summary_pair
class TestNewScale(unittest.TestCase):
    def test_one_word(self):
        r=summary_pair(np.array([[.8]]))
        self.assertTrue(np.isfinite(r).all())
        self.assertEqual(r[0,1],0.)
    def test_two_different_errors(self):
        a=summary_pair(np.array([[.99,.01,.03],[.8,.7,.01]]))
        self.assertGreater(a[1,1],a[0,1])
        self.assertGreater(a[1,2],a[0,2])
    def test_padding(self):
        a=np.random.default_rng(131).uniform(size=(2,8,6))
        b=np.array([3,6])
        w=np.random.default_rng(104).uniform(30,100,(2,8))
        p=np.random.default_rng(311).uniform(size=(2,16,3))
        for i,n in enumerate(b):
            w[i,n:]=np.nan;a[i,n:,:]=np.nan;p[i,n*2:,:]=np.nan
        c=np.full(2,99.)
        g=np.full((2,5),72.)
        raw,x=tone_features(g,w,a,p,c)
        self.assertTrue(np.isfinite(x).all())
        for i,n in enumerate(b):
            _,v=tone_features(g[[i]],w[[i],:n],a[[i],:n],p[[i],:n*2],c[[i]])
            np.testing.assert_allclose(x[i],v[0])
            self.assertTrue(((word_signal(a[i,:n])>=0)&(word_signal(a[i,:n])<=1)).all())
if __name__=='__main__':unittest.main()
