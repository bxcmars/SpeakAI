import unittest,numpy as np
from occupancy import predict,absence
class TestOccupancy(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(802).normal(size=(14,42))
        self.par=dict(mean=np.zeros(42),scale=np.ones(42),b=-4.,coef=np.r_[.3,0.,.2,np.zeros(39)],am=np.zeros(42),asig=np.ones(42),ab=0.,ac=np.r_[0.,1.,.4,np.zeros(39)],t=.6)
    def test_reconstruct(self):
        v=predict(self.par,self.x,np.array([4,10]))
        for a,t in zip(v,(self.x[:4],self.x[4:])):
            self.assertAlmostEqual(a,predict(self.par,t,np.array([len(t)]))[0])
            self.assertAlmostEqual(a,100-100*absence(self.par,t).mean())
    def test_no_edit_feature(self):
        v=absence(self.par,self.x)
        self.x[:,4]+=1000
        np.testing.assert_equal(v,absence(self.par,self.x))
    def test_saturated_evidence(self):
        v=absence(self.par,self.x)
        self.x[:,1]+=100.
        w=absence(self.par,self.x)
        self.assertTrue((w>=v).all() and (w<=1).all())
if __name__=='__main__':unittest.main()
