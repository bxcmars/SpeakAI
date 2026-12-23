import itertools,unittest,numpy as np
from severity23 import counts,basis
class Severity(unittest.TestCase):
    def test_distribution(self):
        a=np.array([[.2,.1,.8],[0.,0.,0.],[1.,1.,1.],[.9,.9,.9]])
        x=counts(a)
        for p,q in zip(a,x):
            exact=np.zeros(3)
            for v in itertools.product([0,1],repeat=len(p)):
                exact[min(sum(v),2)]+=np.prod(np.where(v,p,1-p))
            self.assertTrue(np.allclose(exact,q))
    def test_monotonic(self):
        rng=np.random.default_rng(29)
        n=50
        u=dict(nw=rng.integers(3,10,n),pred=rng.uniform(10,100,(n,5)),ordinal=rng.uniform(.05,.90,(n,20,5)),aux=rng.uniform(.02,.93,(n,3)))
        z=np.full(n,75.)
        a=basis(u,z);b=basis(u,z+10)
        self.assertTrue(np.all(a<=b+1e-10))
        u['ordinal'][:,0,1]+=.06
        c=basis(u,z)
        self.assertTrue((a[:,:9]==c[:,:9]).all())
        self.assertTrue((a[:,9:]<=c[:,9:]+1e-10).all())
        u['ordinal'][:,16:,1]=.99
        self.assertTrue(np.allclose(c,basis(u,z)))
if __name__=='__main__':unittest.main()
