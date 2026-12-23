import numpy as np,unittest
import fusion14 as f
class MonotoneFusion(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(12)
        n=60
        self.z=dict(pred=self.x.uniform(22.,98.,(n,5)),n=self.x.integers(7,30,n),nw=self.x.integers(3,11,n),
            phones=self.x.dirichlet([1,2,10],(n,30)),word=self.x.uniform(0,100,(n,20)),
            ordinal=self.x.random((n,20,5)),aux=self.x.random((n,3)))
        self.c=np.full(n,90.)
    def test_evidence(self):
        a=f.basis(self.z,self.c)
        b=f.basis(self.z,self.c-30.)
        z=self.z
        z['word'][np.arange(20)[None,:]>=z['nw'][:,None]]=999
        z['ordinal'][np.arange(20)[None,:]>=z['nw'][:,None]]=999
        z['phones'][np.arange(30)[None,:]>=z['n'][:,None]]=999
        np.testing.assert_allclose(a,f.basis(z,self.c))
        z['ordinal'][:]=1.
        z['word'][:]=0
        d=f.basis(z,self.c)
        assert np.all(b<=a+1.e-8) and np.all(d<=a+1.e-8)
    def test_training(self):
        x=f.basis(self.z,self.c);y=self.x.uniform(15,95,60);g=np.repeat(np.arange(6),10)
        obj,start,b=f.objective(x,x*.99,y,g)
        w=start+.4*self.x.normal(size=x.shape[1])
        val,grad=obj(w)
        e=self.x.normal(size=len(w));r=.00001
        self.assertAlmostEqual((obj(w+e*r)[0]-obj(w-e*r)[0])/(2*r),grad@e,places=4)
        self.assertEqual(len(w),len(b))
if __name__=='__main__':unittest.main()
