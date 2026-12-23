import unittest, numpy as np,itertools
from gop22 import paths,features
def brute(x,target,blank):
    p=0.
    for seq in itertools.product(range(x.shape[1]),repeat=len(x)):
        collapsed=[k for i,k in enumerate(seq) if k!=blank and (not i or k!=seq[i-1])]
        if collapsed==list(target):
            p+=np.exp(sum(x[t,k] for t,k in enumerate(seq)))
    return np.log(p) if p else -np.inf
class GOP(unittest.TestCase):
    def test_against_exhaustive_paths(self):
        for n in range(1,7):
            for sym in ([1],[0,1],[0,0],[0,1,0],[1,1,0]):
                x=np.random.default_rng(112+n).normal(size=(n,3))
                lp=x-np.log(np.exp(x).sum(1,keepdims=True))
                canon,alt,omit,peak=paths(lp,np.array(sym),2,2)
                self.assertAlmostEqual(canon,brute(lp,sym,2),places=8)
                for i in range(len(sym)):
                    for k in range(2):
                        self.assertAlmostEqual(alt[i,k],brute(lp,sym[:i]+[k]+sym[i+1:],2),places=8)
                    self.assertAlmostEqual(omit[i],brute(lp,sym[:i]+sym[i+1:],2),places=8)
    def test_features_finite_and_shift_invariant(self):
        x=np.random.default_rng(341).normal(size=(15,43));tar=np.array([1,1,7,19,24])
        a=features(x,tar)
        self.assertEqual(a.shape[0],len(tar))
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.allclose(a,features(x+np.arange(15)[:,None]*30,tar),atol=2e-6))
        self.assertTrue(np.isfinite(features(x[:3],tar)).all())
    def test_invalid(self):
        for x,y in [(np.ones((8,2)),[1]),(np.ones((18,43)),[44]),(np.ones((18,43)),[]),(np.full((18,43),np.nan),[1])]:
            with self.assertRaises(ValueError):features(x,np.asarray(y))
if __name__=='__main__':unittest.main()
