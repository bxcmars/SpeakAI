import numpy as np,itertools,unittest
from test_gop22 import brute
from insert30 import insert_paths,multiplicity,encode_gaps,per_word
from scipy.special import logsumexp
class TestInsert(unittest.TestCase):
    def test_sum_and_repeats(self):
        for t in range(1,7):
            x=np.random.default_rng(t).normal(size=(t,3));x=x-logsumexp(x,axis=1,keepdims=True)
            for a in [[0],[0,1],[1,1],[1,1,0],[0,1,1,1]]:
                y=np.array(a)
                orig,alt,peak=insert_paths(x,y,2,2)
                self.assertAlmostEqual(orig,brute(x,a,2),8)
                seq=set()
                for gap in range(len(a)+1):
                    for k in [0,1]:
                        q=a[:gap]+[k]+a[gap:]
                        self.assertAlmostEqual(brute(x,q,2),alt[gap,k],8)
                        seq.add(tuple(q))
                expected=logsumexp([brute(x,s,2) for s in seq])
                got=logsumexp(alt-np.log(multiplicity(y,2)))
                self.assertAlmostEqual(got,expected,8)
    def test_evidence(self):
        q=np.random.default_rng(333).normal(size=(30,43))
        y=np.array([0,1,2,2,4,8,3]);wi=np.array([0,0,1,2,2,2,2])
        a=encode_gaps(q,y)
        self.assertEqual(a.shape,(8,51))
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.allclose(a,encode_gaps(q+np.arange(30)[:,None],y),atol=1.e-5))
        b=per_word(a,wi)
        self.assertEqual(b.shape,(3,153))
        np.testing.assert_allclose(b[1,:51],a[2]);np.testing.assert_allclose(b[1,51:102],a[3])
        self.assertFalse(b[1,102:].any())
        self.assertTrue(np.isfinite(encode_gaps(q[:4],y)).all())
    def test_specific_gap(self):
        q=np.full((7,43),-20.)
        q[np.arange(7),[40,0,40,3,40,1,40]]=0.
        a=encode_gaps(q,np.array([0,1]))
        self.assertEqual(int(a[:,0].argmax()),1)
        self.assertGreater(a[1,0],15)
        self.assertEqual(a[1,12:].argmax(),3)
if __name__=='__main__':unittest.main()
