import unittest,numpy as np,torch
from mixed17 import extra_pad,restore
class BatchTests(unittest.TestCase):
    def test_pad_phones_only(self):
        a=[torch.ones((2,7,4)) for _ in range(8)]
        a[5]=torch.ones((2,7),dtype=torch.bool)
        out=extra_pad(a,13)
        for k,x in enumerate(out):
            if k in (4,7):self.assertIs(x,a[k])
            else:
                self.assertEqual(x.shape[1],20)
                self.assertTrue(torch.equal(x[:,:7],a[k]))
                self.assertFalse(x[:,7:].any())
                self.assertEqual(x.dtype,a[k].dtype)
                self.assertEqual(a[k].shape[1],7)
    def test_reject_duplicate_or_missing(self):
        self.assertTrue(np.array_equal(restore([2,1,0],[1.,2.,3.],3),[3.,2.,1.]))
        for a,b in [([0,0,2],[1,2,3]),([0,1],[1,2]),([0,1,2],[0,1,float('nan')]),([0,1,3],[1,2,3])]:
            with self.assertRaises(ValueError):restore(a,b,3)
if __name__=='__main__': unittest.main()
