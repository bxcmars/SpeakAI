import torch,unittest,numpy as np
from diff12 import paired_batches,difference
class Matched(unittest.TestCase):
    def test_order(self):
        ids=np.arange(400);sp=ids//20;y=np.sin(ids)
        for k in (0,1):
            rows=paired_batches(ids,sp,y,np.random.default_rng(701),k)
            self.assertEqual((len(rows),len(rows[0])),(10,40))
            self.assertTrue(np.array_equal(np.sort(np.concatenate(rows)),ids))
            for batch in rows:
                groups=batch.reshape(-1,4)
                self.assertTrue((sp[groups]==sp[groups[:,0,None]]).all())
    def test_fraction(self):
        sp=torch.tensor([0,0,0,2,3,4])
        y=torch.tensor([.2,.24,1.,.1,.8,.9])
        bad=y.clone();bad[1]+=.7
        self.assertLess(difference(y,y,sp),.00001)
        self.assertGreater(difference(bad,y,sp),.4)
        self.assertGreater(difference(y*0,y,sp),.06)
        self.assertLess(difference(y+.3,y,sp),.00001)
        self.assertEqual(difference(bad,y,torch.arange(len(y))),0)
        pred=(y*0).requires_grad_(True)
        difference(pred,y,sp).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertLess(pred.grad[2],0.)
if __name__=='__main__':unittest.main()
