"""Loss must use human change, never penalize a correctly predicted change."""
import unittest,torch
from focus10 import adverse,lexical_gap,tied_targets
class SupervisedDifferences(unittest.TestCase):
    def test_low(self):
        y=torch.tensor([25.,35.,40.,51.,82.])
        yp=y+8.
        self.assertTrue((adverse(yp,y)[:2]>0).all())
        self.assertTrue((adverse(yp,y)[2:]==0).all())
        self.assertTrue((adverse(y-8.,y)[:2]==0).all())
        self.assertTrue((adverse(y-8.,y)[2:4]>0).all())
        self.assertEqual(adverse(y,y).sum(),0.)
    def test_gap(self):
        y=torch.tensor([[.2,.1],[.9,.4],[0.,0.]])
        ids=torch.tensor([[2,5],[2,3],[2,5]])
        m=torch.tensor([[True,True],[True,True],[True,False]])
        sp=torch.tensor([1,1,3])
        self.assertLess(lexical_gap(y+.4,y,ids,m,sp),1e-5)
        self.assertGreater(lexical_gap(-y,y,ids,m,sp),.5)
        self.assertEqual(lexical_gap(-y,y,ids,m,sp+torch.arange(3)),0.)
        self.assertEqual(lexical_gap(-y,y,ids,~m,sp),0.)
        self.assertEqual(lexical_gap(-y,y,ids+torch.arange(3)[:,None]*10,m,sp),0.)
    def test_same_recording(self):
        a=torch.tensor([[1,1]])
        m=torch.ones_like(a,dtype=torch.bool)
        y=torch.tensor([[1.,-1.]])
        self.assertEqual(lexical_gap(-y,y,a,m,torch.tensor([1])),0.)
    def test_grad(self):
        y=torch.tensor([[0.],[1.]])
        pred=(y*-1.).requires_grad_(True)
        lexical_gap(pred,y,torch.ones_like(y).long(),y>=0,torch.tensor([5,5])).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad[0].item(),0)
        self.assertLess(pred.grad[1].item(),0)
    def test_zero_gap(self):
        y=torch.tensor([0.,-.2,.7,.4])
        sp=torch.tensor([3,3,3,7])
        self.assertLess(tied_targets(y+.6,y,sp),1e-6)
        self.assertGreater(tied_targets(y*.4,y,sp),.05)
if __name__=='__main__':unittest.main()
