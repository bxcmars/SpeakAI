import unittest
import torch,numpy as np
import data9 as q
from extra30 import ExtraHead,extend,targets
class AddedSound(unittest.TestCase):
    def test_rater_votes(self):
        gold=targets()
        self.assertEqual(gold.shape,(15849,6))
        self.assertEqual(int((gold[:,0]>.1).sum()),950)
        self.assertTrue(np.allclose(gold[:,0],gold[:,4]+gold[:,5]))
        self.assertTrue(np.allclose(gold[:,1].sum(),90/5))
        self.assertTrue(np.allclose(gold[:,3].sum(),916/5))
    def test_initial_identity(self):
        q.DEVICE='cpu'
        torch.manual_seed(184)
        d=q.load('train')
        orig=q.model_for(q.BASE/'e2/fold0.pt').cpu().eval()
        m=ExtraHead(center=.45,attention=True,branch=True)
        m.import_original(orig.state_dict())
        full=extend(d,False)
        m.center_new(full,np.arange(2000));m.eval()
        ix=np.array([13,145,179,180,590,14,600])
        a,_=q.batch(d,ix);b,ids=q.batch(full,ix)
        orig_pred=orig(*a);new=m(*b)
        self.assertEqual(len(new),8)
        for x,y in zip(orig_pred,new):torch.testing.assert_close(x,y,rtol=1.e-5,atol=1.e-5)
        self.assertEqual(new[-1].shape,(len(ix),20,6))
        self.assertTrue(torch.isfinite(new[-1]).all())
        new[-1].sum().backward()
        self.assertTrue(m.special[0].weight.grad.abs().max()>0)
if __name__=='__main__':unittest.main()
