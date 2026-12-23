import unittest,torch
from align_loss import consistency
class TestPairs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8119)
        self.z=[torch.randn(*s,requires_grad=True) for s in ((2,5),(2,20),(2,15,3),(2,20,4))]
        self.mask=torch.arange(15)[None,:]<torch.tensor([[8],[14]])
        self.words=torch.arange(20)[None,:]<torch.tensor([[4],[5]])
        self.v=[a.detach().clone().requires_grad_() for a in self.z]
    def test_pair_ignores_padding(self):
        with torch.no_grad():
            self.v[1][~self.words]+=19
            self.v[2][~self.mask]-=10
            self.v[3][~self.words]+=40
        q=consistency(self.z,self.v,self.mask,self.words,0.)
        self.assertTrue(torch.all(q==0))
    def test_anchor_and_gradient(self):
        with torch.no_grad():self.v[0][0,0]+=1
        q=consistency(self.z,self.v,self.mask,self.words,0.)
        self.assertGreater(float(q.detach()[0]),.1)
        self.assertEqual(float(q.detach()[1]),0.)
        q.sum().backward()
        self.assertTrue(self.z[0].grad is None or (self.z[0].grad==0).all())
        self.assertGreater(self.v[0].grad[0,0].item(),0.)
    def test_symmetric_regularization(self):
        with torch.no_grad():self.v[0][1,0]-=.4
        q=consistency(self.z,self.v,self.mask,self.words,1.)
        q.sum().backward()
        torch.testing.assert_close(self.z[0].grad,-self.v[0].grad)
if __name__=='__main__':unittest.main()
