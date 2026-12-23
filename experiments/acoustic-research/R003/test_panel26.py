import torch,unittest,itertools
from panel26 import distribution,labels_from_raters,penalty
class PanelTest(unittest.TestCase):
    def test_by_rater_before_majority(self):
        # Both judges flag 2 words but majority pairs need not coincide.
        v=torch.tensor([[[3,7,2,10,3],[2,3,10,3,8],[8,3,3,3,1],[0,0,0,0,0]]])
        valid=torch.tensor([[True,True,True,False]])
        word,pair,state=labels_from_raters(v,valid)
        torch.testing.assert_close(state,torch.tensor([[0.,0.,0.,1.]]))
        torch.testing.assert_close(pair[0,0,:],torch.tensor([.6,.2,.4,0.]))
        for a,b in zip((word,pair,state),labels_from_raters(v[:,:,[4,0,2,1,3]],valid)):torch.testing.assert_close(a,b)
    def test_all_paths(self):
        torch.manual_seed(18)
        v=torch.randn(1,5,5,3,requires_grad=True)
        valid=torch.tensor([[True,True,True,False,False]])
        word,pair,g=distribution(v,valid)
        a=v.softmax(-1)[0]
        b=torch.zeros(4)
        for states in itertools.product(range(3),repeat=3):
            n=states.count(0)
            k=0 if n==0 else (3 if n>=2 else (2 if 1 in states else 1))
            b[k]+=(a[0,:,states[0]]*a[1,:,states[1]]*a[2,:,states[2]]).mean()
        torch.testing.assert_close(g[0],b)
        self.assertFalse(pair[0,3,:].any())
        torch.testing.assert_close(pair[0,0,1],(a[0,:,0]*a[1,:,0]).mean())
        votes=torch.randint(11,(1,5,5))
        loss=penalty((word,pair,g),labels_from_raters(votes,valid),valid)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(v.grad).all() and not v.grad[0,3:].any())
    def test_deterministic(self):
        v=torch.tensor([[[0,0,8,10,10],[1,6,2,9,10]]])
        m=torch.ones(1,2,dtype=torch.bool)
        word,pair,state=labels_from_raters(v,m)
        torch.testing.assert_close(state,torch.tensor([[.4,.2,.2,.2]]))
        one=torch.nn.functional.one_hot((v>=4).long()+(v>=7).long(),3).float()
        xx,pp,gg=distribution(one*100.,m)
        torch.testing.assert_close(gg,state)
        self.assertTrue(torch.isfinite(penalty((xx,pp,gg),(word,pair,state),m)).all())
if __name__=='__main__':unittest.main()
