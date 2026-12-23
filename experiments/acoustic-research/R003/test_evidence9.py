"""Counterfactual tests for same-phone supervision and padded pooling."""
import unittest,torch
from evidence9 import PairHead,within_phone,group_gap
class DifferentiableEvidence(unittest.TestCase):
    def test_phone_contrast(self):
        tar=torch.tensor([[1,1,1],[1,1,1]])
        mask=torch.ones_like(tar,dtype=torch.bool)
        votes=torch.tensor([[[1,0,0]]*3,[[0,0,1]]*3],dtype=torch.float32)
        p=torch.tensor([[3.]*3,[-3.]*3])
        sp=torch.tensor([1,2])
        self.assertLess(within_phone(p,tar,votes,mask,sp),within_phone(-p,tar,votes,mask,sp))
        self.assertEqual(within_phone(p,tar,votes,mask,sp*0),0.)
        self.assertEqual(within_phone(p,tar+sp[:,None],votes,mask,sp),0.)
        self.assertEqual(within_phone(p,tar,votes,~mask,sp),0.)
    def test_change(self):
        labels=torch.tensor([.2,.6,-.6,.1])
        s=torch.tensor([2,2,7,7])
        self.assertLess(group_gap(labels+.2,labels,s),1.e-6)
        self.assertGreater(group_gap(-labels,labels,s),.1)
    def test_padding(self):
        torch.set_num_threads(1)
        torch.manual_seed(43)
        m=PairHead().eval()
        n=11
        fields=[torch.randint(39,(1,n)),torch.arange(n)[None,:]//3,torch.randn(1,n,57),torch.randn(1,n,7,1024),
            torch.randn(1,85),torch.ones(1,n,dtype=torch.bool),torch.randn(1,n,1407),torch.randn(1,20,173)]
        def pad(x):
            shape=list(x.shape);shape[1]=4
            return torch.cat([x,torch.zeros(shape,dtype=x.dtype)],1)
        altered=[x if j in (4,7) else pad(x) for j,x in enumerate(fields)]
        altered[4]=fields[4].clone();altered[4][:,10]=500
        altered[-1]=fields[-1].clone();altered[-1][:,:,4]=500;altered[-1][:,4:,:]=-200
        with torch.no_grad():
            a=m(*fields);b=m(*altered)
            for j,(u,v) in enumerate(zip(a,b)):
                self.assertTrue(torch.isfinite(v).all())
                if j in (2,5,6):v=v[:,:n]
                if j in (1,3):u=u[:,:4];v=v[:,:4]
                torch.testing.assert_close(u,v,atol=1e-5,rtol=1.e-5)
if __name__=='__main__':unittest.main()
