import unittest,torch,numpy as np
from evidence9 import PairHead
from extend22 import EvidenceHead,extend
class PathHead(unittest.TestCase):
    def test_expansion_preserves_original(self):
        torch.manual_seed(22)
        model=PairHead(attention=True).eval()
        extra=EvidenceHead(attention=True).eval()
        extra.import_original(model.state_dict())
        d=torch.randn(3,5,57)
        data=[torch.randint(39,(3,5)),torch.tensor([[0,0,1,1,2]]*3),d,torch.randn(3,5,7,1024),torch.randn(3,85),
                 torch.ones((3,5),dtype=torch.bool),torch.randn(3,5,1407),torch.randn(3,20,173)]
        with torch.inference_mode():
            first=model(*data)
            data[2]=torch.cat([d,torch.randn(3,5,51)],2)
            second=extra(*data)
            for v,w in zip(first,second):torch.testing.assert_close(v,w,atol=3e-5,rtol=1.e-4)
    def test_fold_local_center(self):
        e=EvidenceHead()
        d=dict(num=torch.cat([torch.ones((5,57)),torch.arange(5)[:,None].expand(5,51)],1),n=np.array([2,3]))
        e.center_new(d,np.array([0]))
        self.assertAlmostEqual(float(e.phone_mean[-1]),.5)
        self.assertAlmostEqual(float(e.phone_mean[4]),0.)
        self.assertTrue((e.phone_sig>0.).all())
if __name__=='__main__':unittest.main()
