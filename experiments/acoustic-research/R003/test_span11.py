import torch,unittest
from span11 import Span
class MissingEvidence(unittest.TestCase):
    def test_span(self):
        torch.manual_seed(99);torch.set_num_threads(1)
        m=Span().eval()
        x=torch.randn(2,6,143)
        mask=torch.ones(2,6,dtype=torch.bool)
        with torch.no_grad():
            a=m(x,mask)
            b=x.clone()
            b[:,:,[4,28,29]]=87.
            probe=torch.cat([b,torch.randn(2,5,143)],dim=1)
            valid=torch.cat([mask,torch.zeros(2,5,dtype=torch.bool)],dim=1)
            c=m(probe,valid)
            self.assertEqual(tuple(a.shape),(2,6,6))
            torch.testing.assert_close(a,c[:,:6],atol=2e-5,rtol=2e-5)
            torch.testing.assert_close(a[:1],m(x[:1],mask[:1]),atol=2e-5,rtol=2e-5)
if __name__=='__main__':unittest.main()
