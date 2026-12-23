import unittest,torch
from rubric16 import Rubric,groups,reference_means
class TestEvidence(unittest.TestCase):
    def test_count(self):
        v=torch.tensor([[1,1,1,0]]*5,dtype=torch.bool)
        a=torch.zeros(5,4,5)
        a[1,1,2]=.6
        a[2,0,1]=.8
        a[3,:2,1]=1.
        a[4,:,1]=.6
        a[:,3,1]=.9
        a[0,1,1]=.4
        self.assertEqual(groups(a,v).tolist(),[0,1,2,3,4])
    def test_only_train(self):
        t=torch.arange(10);g=torch.arange(12)%5
        y=torch.randn(12,5)
        base=reference_means(y,g,t)
        y[-2:]*=100.
        torch.testing.assert_close(base,reference_means(y,g,t))
        with self.assertRaises(ValueError):reference_means(y,g,t[:4])
    def test_expected(self):
        torch.set_num_threads(1);torch.manual_seed(32)
        model=Rubric(attention=True).eval();b=3;l=12
        a=[torch.randint(39,(b,l)),torch.arange(l)[None,:].expand(b,-1)//3,torch.randn(b,l,57),torch.randn(b,l,7,1024),
            torch.randn(b,85),torch.ones(b,l,dtype=torch.bool),torch.randn(b,l,1407),torch.randn(b,20,173)]
        with torch.no_grad():
            p=model(*a)
            expected=(p[7].softmax(-1)[:,:,None]*p[8]).sum(1)
            torch.testing.assert_close(expected,p[0][:,:4])
            a[4][:,10]+=10000
            a[-1][:,:,4]=88.
            a[-1][:,4:]=-99.
            q=model(*a)
            torch.testing.assert_close(q[0],p[0])
if __name__=='__main__':unittest.main()
