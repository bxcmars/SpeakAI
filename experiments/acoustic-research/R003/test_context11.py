import torch,unittest
from context11 import ContextHead,leave_self_out
class ContextTest(unittest.TestCase):
    def test_outside_training_inaccessible(self):
        y=torch.tensor([[1.,2.],[3.,4.],[2.,5.],[999.,999.]])
        s=torch.tensor([0,0,0,2]);t=torch.tensor([0,1,2])
        m=leave_self_out(y,s,t)
        self.assertTrue(torch.isnan(m[3]).all())
        torch.testing.assert_close(m[t],torch.tensor([[2.5,4.5],[1.5,3.5],[2.,3.]]))
        y[3]*=50
        torch.testing.assert_close(m[t],leave_self_out(y,s,t)[t])
        with self.assertRaises(ValueError):leave_self_out(y,s,torch.tensor([0,1,3]))
    def test_no_padding_or_metadata(self):
        torch.manual_seed(9);torch.set_num_threads(1)
        net=ContextHead(attention=True).eval()
        b,l=2,13
        inputs=[torch.randint(39,(b,l)),torch.arange(l)[None,:].expand(b,-1)//3,torch.randn(b,l,57),torch.randn(b,l,7,1024),
            torch.randn(b,85),torch.ones(b,l,dtype=torch.bool),torch.randn(b,l,1407),torch.randn(b,20,173)]
        with torch.no_grad():
            a=net(*inputs)
            self.assertEqual(len(a),9)
            self.assertTrue(torch.isfinite(a[0]).all())
            torch.testing.assert_close(a[0][:,:4],a[7]+a[8])
            inputs[4][:,10]=700
            inputs[7][:,:,4]=-700
            inputs[7][:,5:]=800
            def pad(t):return torch.cat([t,t.new_zeros((b,6,*t.shape[2:]))],1)
            c=net(*[pad(t) if i not in (4,7) else t for i,t in enumerate(inputs)])
            for h in (0,4,7,8):torch.testing.assert_close(a[h],c[h],atol=2.e-5,rtol=2.e-5)
            v=net(*[t[:1] for t in inputs])
            torch.testing.assert_close(a[0][:1],v[0],atol=2.e-5,rtol=2.e-5)
if __name__=='__main__':unittest.main()
