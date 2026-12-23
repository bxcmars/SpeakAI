import torch,unittest,numpy as np
from encoder32 import load_data,tensors,LastFour,heads,form,Difference
class Same(torch.nn.Module):pass
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=load_data('train')
    def check(self,mode):
        top=LastFour(mode).cuda()
        stage=heads(0)
        d=self.d
        a=np.array([0,17,23,44,170,28])
        x,l,ix,u,_=tensors(d,a)
        base=Difference()
        z=base.paired(top,x,l,ix,u,key='test',remember=True)
        norm=z.float()
        with torch.no_grad():
            one=top(x[:1,:l[0]],l[:1],ix[:1])
            diff_single=(one-u[3][:1,:,3:5]).abs()[u[5][:1]]
            self.assertLess(diff_single.mean().item(),.005)
            self.assertLess(diff_single.max().item(),.12)
            self.assertTrue(torch.equal(base.paired(top,x,l,ix,u,key='test'),z))
        original=u[3][:,:,3:5]
        diff=abs(norm-original.float())[u[5]]
        print(mode,'params',sum(p.numel() for p in top.parameters() if p.requires_grad),'hidden',diff.mean().item(),diff.max().item(),flush=True)
        self.assertLess(diff.mean().item(),.005)
        self.assertLess(diff.max().item(),.12)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=stage[0](*form(u,z));orig=stage[0](*u)
        self.assertLess((h[0]-orig[0]).abs().max().item(),.025)
        loss=h[0].square().mean()+h[1].abs().mean()
        loss.backward()
        grad=[p.grad for p in top.parameters() if p.requires_grad]
        self.assertTrue(grad and all(g is not None and torch.isfinite(g).all() for g in grad))
        self.assertGreater(sum(g.abs().max().item() for g in grad),0.)
        self.assertFalse(any(p.grad is not None for p in stage[0].parameters()))
    def test_no_change_lora(self):self.check('lora')
    def test_no_change_thaw(self):self.check('thaw')
if __name__=='__main__':unittest.main()
