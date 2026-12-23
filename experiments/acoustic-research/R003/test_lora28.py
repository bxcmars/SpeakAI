import unittest,torch
from lora28 import Top,indices,BASE,torch
import numpy as np
class Adapter(unittest.TestCase):
    def test_boundary_indices(self):
        p=torch.tensor([[0,2],[1,4]])
        n=torch.tensor([3,5])
        a=indices(p,n)
        self.assertEqual(a.tolist(),[[[0,0,0,1,2],[0,1,2,2,2]],[[0,0,1,2,3],[2,3,4,4,4]]])
    def test_compare(self):
        data=np.load(BASE/'hidden28_train.npz')
        original=np.load(BASE/'train.npz')
        lengths=data['lens'];n=data['n']
        ix=data['ix'];seq=data['seq'];ctx=original['ctx']
        off=lengths.cumsum()-lengths;ini=n.cumsum()-n
        pick=[0,3,11,19,41,71,131,245]
        x=torch.zeros(len(pick),max(lengths[pick]),768,device='cuda',dtype=torch.float16)
        pos=torch.zeros(len(pick),max(n[pick]),device='cuda',dtype=torch.long)
        for j,i in enumerate(pick):
            x[j,:lengths[i]]=torch.tensor(seq[off[i]:off[i]+lengths[i]])
            pos[j,:n[i]]=torch.tensor(ix[ini[i]:ini[i]+n[i]])
        lens=torch.as_tensor(lengths[pick],device='cuda')
        top=Top().cuda()
        with torch.autocast('cuda',dtype=torch.float16):out=top(x,lens,pos)
        d=[]
        for j,i in enumerate(pick):
            a=torch.tensor(ctx[ini[i]:ini[i]+n[i],6,:768],device='cuda')
            b=out[j,:n[i]]
            d.append((a-b).float().abs())
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                z=top(x[j:j+1,:lengths[i]],lens[j:j+1],pos[j:j+1])
            self.assertLess((b-z[0,:n[i]]).abs().mean().item(),.003)
        dif=torch.cat(d)
        print('hidden error',dif.mean().item(),dif.max().item(),flush=True)
        self.assertLess(dif.mean().item(),.005)
        self.assertLess(dif.max().item(),.10)
        self.assertEqual(sum(p.numel() for p in top.parameters() if p.requires_grad),49152)
        out.float().square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in top.parameters() if p.requires_grad))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in top.parameters() if p.requires_grad),0.)
if __name__=='__main__':unittest.main()
