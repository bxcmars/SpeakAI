import unittest,torch,numpy as np
from data28 import chunk_order
from lora28 import Top,recombine
class Chunked(unittest.TestCase):
    def test_common_order(self):
        l=np.array([106,911,328,705,250,120,381,98,141,111,202,351,563,245,204]*3)
        buckets,restore=chunk_order(l)
        order=np.concatenate(buckets)
        np.testing.assert_array_equal(order[restore],np.arange(len(l)))
        allocation=sum(len(v)*max(l[v]) for v in buckets)
        self.assertTrue(all(len(v)*max(l[v])<=3200 for v in buckets))
        self.assertLess(allocation,.5*max(l)*len(l))
    def test_output_and_gradient(self):
        torch.manual_seed(123)
        sizes=np.array([230,71,39,68,80,113,155,127,74,45])
        pieces,indices=chunk_order(sizes)
        m=Top().to('cuda')
        lens=torch.as_tensor(sizes,device='cuda')
        x=torch.randn((len(sizes),max(sizes),768),device='cuda')
        pos=(torch.rand((len(sizes),10),device='cuda')*lens[:,None]).long()
        chunks=[(x[q,:max(sizes[q])],lens[q],pos[q]) for q in pieces]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=recombine(m,chunks,torch.as_tensor(indices,device='cuda'))
            with torch.no_grad():ref=m(x,lens,pos)
        self.assertTrue(torch.allclose(y,ref,atol=.035,rtol=.04))
        print('max/mean difference',float((y.detach()-ref).abs().max()),float((y.detach()-ref).abs().mean()))
        y.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
if __name__=='__main__':unittest.main()
