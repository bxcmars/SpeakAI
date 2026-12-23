"""Expectations for the contextual phone/word/sentence head."""
import unittest
from pathlib import Path
import torch
import numpy as np
from grain import Grain
class TestGrain(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.n=13
        self.z=[torch.randint(1,25,(1,self.n)),torch.arange(self.n)[None,:]//3,torch.randn(1,self.n,57),torch.randn(1,self.n,6,768)]
        self.x=torch.randn(1,85)
    def inp(self,n,x,extra):
        ix=torch.arange(self.n+n).clamp_max(self.n-1)
        return [q[:,ix] for q in self.z]+[x,torch.arange(self.n+n)[None,:]<self.n,extra[:,ix] if extra is not None else None]
    def test_larger_encoder(self):
        torch.manual_seed(812)
        predicted=[]
        model=Grain(base_layers=5,base_width=1024).eval()
        self.z[3]=torch.randn(1,self.n,7,1024)
        for n in (0,7):
            vals=model(*self.inp(n,self.x,None))
            predicted.append(vals[0])
            self.assertTrue(torch.isfinite(vals[0]).all())
        torch.testing.assert_close(*predicted,atol=2e-5,rtol=2e-5)
    def test_padding_and_metadata_invariance(self):
        for size in (0,50):
            m=Grain(zip_dim=size).eval()
            ext=torch.randn(1,self.n,size) if size else None
            x=self.x.clone()
            x[:,10]=-100.
            a=m(*self.inp(0,self.x,ext))
            b=m(*self.inp(15,x,ext))
            self.assertEqual(tuple(a[0].shape),(1,5))
            self.assertEqual(tuple(a[1].shape),(1,20))
            self.assertEqual(tuple(a[2].shape),(1,self.n,3))
            self.assertEqual(tuple(a[3].shape),(1,20,4))
            for i,(v,w) in enumerate(zip(a,b)):
                if i==2:w=w[:,:self.n]
                torch.testing.assert_close(v,w,atol=2e-5,rtol=2e-5)
            sum(t.float().square().mean() for t in a).backward()
            for p in m.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
if __name__=='__main__':unittest.main()
