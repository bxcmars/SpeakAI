"""Supervise the empirical distributions of five ratings instead of synthetic severity bins."""
from grain import Grain
import torch
from torch import nn
def ordered_targets(v):
    steps=torch.arange(10,device=v.device,dtype=v.dtype)
    return (v[:,:4,:,None]/10-steps).clamp(0,1).mean(2)
def iso_mean(prob):
    return (prob.sum(-1)*10-75)/20
class Ordered(Grain):
    def __init__(self,mixture=.35,**kwargs):
        super().__init__(**kwargs)
        self.head[-1]=nn.Linear(128,45)
        self.mixture=mixture
    def outputs(self,*args):
        z,w,ph,o=super().forward(*args)
        a=z[:,5:].reshape(len(z),4,10)
        m=iso_mean(a.sigmoid())
        grade=torch.cat([z[:,:4]*(1-self.mixture)+m*self.mixture,z[:,4:5]],dim=1)
        return grade,w,ph,o,a
    def forward(self,*args):
        return self.outputs(*args)[:4]

