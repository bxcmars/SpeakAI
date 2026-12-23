"""Quantify locally unsupported words. Distribution on real votes and constructed gaps is separated."""
import torch
from torch import nn
from torch.nn import functional as F
class Span(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(143))
        self.register_buffer("scale",torch.ones(143))
        keep=torch.ones(143)
        keep[[4,28,29]]=0.
        self.register_buffer('filters',keep)
        self.local=nn.Sequential(nn.Dropout(.08),nn.Linear(143,64),nn.LayerNorm(64),nn.GELU())
        self.context=nn.Conv1d(64,64,3,padding=1)
        self.past=nn.Conv1d(64,64,3,padding=1)
        self.last=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,32),nn.GELU(),nn.Dropout(.18),nn.Linear(32,6))
    def forward(self,x,mask):
        m=mask[:,:,None]
        v=((x-self.center)/self.scale).clamp(-7,7)*self.filters
        seq=self.local(v)*m
        h=F.gelu(self.context(seq.transpose(1,2)))*mask[:,None,:]
        y=self.past(h).transpose(1,2)
        return self.last((seq+y)*m)*m
def bundle(x,n):
    ix=torch.arange(int(n.max()),device=n.device)[None,:]
    valid=ix<n[:,None]
    source=((n.cumsum(0)-n)[:,None]+ix)*valid.long()
    return x[source],valid,source
def run_model(model,x,n):
    y,m,_=bundle(x,n)
    with torch.inference_mode():return model(y,m).sigmoid()[m]
