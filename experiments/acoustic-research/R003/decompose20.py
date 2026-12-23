"""Training-only speaker linkage. Inference is a pure function of one utterance."""
import numpy as np,torch
from evidence9 import PairHead, F,nn
def baseline_targets(y,sp,train):
    z=np.full_like(y,np.nan,dtype=np.float32)
    if len(set(train))!=len(train) or not np.isfinite(y[train]).all():raise ValueError('Bad training rows')
    for ident in np.unique(sp[train]):
        sel=train[sp[train]==ident]
        if len(sel)<2:raise ValueError('Need a second human rating of this speaker, on another clip')
        vals=y[sel].astype(float)
        z[sel]=(vals.sum(0)-vals)/(len(sel)-1)
    return z
def paired_contrast(p,y,sp):
    delta=y[:,None]-y[None,:]
    pred=p[:,None]-p[None,:]
    valid=(sp[:,None]==sp[None,:])&(delta.abs()>=.49999)
    penalize=F.softplus((.45*delta.abs().clamp_max(1.2)-pred*delta.sign())*4)/4.
    return (penalize*valid).sum()/valid.sum().clamp_min(1)
class SplitHead(nn.Module):
    def __init__(self,base,width=519):
        super().__init__()
        self.base=base
        self.change=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,4))
        nn.init.zeros_(self.change[-1].weight)
        nn.init.zeros_(self.change[-1].bias)
        self.split=None
    def forward(self,x):
        g=self.base(x).float()
        diff=self.change(x).float()
        if self.training:self.split=(g[:,:4],diff)
        return torch.cat((g[:,:4]+diff,g[:,4:]),1)
class SpeakerFree(PairHead):
    def __init__(self,**cfg):
        super().__init__(**cfg)
        self.sent_net=SplitHead(self.sent_net,self.sent_net[0].in_features)
    def absorb(self,weights):
        table={k.replace('sent_net.','sent_net.base.'):v for k,v in weights.items()}
        res=self.load_state_dict(table,strict=False)
        assert not res.unexpected_keys and all(k.startswith('sent_net.change.') for k in res.missing_keys)
    def forward(self,*args):
        z=super().forward(*args)
        if not self.training:return z
        stable,delta=self.sent_net.split
        self.sent_net.split=None
        return (*z,stable,delta)
