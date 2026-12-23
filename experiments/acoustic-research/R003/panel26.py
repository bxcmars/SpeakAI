"""Exchangeable within-utterance word distributions. No cross-record rater identity assumed."""
import torch
from torch import nn
import torch.nn.functional as F
def labels_from_raters(scores,mask):
    mask=mask[:,:,None]
    bad=(scores<4)&mask
    mild=(scores>=4)&(scores<7)&mask
    good=(scores>=7)&mask
    words=torch.stack((bad,mild,good),-1).float().mean(2)
    pair=(bad[:,:,None,:]&bad[:,None,:,:]).float().mean(-1)
    count=bad.sum(1)
    warning=mild.any(1)
    states=torch.stack([count==0,(count==1)&~warning,(count==1)&warning,count>=2],-1).float().mean(1)
    return words,pair,states
def exclusive(x):
    left=torch.cat((torch.ones_like(x[:,:1]),x[:,:-1]),1).cumprod(1)
    right=torch.cat((torch.ones_like(x[:,:1]),x[:,1:].flip(1)),1).cumprod(1).flip(1)
    return left*right
def distribution(logits,valid):
    with torch.autocast(device_type=logits.device.type,enabled=False):
        p=logits.float().softmax(-1)*valid[:,:,None,None]
        b,mild=p[...,0],p[...,1]
        ok=1.-b
        fine=(ok-mild).clamp(0.,1.)
        g0=ok.prod(1)
        g1=(b*exclusive(ok)).sum(1)
        pure=(b*exclusive(fine)).sum(1)
        g=torch.stack((g0,pure,g1-pure,1.-g0-g1),-1).mean(1).clamp(0.,1.)
        pair=torch.bmm(b,b.transpose(1,2))/b.shape[2]
        return p.mean(2),pair,g
def penalty(pred,gold,mask):
    w,t,g=pred
    y,a,u=gold
    pairs=mask[:,:,None]&mask[:,None,:]&torch.ones((t.shape[1],t.shape[1]),device=t.device,dtype=torch.bool).triu(diagonal=1)
    # Joint scores are evaluated only for distinct word positions.
    ll=lambda x:torch.log(x+1.e-6)
    hit=-(y*ll(w)).sum(-1)
    loss_w=(hit*mask).sum(1)/mask.sum(1).clamp_min(1)
    gain=-(a*ll(t)+(1-a)*ll(1-t.clamp(max=1.)))
    loss_pair=(gain*pairs).sum((1,2))/pairs.sum((1,2)).clamp_min(1)
    loss_sent=-(u*ll(g)).sum(1)
    return .54*loss_w+1.1*loss_pair+.58*loss_sent
class Panel(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(d,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,15))
        self.residual=nn.Linear(4,5,bias=False)
        nn.init.zeros_(self.residual.weight)
    def forward(self,x,valid):
        v=self.head(x).view(*x.shape[:2],5,3)
        terms=distribution(v,valid)
        return self.residual(terms[-1]).float(),terms
