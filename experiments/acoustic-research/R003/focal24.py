"""Per-recording expert evidence, robust to panel permutation. No identity input."""
import torch
from torch.nn import functional as F
def bins(scores):return torch.arange(25.,100.,10.,device=scores.device)
def targets(human):
    return (human[:,:,None]<bins(human)[None,None,:]).float().mean(1)
def ordinal(accuracy,truth):
    pred=(bins(accuracy)[None,:]-accuracy[:,None])/7.5
    return F.binary_cross_entropy_with_logits(pred,truth,reduction='none').mean(1)
def risk(pred,true,n):
    # Focus on relatively complete low recordings and also protect nearby mid-range judgments.
    e=(pred-true)/20.
    over=(e-.15).clamp_min(0.)
    under=(-e-.25).clamp_min(0.)
    return ((true<40)&(n<=2))*(over+.3*over.square())+.55*((true>=40)&(true<60)&(n>=3))*(under+.2*under.square())
def local(logit,word,keep):
    bad=(word[:,:,1]>=.59)&keep
    good=(word[:,:,3]<=.21)&keep
    comp=bad[:,:,None]&good[:,None,:]
    diff=logit[:,:,None]-logit[:,None,:]
    cost=F.softplus(2.4-diff)
    return (cost*comp).sum((1,2))/comp.sum((1,2)).clamp_min(1)
