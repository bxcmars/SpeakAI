import torch
from torch.nn import functional as F
def multi(severity,votes,wi,mask):
    # Localized human supervision for whether a word contains a severely wrong phone.
    group=(wi[:,:,None]==torch.arange(20,device=wi.device)[None,None,:])&mask[:,:,None]
    matches=(votes.sum(-1)>.95)&mask
    wrong=((votes[:,:,0]>=.59)[:,:,None]&group).any(1)
    trusted=(~group|matches[:,:,None]).all(1)&group.any(1)
    valid=wrong|trusted
    highest=severity[:,:,None].masked_fill(~group|~matches[:,:,None],-30.).amax(1)
    value=F.binary_cross_entropy_with_logits(1.3*highest,wrong.float(),reduction='none')
    return (value*(1+.8*wrong)*valid).sum(1)/valid.sum(1).clamp_min(1)
def matched(words,logit,severity,ix,phone,valid):
    ids=torch.arange(len(ix),device=ix.device)
    r,s=logit[ids,ix,1].chunk(2)
    q,h=words[ids,ix].chunk(2)
    a,b=severity.gather(1,phone).chunk(2)
    position=(F.softplus(1.8-a+b)*valid).sum()/valid.sum().clamp_min(1.)
    return F.softplus(2.2-r+s).mean()+.28*F.softplus(1.3+q-h).mean()+.60*position
