"""Invariance penalty for a known acoustic transformation. Only source labels are human."""
import torch
def consistency(real,altered,phones,words,couple):
    def anchor(t):
        return t.detach()+couple*(t-t.detach())
    a,b,c,d=[anchor(t) for t in real]
    q,r,s,t=altered
    def robust(z):return 2*(torch.sqrt(1+z.square())-1)
    sent=robust(q-a)
    err=sent[:,0]+.65*sent[:,1]+.15*(sent[:,2]+sent[:,3])+.08*sent[:,4]
    local=robust(r-b)+.18*robust(t-d).mean(-1)
    ph=(s.softmax(-1)-c.softmax(-1)).square().sum(-1)
    return err+.4*(local*words).sum(1)/words.sum(1).clamp_min(1)+.25*(ph*phones).sum(1)/phones.sum(1).clamp_min(1)
