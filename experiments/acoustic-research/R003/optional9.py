"""Acoustic evidence with optional reference phones. A frame cannot support multiple target phones.
All monotone partial alignments compete, including those omitting whole words. No ASR transcript.
"""
import numpy as np
from phone_margin import ipa_sets
def lattice(w):
    t,n=w.shape
    z=np.ones((t+1,n+1),dtype=np.float64)
    for j in range(n):z[1:,j+1]=z[1:,j]+np.cumsum(w[:,j]*z[:-1,j])
    return z
def soft_match(w,beg,end):
    beg=np.asarray(beg,int);end=np.asarray(end,int)
    if w.ndim!=2 or w.min()<0 or not np.isfinite(w).all():raise ValueError('evidence')
    f=lattice(w)
    r=lattice(w[::-1,::-1])[::-1,::-1]
    z=f[-1,-1]
    if not np.isfinite(z):raise ValueError('unsupported length')
    m=f[:-1,:-1]*w*r[1:,1:]/z
    # Exclude all target positions from beg through end-1. Partition by the first
    # frame used after that span, including the case of no subsequent matches.
    none=f[-1,beg]/z+(f[:-1,beg]*(r[:-1,end]-r[1:,end])/z).sum(0)
    return m,none.clip(0,1)
def activity(logits,tar,wi,kind):
    x=np.asarray(logits,dtype=np.float64)
    n=len(tar)
    if n>100 or len(x)>2500 or not n:raise ValueError('short prompts only')
    if kind=='hub':
        score=x[:,tar];scale=.64;blank=40
    elif kind=='zip':
        aliases=ipa_sets()
        score=np.column_stack([x[:,list(aliases[t])].max(1) for t in tar])
        scale=1.;blank=0
    else:raise ValueError(kind)
    # Compare against each competing acoustic frame, including its blank channel.
    best=x.max(1)
    edge=np.exp((scale*(score-best[:,None])+2.4).clip(-31,2.4))
    begin=np.r_[0,np.where(np.diff(wi)>0)[0]+1];end=np.r_[begin[1:],n]
    match,missing=soft_match(edge,begin,end)
    support=match.sum(0)
    denominator=support.clip(1.e-10)
    t=np.arange(len(x))[:,None]
    center=(match*t).sum(0)/denominator
    diff=np.sqrt(((match*(t-center)**2).sum(0)/denominator).clip(0))
    concentration=(match**2).sum(0)/denominator
    peak=match.max(0)
    mass=(match*(score-x[:,blank,None]).clip(-12.,12.)).sum(0)
    weak=1-support
    ip=np.c_[weak,1-peak,concentration,np.log1p(diff),mass,
             np.log1p(edge.sum(0)),(support-peak).clip(0,1)]
    mean=np.add.reduceat(ip,begin,axis=0)/(end-begin)[:,None]
    maximum=np.maximum.reduceat(ip,begin,axis=0)
    minimum=np.minimum.reduceat(ip,begin,axis=0)
    return np.c_[missing,-np.log(missing.clip(1.e-8,1))/(end-begin),mean,maximum,minimum,ip[begin],ip[end-1]]
def optional_evidence(q,zipa,tar,wi):
    h=activity(q,tar,wi,'hub');z=activity(zipa,tar,wi,'zip')
    valid=np.c_[h,z,np.minimum(h[:,:9],z[:,:9]),np.maximum(h[:,:9],z[:,:9]),np.abs(h[:,:9]-z[:,:9])]
    assert np.isfinite(valid).all()
    return valid.astype('float32')
