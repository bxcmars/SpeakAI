"""Summarize deletion evidence at word level and compare it to neighboring words."""
import numpy as np
def word_effects(p,wi,n,nw):
    utt=np.repeat(np.arange(len(n)),n)
    wid=(nw.cumsum()-nw)[utt]+wi
    assert len(wid)==len(p) and wid[0]==0 and wid[-1]+1==sum(nw)
    assert (np.diff(wid)>=0).all() and (np.diff(wid)<=1).all()
    lo=np.r_[0,np.where(np.diff(wid)>0)[0]+1];hi=np.r_[lo[1:],len(p)]
    assert len(lo)==sum(nw)
    d=p[:,2]
    s=p[:,1]
    def mean(q):return np.add.reduceat(q,lo)/(hi-lo)
    def values(q):
        return np.c_[mean(q),np.maximum.reduceat(q,lo),np.minimum.reduceat(q,lo),q[lo],q[hi-1]]
    effects=np.c_[values(d),values(s),np.exp(mean(np.log(d.clip(1.e-7,1)))),mean(d/(s+d+.001)),mean((s+d)**2)]
    g=np.arange(len(lo))
    left=g!=np.repeat(nw.cumsum()-nw,nw)
    right=g!=np.repeat(nw.cumsum()-1,nw)
    before=effects[g-left.astype(int),0]*left
    after=effects[g+right.astype(int),0]*right
    return np.c_[effects,before,after,effects[:,0]*np.maximum(before,after)]
