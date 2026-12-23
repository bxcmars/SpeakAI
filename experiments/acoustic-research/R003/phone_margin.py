"""Monotonic acoustic evidence from HuBERT and ZIPA. Never decode an ASR transcript.
Each expected segment claims one strictly ordered frame. This diagnostic is not CTC likelihood.
A phone can have multiple acceptable ZIPA IPA symbols; alternatives include flap and schwa.
"""
import numpy as np
def monotone_cost(emission):
    t,n=emission.shape
    value=np.full((t+1,n+1),-1e7,dtype=np.float64)
    value[:,0]=0.
    for j in range(n):
        value[1:,j+1]=np.maximum.accumulate(value[:-1,j]+emission[:,j])
    return value
def ipa_sets():
    return ((42,43,4),(30,51),(50,90,41,63),(45,43,42,18),(4,42,88),(4,42,63),
        (5,),(23,84),(7,80),(32,),(51,8),(52,50,76,112),(8,51,63),(9,),(10,),(11,60),(63,12,50),(12,63),
        (7,96),(14,),(15,120),(16,),(17,),(35,),(18,88,45),(45,18,63),(19,),(76,21,78),(22,),(84,),
        (23,80,97),(123,),(88,24),(24,88),(25,),(26,),(13,),(29,),(96,),(2,))
def margin_inputs(logits,target,wi,kind):
    t=len(logits);n=len(target)
    if t<n:
        # An impossible monotonic path is marked explicitly, without inventing a path.
        return np.tile(np.array([18.,0.,18.,18.,0.,0.,18.,0.,0.,18.,0.]),(n,1))
    if kind=='hub':
        groups=tuple((k,) for k in range(40))
        eligible=np.arange(39)
    elif kind=='zip':
        groups=ipa_sets()
        eligible=np.r_[4:107,123]
    else:raise ValueError(kind)
    scale=1. if kind=='hub' else .55
    ll=scale*(logits.astype('float64')-logits.max(1,keepdims=True))
    ll=np.clip(ll,-18.,0.)
    symbol=np.asarray(target,dtype=int)
    key,index=np.unique(symbol,return_inverse=True)
    index=index.reshape(-1)
    a=ll[:,eligible]
    top=np.argsort(a,axis=1)[:,-4:]
    ids=eligible[top]
    chosen=np.take_along_axis(a,top,axis=1)
    exact=[];other=[]
    for k in key:
        valid=groups[k]
        exact.append(ll[:,list(valid)].max(1))
        rival=np.where(np.isin(ids,valid),-18.,chosen)
        other.append(rival.max(1))
    exact=np.stack(exact,1)[:,index]
    other=np.stack(other,1)[:,index]
    left=monotone_cost(exact)
    right=monotone_cost(exact[::-1,::-1])[::-1,::-1]
    best=left[-1,-1]
    drop=(left[:,:-1]+right[:,1:]).max(0)-best
    outer=left[:-1,:-1]+right[1:,1:]
    alt=(outer+other).max(0)-best
    strength=(outer+np.maximum(exact,other)).max(0)-best
    peak=(outer+exact).argmax(0)
    cols=np.arange(n)
    cand=exact[peak,cols]
    rival=other[peak,cols]
    gl=exact.max(0)
    lo=np.r_[0,np.where(wi[1:]!=wi[:-1])[0]+1]
    hi=np.r_[lo[1:],n]
    skip=((left[:,lo]+right[:,hi]).max(0)-best)/(hi-lo)
    return np.stack([drop,alt,drop-alt,-cand,-rival,rival-cand,-gl,gl-cand,
        np.minimum(np.diff(np.r_[peak[0],peak]),40),skip[wi],strength],1)
def word_margins(q,zip_logits,tar,wi,word):
    h=margin_inputs(q,tar,wi,'hub')
    z=margin_inputs(zip_logits,tar,wi,'zip')
    joint=np.c_[h,z,np.minimum(h[:,0],z[:,0]),np.minimum(h[:,1],z[:,1]),np.maximum(h[:,0],z[:,0]),np.abs(h[:,1]-z[:,1]),
        (h[:,0]>3)&(z[:,0]>2),(h[:,1]>0)&(z[:,1]>0),(h[:,1]<-1)&(z[:,1]<-1)]
    lo=np.r_[0,np.where(wi[1:]!=wi[:-1])[0]+1]
    hi=np.r_[lo[1:],len(wi)]
    assert len(word)==len(lo)
    x=word.copy()
    x[:,4]=0.
    return np.c_[x,np.add.reduceat(joint,lo,axis=0)/(hi-lo)[:,None],np.maximum.reduceat(joint,lo,axis=0),
        np.minimum.reduceat(joint,lo,axis=0),joint[lo,:22],joint[hi-1,:22]].astype('float32')
