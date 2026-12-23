"""Compare a single additional phone against canonical CTC without transcription decoding."""
import numpy as np
from gop22 import prefixes
from scipy.special import logsumexp,expit
def insert_paths(x,y,blank,classes):
    if x.ndim!=2 or y.ndim!=1 or not len(y) or not len(x) or blank<classes or x.shape[1]<=blank:
        raise ValueError('invalid audio lattice')
    # Paths split immediately after the inserted phone. Identical adjoining
    # symbols require an intervening blank. Handles empty prefix and suffix.
    l,s=prefixes(x,y,blank)
    r,h=[v[::-1,::-1] for v in prefixes(x[::-1],y[::-1],blank)]
    base=np.logaddexp(l[-1,-1],s[-1,-1])
    prev=np.r_[-1,y];nxt=np.r_[y,-1];k=np.arange(classes)
    left=np.where((prev[:,None]==k)[None,:,:],l[:-1,:,None],np.logaddexp(l[:-1,:,None],s[:-1,:,None]))
    right=np.where((nxt[:,None]==k)[None,:,:],r[1:,:,None],np.logaddexp(r[1:,:,None],h[1:,:,None]))
    cs=np.r_[np.zeros((1,classes)),x[:,:classes].cumsum(0)]
    end=cs[1:,None,:]+np.logaddexp.accumulate(left-cs[:-1,None,:],axis=0)+right
    return base,logsumexp(end,axis=0),end.max(0)
def multiplicity(y,classes):
    n=len(y)
    left=np.zeros((n+1,classes),'int32');right=left.copy()
    for i,k in enumerate(y):left[i+1,k]=left[i,k]+1
    for i in range(n-1,-1,-1):right[i,y[i]]=right[i+1,y[i]]+1
    return left+right+1
def encode_gaps(q,tar):
    x=np.asarray(q,dtype=float);y=np.asarray(tar)
    if (x.ndim!=2 or x.shape[1]<=40 or not 1<=len(x)<=2500 or not np.isfinite(x).all() or
        y.ndim!=1 or not 1<=len(y)<=100 or y.dtype.kind not in 'iu' or (y<0).any() or (y>=39).any()):
        raise ValueError('bad reference or acoustic input')
    x=x-x.max(1,keepdims=True);y=y.astype('int64')
    base,alt,peak=insert_paths(x,y,40,39)
    n=len(y)+1
    if not np.isfinite(base) or not np.isfinite(alt).any():
        out=np.zeros((n,51),'float32');out[:,11]=1.;return out
    copies=multiplicity(y,39)
    alt=alt-np.log(copies)
    top=alt.max(1)
    ix=alt.argmax(1)
    total=logsumexp(alt,axis=1)
    idx=np.arange(n)
    new=np.where(copies>1,-np.inf,alt).max(1)
    repeat=np.where(copies==1,-np.inf,alt).max(1)
    second=np.partition(alt,-2,axis=1)[:,-2]
    with np.errstate(invalid='ignore'):
        prop=np.exp(alt-total[:,None])
        peakiness=peak[idx,ix]-np.log(copies[idx,ix])-top
        p=expit(total-base)
        v=np.c_[total-base,top-base,new-base,repeat-base,total-top,
                top-second,peakiness,p,p*prop[idx,ix],
                (prop*(copies>1)).sum(1),p*(1.-np.square(prop).sum(1)),~np.isfinite(total),prop]
    return np.nan_to_num(v,nan=0.,neginf=-25.,posinf=25.).clip(-25,25).astype('float32')
def per_word(gaps,wi):
    if len(gaps)!=len(wi)+1 or not len(wi) or wi[0]!=0 or not np.isin(np.diff(wi),[0,1]).all():
        raise ValueError('phone boundary mismatch')
    starts=np.r_[0,np.flatnonzero(np.diff(wi))+1]
    ends=np.r_[starts[1:],len(wi)]
    internal=np.zeros_like(gaps[starts])
    for j,(a,b) in enumerate(zip(starts,ends)):
        if b>a+1:internal[j]=gaps[a+1+gaps[a+1:b,0].argmax()]
    return np.c_[gaps[starts],gaps[ends],internal]
