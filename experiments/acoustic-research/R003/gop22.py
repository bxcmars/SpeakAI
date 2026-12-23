"""Exact one-phone substitution and deletion log path sums for a CTC acoustic lattice.
No transcript decoding, teacher scores, expert reference alignment or identity used."""
import numpy as np
from scipy.special import logsumexp
def prefixes(x,y,blank):
    t,n=len(x),len(y)
    b=np.full((t+1,n+1),-np.inf);s=b.copy()
    b[0,0]=0.;b[1:,0]=x[:,blank].cumsum()
    for j,k in enumerate(y):
        enter=b[:-1,j]
        if j>0 and k!=y[j-1]:enter=np.logaddexp(enter,s[:-1,j])
        cs=np.r_[0.,x[:,k].cumsum()]
        s[1:,j+1]=cs[1:]+np.logaddexp.accumulate(enter-cs[:-1])
        b[1:,j+1]=b[1:,0]+np.logaddexp.accumulate(s[:-1,j+1]-b[:-1,0])
    return b,s
def paths(x,y,blank,classes):
    t,n=len(x),len(y)
    if not n or not t or blank<classes or x.shape[1]<=blank:raise ValueError('Empty or invalid CTC lattice')
    lb,ls=prefixes(x,y,blank)
    rb,rs=[v[::-1,::-1] for v in prefixes(x[::-1],y[::-1],blank)]
    base=np.logaddexp(lb[-1,-1],ls[-1,-1])
    # A path with label j removed has exactly one first frame assigned to j+1,
    # unless j was the last label. Adjacent equal symbols need a separating blank.
    deleted=np.empty(n,float)
    deleted[-1]=np.logaddexp(lb[-1,n-1],ls[-1,n-1])
    if n>1:
        merge=np.r_[False,y[:-2]==y[2:]]
        left=np.logaddexp(lb[:-1,:n-1],np.where(merge[None,:],-np.inf,ls[:-1,:n-1]))
        deleted[:-1]=logsumexp(left+rs[:-1,1:n],axis=0)
    # For each replacement symbol sum paths by the last frame assigned to that symbol.
    col=np.arange(classes)
    prev=np.r_[-1,y[:-1]];nxt=np.r_[y[1:],-1]
    left=np.where((prev[:,None]==col)[None,:,:],lb[:-1,:n,None],np.logaddexp(lb[:-1,:n,None],ls[:-1,:n,None]))
    right=np.where((nxt[:,None]==col)[None,:,:],rb[1:,1:,None],np.logaddexp(rb[1:,1:,None],rs[1:,1:,None]))
    cs=np.zeros((t+1,classes));cs[1:]=np.cumsum(x[:,:classes],0)
    ends=cs[1:,None,:]+np.logaddexp.accumulate(left-cs[:-1,None,:],axis=0)+right
    score=logsumexp(ends,axis=0)
    peak=np.max(ends,axis=0)
    return base,score,deleted,peak
def features(logits,tar):
    x=np.asarray(logits,float);y=np.asarray(tar)
    if (x.ndim!=2 or x.shape[1]<=40 or not 1<=len(x)<=2500 or y.ndim!=1 or not 1<=len(y)<=100 or
        y.dtype.kind not in 'iu' or (y>=39).any() or (y<0).any() or not np.isfinite(x).all()):raise ValueError('Bad acoustic evidence')
    y=y.astype(int);n=len(y);rows=np.arange(n)
    # Subtracting the same per-frame log constant leaves every likelihood ratio unchanged.
    x=x-x.max(1,keepdims=True)
    base,s,d,high=paths(x,y,40,39)
    if not np.isfinite(base):return np.tile(np.r_[np.ones(11)*0.,1.,np.zeros(39)],(n,1)).astype('float32')
    if not np.allclose(s[rows,y],base,rtol=1e-7,atol=1.e-6):raise ArithmeticError('Canonical CTC sum mismatch')
    own=high[rows,y]-base
    s[rows,y]=-np.inf
    best=s.argmax(1);other=s[rows,best];top=np.sort(s,axis=1)[:,-3:]
    total=logsumexp(s,axis=1)
    soft=np.exp(s-total[:,None])
    posterior=np.logaddexp(np.logaddexp(total,d),base)
    uncertainty=np.exp(d-posterior)
    competitor=np.exp(total-posterior)
    r=np.c_[other-base,d-base,d-other,total-base,top[:,2]-top[:,1],top[:,2]-top[:,0],
             total-other,own,high[rows,best]-other,uncertainty,competitor,np.zeros(n),soft]
    a=np.nan_to_num(r,nan=0.,posinf=25.,neginf=-25.).clip(-25.,25.)
    return a.astype('float32')
