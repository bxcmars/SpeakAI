"""Use the probability of multiple serious words. No scores, identities or past turns are inputs."""
import numpy as np
from scale9 import KNOTS,basis as original
def counts(p):
    # Summary assuming independent errors, not a calibrated posterior or a hard count.
    p=np.asarray(p,float)
    if p.ndim!=2 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid word probability')
    zero=np.ones(len(p));one=np.zeros(len(p))
    for q in p.T:
        zero,one=zero*(1-q),one*(1-q)+zero*q
    return np.c_[zero,one,np.clip(1.-zero-one,0,1)]
def basis(data,coverage):
    first=original(data,coverage)[:,:9]
    o=data['ordinal']
    n=np.asarray(data['nw']).reshape(-1)
    valid=np.arange(o.shape[1])[None,:]<n[:,None]
    strong=np.where(valid,o[:,:,1],0.)
    weak=np.where(valid,o[:,:,2],0.)
    q=counts(strong)
    top=np.sort(strong,axis=1)[:,-2:]
    aux=np.asarray(data['aux'])
    evidence=np.c_[top[:,1],top[:,0],1.-q[:,0],q[:,2],np.sqrt(q[:,2]),np.sqrt(top[:,0]),
         counts(weak)[:,2],aux[:,0],aux[:,1],aux[:,2]]
    return np.c_[first,evidence]
def apply(data,coverage,params):
    return np.clip(basis(data,coverage)@np.asarray(params['weights']),0,100)
