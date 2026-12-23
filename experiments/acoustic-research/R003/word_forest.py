"""Flat arrays for fitted histogram gradient boosting regression and log-odds scoring."""
import numpy as np
from scipy.special import expit
def encode_forest(clf,proba):
    vals=[];roots=[];depth=0
    for entry in clf._predictors:
        assert len(entry)==1
        n=entry[0].nodes
        start=sum(len(z) for z in vals)
        roots.append(start)
        assert not np.any(n['is_categorical'])
        a=n['left'].astype(int);b=n['right'].astype(int)
        leaf=n['is_leaf'].astype(bool)
        for x in (a,b):
            x[leaf]=np.arange(len(n))[leaf]
            x+=start
        depth=max(depth,int(n['depth'].max()))
        vals.append(np.c_[a,b,n['feature_idx'],n['num_threshold'],n['value']])
    a,b,f,threshold,value=np.concatenate(vals).T
    return dict(left=a.astype(int),right=b.astype(int),feature=f.astype(int),threshold=threshold,leaf=value,roots=np.array(roots),
        depth=depth,initial=float(clf._baseline_prediction[0,0]),proba=int(proba))
def forest(t,x):
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Invalid acoustic evidence')
    node=np.broadcast_to(t['roots'],(len(x),len(t['roots'])))
    idx=np.arange(len(x))[:,None]
    for k in range(int(t['depth'])):
        lo=x[idx,t['feature'][node]]<=t['threshold'][node]
        node=np.where(lo,t['left'][node],t['right'][node])
    z=t['leaf'][node].sum(1)+float(t['initial'])
    return expit(z) if int(t['proba']) else z
