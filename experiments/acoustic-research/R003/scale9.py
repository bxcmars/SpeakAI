"""Monotone calibration in both completeness and corroborated error evidence. No transcripts."""
import numpy as np
KNOTS=[0.,30.,42.,54.,66.,76.,86.,94.,100.]
def basis(data,coverage):
    overall,acc,flu,pros,frac=np.asarray(data['pred'],float).T
    c=np.asarray(coverage,float)
    raw=.30*overall+.70*(.008*acc*c+.1*(flu+pros))
    n=np.asarray(data['nw']).reshape(-1)
    o=np.asarray(data['ordinal'],float)
    m=np.arange(o.shape[1])[None,:]<n[:,None]
    a=np.asarray(data['aux'],float)
    strong=np.where(m,o[:,:,1],0.)
    weak=np.where(m,o[:,:,2],0.)
    cut=np.sort(np.pad(strong,((0,0),(0,2))),axis=1)[:,-2:]
    e=np.c_[cut[:,1],cut[:,0],cut[:,0]*cut[:,1],np.minimum(strong.sum(1),4)*.3,
          strong.sum(1)/n,weak.sum(1)/n,a[:,0],a[:,1],a[:,2]]
    assert np.isfinite(e).all()
    steps=np.clip((raw[:,None]-np.array(KNOTS[:-1]))/np.diff(KNOTS),0,1)
    return np.c_[steps,np.ones(len(raw)),e]
def apply(data,coverage,cfg):
    return (basis(data,coverage)@np.asarray(cfg['weights'],float)).clip(0.,100.)
