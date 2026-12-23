"""Independent upper estimate of speech-supported units from waveform periodicity and speech time."""
import numpy as np
def capacity(a,par):
    v=np.asarray(a,dtype=float)
    if v.ndim!=2 or v.shape[1]<11 or (v<0).any() or not np.isfinite(v).all() or (v[:,:2]<1).any():
        raise ValueError('invalid waveform evidence')
    rate=v[:,[2,3,8,9,10]]/np.asarray(par['refs'])
    count={'vowel':v[:,1],'phone':v[:,0],'combined':np.sqrt(v[:,0]*v[:,1])}[par['units']]
    # Limit the influence of a single very long channel when there is disagreement.
    return 100*(np.minimum(rate/count[:,None],1.25)@np.asarray(par['weights'])).clip(0.,1.)
def adjust(original,coverage,cap):
    # Censor only excess estimated coverage. Do not attenuate evidence twice.
    return original*np.minimum(1.,cap/np.maximum(coverage,1.e-6))

def sparse_guard(a,par):
    # Both the combined speech indicator AND the high-specificity VAD must be outside
    # the lower edge seen in real, complete training recordings.
    b=capacity(a,par)
    n=np.sqrt(a[:,0]*a[:,1])
    d=a[:,10]/n
    return 100*np.maximum(b/par['floor_cap'],d/par['floor_time']).clip(0.,1.)
def voice_evidence(x,states,tar):
    from signal8 import phonation
    v=max(1,int(np.isin(tar,[0,1,2,3,4,5,10,11,12,16,17,24,25,32,33]).sum()))
    return np.array([[len(tar),v,*phonation(x),*[(states>=t).sum()*.032 for t in [.15,.35,.50,.70]]]])
