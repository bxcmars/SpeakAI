"""Expert acoustic event model. No sentence outcomes, ASR edits, support thresholds or identity inputs."""
import numpy as np
from scipy.special import expit
from phone_margin import ipa_sets
def make_inputs(x):
    tar=x['tar'].astype('int64')
    a=x['num'].astype(float);w=x['margins'].astype(float)
    w[:,4]=0.
    n=x['n'];nw=x['nw']
    utt=np.repeat(np.arange(len(n)),n)
    wid=(nw.cumsum()-nw)[utt]+x['wi']
    assert len(a)==len(tar)==len(wid) and len(w)==nw.sum()
    m=w[wid]
    z=x['zip'][:,:127].astype(float)
    probs=np.zeros((40,127),float)
    for j,t in enumerate(ipa_sets()):probs[j,list(t)]=1.
    expected=probs[tar]
    ze=(z*expected).sum(1)
    zr=(z*(1-expected)).max(1)
    signal=np.c_[a[:,:14],ze,zr,ze-zr,np.log(ze.clip(1.e-7)),(z>ze[:,None]).sum(1)/len(z[0])]
    g=np.arange(len(a))
    left=np.where(g==np.repeat(n.cumsum()-n,n),g,g-1)
    right=np.where(g==np.repeat(n.cumsum()-1,n),g,g+1)
    # Neighbour contrast is strictly within the recording.
    local=(signal[left]+signal[right])*.5
    phone=np.eye(40)[tar]
    hs=z[:,1:]
    feats=np.c_[signal,local,signal-local,phone,hs,a[:,14:],m[:,:28],m[:,42:71]]
    assert np.isfinite(feats).all()
    return feats
def distribution(substitution,omission):
    present=1-omission
    return np.c_[present*(1-substitution),present*substitution,omission]
def predict(x,spec):
    logits=((x-spec['center'])/spec['scale']).clip(-6,6)@spec['weights']+spec['offset']
    s,d=expit(logits).T
    return distribution(s,d)
