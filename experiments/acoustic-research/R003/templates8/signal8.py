"""Measure energy and waveform periodicity independently of any ASR or text comparison."""
import numpy as np
def phonation(signal):
    from scipy.fft import rfft,irfft
    x=np.asarray(signal,dtype=np.float64)
    win=640
    if len(x)<win or abs(x).max()<1.e-9:return np.zeros(6)
    frames=np.lib.stride_tricks.sliding_window_view(x,win)[::160]
    centered=frames-frames.mean(1,keepdims=True)
    eng=(centered*centered).sum(1)
    peak=max(np.percentile(eng,96),.02*eng.max())
    # Ignore constant DC even if it has high peak intensity.
    if peak<=1e-16:return np.zeros(6)
    ix=eng>=.0025*peak
    f=centered[ix]
    a=rfft(f,n=1280,axis=1)
    corr=irfft(a.real*a.real+a.imag*a.imag,n=1280,axis=1)[:,:241]
    sums=np.c_[np.zeros(len(f)),np.cumsum(f*f,axis=1)]
    tau=np.arange(28,241)
    denom=sums[:,win-tau]+sums[:,win:win+1]-sums[:,tau]
    strength=(2*corr[:,tau]/np.maximum(denom,1e-16)).max(axis=1)
    return np.asarray([(strength>s).sum() for s in [.52,.64,.75,.85]]+
            [len(strength),np.clip((strength-.4)/.5,0.,1.).sum()],float)*.01
def presence(x,voice,q,z,tar):
    # Acoustic event counts are evaluated as diagnostics. No transcription is decoded.
    n=max(1,len(tar))
    v=max(1,int(np.isin(tar,[0,1,2,3,4,5,10,11,12,16,17,24,25,32,33]).sum()))
    p=phonation(x)
    h=voice.frames(x)
    rates=[(h>=a).sum()*.032 for a in [.15,.35,.5,.70]]
    def events(logits,vowels,blank):
        k=logits.argmax(-1)
        change=k!=np.r_[-1,k[:-1]]
        return [int(((~np.isin(k,blank))&change).sum()),int((np.isin(k,vowels)&change).sum())]
    return np.array([n,v,*p,*rates,*events(q,[0,1,2,3,4,5,10,11,12,16,17,24,25,32,33],[40,39]),
        *events(z,[4,8,12,18,24,28,30,33,36,41,42,43,45,48,49,50,51,52,53,58,59,62,63,67,73,74,75,87,88,90,93],[0,1,2,3])])
