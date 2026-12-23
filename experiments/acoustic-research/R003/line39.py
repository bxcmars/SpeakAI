"""Article-only, no general enhancement. Correct documented line noise or DC when contrast already failed."""
from __future__ import annotations
import numpy as np
RATE=16000
def clean(x,reason):
    if reason!='insufficient_level_contrast' or len(x)<RATE*3:return None
    if x.ndim!=1 or not np.isfinite(x).all() or np.max(np.abs(x))>=.998:return None
    from scipy.signal import iirnotch,filtfilt
    # Inspect one-second blocks. The output never replaces the original on disk.
    buf=x.astype('float64',copy=True);power=float(np.mean(buf**2))
    if power<1e-6:return None
    parts=buf[:(len(buf)//RATE)*RATE].reshape(-1,RATE)
    dc=float(buf.mean())
    stable=float(np.mean(np.abs(parts.mean(1)-dc)<max(.002,.2*abs(dc))))
    if abs(dc)<.005 or dc**2/power<.1 or stable<.7:dc=0.
    if dc:buf-=dc
    # Contributions of a sine and a cosine at the nominal grid frequency.
    candidates=[]
    seconds=np.arange(RATE)/RATE
    p=np.mean(parts*parts,axis=1)
    for freq in (50,60):
        phase=2*np.pi*freq*seconds
        energy=2*((parts@np.sin(phase)/RATE)**2+(parts@np.cos(phase)/RATE)**2)
        share=float(energy.sum()/max(1e-15,p.sum()))
        persistent=float(np.mean(energy>.06*p))
        if share>=.15 and persistent>=.65:candidates.append((freq,share,persistent))
    if len(candidates)>1 or (not dc and not candidates):return None
    f,ratio,duration=candidates[0] if candidates else (None,0.,0.)
    if f:
        b,a=iirnotch(f,25.,fs=RATE)
        buf=filtfilt(b,a,buf,padlen=min(len(buf)-1,RATE))
    if not np.isfinite(buf).all() or np.max(np.abs(buf))>=.998:return None
    return buf.astype('float32'),dict(cause=reason,dc=round(dc,8),line_hz=f,energy_fraction=round(ratio,6),
            persistent_fraction=round(duration,5),size=len(x),filter='zero_phase_notch_Q25' if f else None)

