"""Linear gain only. Never denoise, change timing, write audio or infer a grade."""
import numpy as np
def controlled_gain(signal):
    if len(signal)<320 or signal.ndim!=1 or not np.isfinite(signal).all():return signal,0.
    rms=float(np.mean(signal**2,dtype=np.float64))**.5
    peak=float(np.max(np.abs(signal)))
    if rms>=10**(-36/20) or rms<10**(-60/20) or peak>=.94 or peak<.003:return signal,0.
    windows=signal[:len(signal)//320*320].reshape(-1,320)
    energy=np.mean(windows**2,axis=1,dtype=np.float64)
    noise,active=np.percentile(energy,[10,95])
    if active<100*max(noise,1.e-10):return signal,0.
    factor=min(.94/peak,10**(-27/20)/rms,10**(30/20))
    if factor<=1.001:return signal,0.
    return (signal*factor).astype(np.float32),float(20*np.log10(factor))

