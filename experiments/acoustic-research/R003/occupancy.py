"""Missing word evidence. No ASR output, no text edit distance, no synthetic human grade."""
import numpy as np
from scipy.special import expit
def absence(par,x):
    # The acoustic support detector is fitted to presence/absence in altered references.
    # Intervene only on confident acoustic gaps; keep the expert fit elsewhere.
    prob=expit(((x-par['mean'])/par['scale']).clip(-10,10)@par['coef']+par['b'])
    gap=expit(((x-par['am'])/par['asig']).clip(-10,10)@par['ac']+par['ab'])
    q=np.maximum(0.,(gap-par['t'])/(1.-par['t']))
    return np.maximum(prob,q)
def predict(par,x,lengths):
    pm=absence(par,x)
    return 100-100*np.add.reduceat(pm,np.cumsum(lengths)-lengths)/lengths
