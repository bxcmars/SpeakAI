"""Training-only calibration on acoustic risk and speech dimensions. Numeric input contains no ASR results."""
import numpy as np
def word_signal(ordinal):
    return .68*ordinal[...,1]+.32*ordinal[...,5]
def summary_pair(p):
    mask=np.isfinite(p)
    v=np.where(mask,p,0.).clip(0.,1.-1e-8)
    top=np.sort(np.pad(v,((0,0),(0,2))),axis=1)[:,-2:]
    p0=(1-v).prod(1)
    p1=(v/(1-v)).sum(1)*p0
    # Compact summary of concentration. Only a feature, errors in context are correlated.
    return np.c_[top[:,1],top[:,0],(1.-p0-p1).clip(0,1),v.sum(1),v.sum(1)/mask.sum(1).clip(1)]
def tone_features(grades,words,ordinal,phones,coverage):
    overall,acc,flu,pros,frac=grades.astype(float).T
    c=coverage.astype(float)
    raw=.008*acc*c+.1*(flu+pros)
    sig=word_signal(ordinal)
    most=summary_pair(ordinal[:,:,4])
    net=summary_pair(ordinal[:,:,1])
    mixed=summary_pair(sig)
    local=ordinal[:,:,:4]
    extra=np.column_stack([overall-raw,acc-raw,(flu+pros)*.5-raw,flu-pros,
        np.nanmean(words,1)-acc,np.nanmin(words,1)-acc,np.nanstd(words,1),
        np.nanmean(local,1),np.nanmax(local,1),np.nanmean(phones,1),np.nanmax(phones,1),
        frac-c,c-100,most,mixed,net[:,1:4],np.nanmean(abs(ordinal[:,:,1]-ordinal[:,:,5]),1)])
    return raw,extra
def spline(x,knots):
    xs=np.asarray(knots,dtype=float)
    return np.clip((x[:,None]-xs[:-1])/np.diff(xs),0,1)
def calibrated(grades,words,ordinal,phones,coverage,cfg):
    raw,features=tone_features(grades,words,ordinal,phones,coverage)
    z=((features-np.array(cfg['center']))/np.array(cfg['scale'])).clip(-4.,4.)
    low=np.clip((72-raw)/18,0,1)
    v=z@np.array(cfg['coef'])+low*(z@np.array(cfg['coef_low']))
    base=spline(raw,cfg['knots'])@np.array(cfg['increments'])
    return (base+v).clip(0,100)
def single_prediction(grades,words,ordinal,phones,coverage,params):
    x=[np.asarray([v],dtype=float) for v in [grades,words,ordinal,phones,coverage]]
    return float(calibrated(*x,params)[0])
