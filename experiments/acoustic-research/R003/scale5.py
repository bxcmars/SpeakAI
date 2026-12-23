"""Train-only calibration features and prediction, shared by the deployment exporter.
No ASR tokens, control metadata, demographics or speaker ID enter this transform."""
import numpy as np
def tone_features(grades,words,ordinal,phones,coverage):
    # grades N x 5. Heads averaged first. The acoustic score remains anchored to
    # expert accuracy, fluency, prosody and word recognizability.
    overall,acc,flu,pros,frac=grades.astype(float).T
    c=coverage.astype(float)
    raw=.008*acc*c+.1*(flu+pros)
    r=(80-raw)/40
    low=np.clip((72-raw)/18,0,1)
    extra=np.column_stack([overall-raw,acc-raw,(flu+pros)*.5-raw,flu-pros,
        np.nanmean(words,1)-acc,np.nanmin(words,1)-acc,np.nanstd(words,1),
        np.nanmean(ordinal,1),np.nanmax(ordinal,1),np.nanmean(phones,1),np.nanmax(phones,1),
        frac-c,c-100])
    return raw,extra
def spline(x,knots):
    # Each column is a monotone segment of unit height.
    xs=np.asarray(knots,dtype=float)
    return np.clip((x[:,None]-xs[:-1])/np.diff(xs),0,1)
def calibrated(grades,words,ordinal,phones,coverage,cfg):
    raw,features=tone_features(grades,words,ordinal,phones,coverage)
    z=((features-np.array(cfg['center']))/np.array(cfg['scale'])).clip(-4.,4.)
    v=z@np.array(cfg['coef'])
    low=np.clip((72-raw)/18,0,1)
    v+=low*(z@np.array(cfg['coef_low']))
    base=spline(raw,cfg['knots'])@np.array(cfg['increments'])
    return (base+v).clip(0,100)
def single_prediction(grades,words,ordinal,phones,coverage,params):
    x=[np.asarray([v],dtype=float) for v in [grades,words,ordinal,phones,coverage]]
    return float(calibrated(*x,params)[0])

