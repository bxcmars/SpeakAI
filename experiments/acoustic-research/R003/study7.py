"""Folds with no speaker re-use. Calibration comparison sits above original fold predictions and is descriptive."""
from fit7 import *
from scale7 import word_signal
from sklearn.metrics import average_precision_score
import sys
CHOICES=['J3','J3 J5','J1 J3 J5','J0 J1 J3 J5','J2 J3 J4 J5','J0 J1 J2 J3 J4 J5','J3 J4 J5',
         'J4 J5','J1 J5','J1 J3','J0 J1','J3 J5 K0 K1','J3 J5 K3 K5','J1 J3 J5 K1 K3 K5','K3 K5','K1 K3 K5','J0 J1 K0 K1',
         'J3 K1','J3 K3','J5 K5','J1 J3 K1 K3','J1 J3 J4 J5 K0 K1','J3 J4 J5 K1 K3 K5']
def run(phase):
    y,sp,f=train_data()
    results=[]
    words=np.load(OUT/'targets_train.npz')['wf']
    gold=(words<6).sum(1)>=3
    if phase=='first':options=[t for t in CHOICES if 'K' not in t]
    elif phase=='rest':options=[t for t in CHOICES if 'K' in t]
    elif phase=='original':options=['L0 L2','L0 L2 O0 O2','L0 L2 O0 O2 J3 J5','L0 L2 J3 J5','L0 L2 O0 O2 W0 W2','L0 L2 J1 J3 J5']
    else:raise ValueError(phase)
    for option in options:
        ids=option.split()
        features=tensors(ids)
        conf=word_signal(features[2])
        ap=float(average_precision_score(gold,conf[np.isfinite(conf)]))
        for limit,ridge in [(4.,.05),(4.6,.05),(4.,.14),(4.6,.14)]:
            opts=dict(limit=limit,ridge=ridge,residual=True)
            check,p=cross(features,y,sp,f,**opts)
            severity=metrics(y,p,sp,y.mean())['bins']
            result=dict(params=ids,options=opts,cv=check,word_ap=ap,severity=severity)
            print(option,limit,ridge,*(round(check[k],3) for k in ['MAE','PCC','worst','top5','over','under40','mid','mid_MAE']),
                  'AP',round(ap,4),flush=True)
            results.append(result)
    (OUT/('study7_'+phase+'.json')).write_text(json.dumps(results,indent=1,allow_nan=False),'utf8')
if __name__=='__main__':
    for phase in sys.argv[1:]:run(phase)
