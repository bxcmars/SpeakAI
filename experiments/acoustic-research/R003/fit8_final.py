"""Development-only constrained calibration. Read only training OOF outputs here."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scale7 import calibrated,spline,tone_features
from validation import metrics
OUT=Path(__file__).resolve().parent
FOLDERS={'J':'invariant_voice_large','K':'invariant_voice_bert','X':'alt_cv_xls','W':'alt_cv_bert','B':'grainfolds','L':'alt_cv_large','R':'alt_cv_robust','T':'tailfolds','O':'orderfolds','H':'hybridfolds','U':'uniformfolds'}
def tensors(ids,train=True,aug=False):
    # Data order is verified here. The scoring inputs below are encoder outputs and array lengths.
    part='train' if train else 'test'
    split='oof' if train else 'test'
    target=np.load(OUT/f'targets_{part}.npz')
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    known_ids=target['ids']
    fields=['pred','word','ordinal','phones']
    arrays={s:[] for s in fields}
    for name in ids:
        with np.load(OUT/FOLDERS[name[0]]/(split+name[1:]+'.npz')) as z:
            if not np.array_equal(z['ids'],known_ids):raise ValueError('id order')
            if train and not np.array_equal(z['fold'],fold):raise ValueError('split')
            for s in fields:arrays[s].append(z[('alt_' if aug else '')+s].astype(float))
    sent,word,ordinal,phones=[np.mean(arrays[s],0) for s in fields]
    padding=np.arange(word.shape[1])[None,:]>=target['nw'][:,None]
    word[padding]=np.nan;ordinal[padding]=np.nan
    phones[np.arange(phones.shape[1])[None,:]>=target['n'][:,None]]=np.nan
    name='aug' if aug else split
    coverage=np.load(OUT/('occupancy_'+name+'.npz'))['coverage']
    risk=np.full((*word.shape,2),np.nan)
    for i,j in enumerate([4,6]):
        with np.load(OUT/f'crit{j}_{name}.npz') as q:
            assert np.array_equal(target['nw'],q['n'])
            risk[:,:,i][~padding]=q['p']
    ordinal=np.concatenate([ordinal,risk],-1)
    return (sent,word,ordinal,phones,coverage)
def train_data():
    f=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    ref=np.load(OUT/'oof3.npz')
    y=ref['y'];s=ref['sp']
    assert len(y)==2500 and len(set(s))==125 and len(set(zip(s,f)))==125
    return y,s,f
def paired_penalty(delta,w,weights):
    v=delta@w
    a=np.sqrt(v**2+1.)
    c=weights/weights.sum()
    return c@(a-1.+.055*v*v),delta.T@(c*(v/a+.11*v))
def fit_model(features,y,sp,limit=4.,ridge=.06,residual=True,paired=None,stability=.25,risk=0.):
    raw,others=tone_features(*features)
    knots=[0.,25.,35.,45.,55.,65.,75.,85.,92.,100.]
    knots_diff=np.diff(knots)
    center=others.mean(0)
    scale=others.std(0).clip(.0001,None)
    z=((others-center)/scale).clip(-4,4)
    if not residual:z*=0
    ramp=np.clip((72-raw)/18,0,1)[:,None]
    z=np.column_stack([spline(raw,knots),z,ramp*z])
    q=len(knots)-1;width=len(center)
    delta=None
    if paired is not None:
        raw2,others2=tone_features(*paired)
        az=((others2-center)/scale).clip(-4,4)
        if not residual:az*=0
        az=np.column_stack([spline(raw2,knots),az,az*np.clip((72-raw2)/18,0,1)[:,None]])
        delta=az-z
    g=np.unique(sp,return_inverse=True)[1].reshape(-1)
    counts=np.bincount(g)
    low=y<40
    mid=(y>=40)&(y<60)
    paired_weight=1.+.65*low
    # Group-balanced upper-tail penalty for true low scores, clipped against tiny clusters.
    low_counts=np.bincount(g[low],minlength=len(counts))
    wlow=(low_counts[g[low]]+3.)**-.5
    wlow/=wlow.sum()
    def loss(w):
        e=z@w-y
        ae=np.sqrt(e**2+.1)
        grad_e=e/ae
        # Absolute error, a small quadratic term and smooth constraints.
        val=np.mean(ae+.008*e*e)
        grad=(grad_e+.016*e)/len(e)
        speaker=np.bincount(g,weights=ae)/counts
        violations=np.maximum(speaker-13.7,0)
        val+=.20*(violations**2).sum()
        grad+=.40*violations[g]*grad_e/counts[g]
        over=max(0.,np.mean(e[low].clip(0))-limit)
        val+=1.5*over**2
        grad[low]+=3*over*(e[low]>0)/sum(low)
        under=max(0.,-np.mean(e[mid])-4.)
        val+=.4*under**2
        grad[mid]-=.8*under/sum(mid)
        if risk>0:
            eplus=np.maximum(0.,e[low]-6.)
            val+=risk*(wlow@(eplus**2))
            grad[low]+=2*risk*wlow*eplus
        # Penalize very steep or irregular calibration, shrink residual terms.
        der=z.T@grad
        if delta is not None and stability>0:
            penalty,part=paired_penalty(delta,w,paired_weight)
            val+=stability*penalty
            der+=stability*part
        scale_delta=w[:q]/knots_diff-1
        val+=.04*(scale_delta**2).sum()
        der[:q]+=.08*scale_delta/knots_diff
        anchor=w[:q].sum()-100
        val+=.03*anchor**2
        der[:q]+=.06*anchor
        val+=ridge*(w[q:]**2).sum()
        der[q:]+=2*ridge*w[q:]
        return val,der
    initial=np.r_[knots_diff,np.zeros(width*2)]
    limits=[(.42*d,1.72*d) for d in knots_diff]+[(-2.,2.)]*(width*2)
    solution=minimize(loss,initial,jac=True,bounds=limits,method='L-BFGS-B',options={'maxiter':1600,'maxcor':35,'maxls':60,'ftol':1.e-11,'gtol':.000002})
    if not (np.isfinite(solution.x).all() and np.isfinite(solution.fun)):raise ValueError('optimization')
    w=solution.x
    cfg=dict(knots=knots,increments=w[:q].tolist(),center=center.tolist(),scale=scale.tolist(),
        coef=w[q:q+width].tolist(),coef_low=w[q+width:].tolist(),loss=float(solution.fun),
        limit=limit,ridge=ridge,residual=residual,stability=stability,risk=risk,iterations=int(solution.nit),converged=bool(solution.success))
    assert np.allclose(calibrated(*features,cfg),(z@w).clip(0,100))
    return cfg
def brief(p,y,sp):
    d=metrics(y,p,sp,y.mean())
    return {**{k:d[k] for k in ['MAE','PCC','worst','top5','improvement','bias']},'over':d['under40']['positive_mean'],
           'under40':d['under40']['signed_mean'],'mid':d['bins']['40']['signed_mean'],'mid_MAE':d['bins']['40']['MAE']}
def cross(features,y,sp,f,**opts):
    val=np.full_like(y,np.nan)
    for g in range(5):
        a=f!=g;b=~a
        assert not set(sp[a])&set(sp[b])
        cfg=fit_model([t[a] for t in features],y[a],sp[a],**opts)
        val[b]=calibrated(*[t[b] for t in features],cfg)
    return brief(val,y,sp),val
def check_config(params,options,y,s,f):
    features=tensors(params)
    fit=fit_model(features,y,s,**options)
    pred=calibrated(*features,fit)
    val,p=brief(pred,y,s),None
    check,px=cross(features,y,s,f,**options)
    result=dict(params=params,options=options,calibration=fit,fit=val,cv=check)
    return result,pred,px
def study(recipes,filename):
    y,s,f=train_data()
    logs=[]
    for recipe in recipes:
        ids=recipe.split()
        features=tensors(ids)
        for limit,ridge,residual in [(5.,.04,False),(4.,.05,True),(5.,.05,True),(6.,.05,True),(4.,.012,True),(5.,.012,True)]:
            options=dict(limit=limit,ridge=ridge,residual=residual)
            fit=fit_model(features,y,s,**options)
            pred=calibrated(*features,fit)
            val=brief(pred,y,s)
            check,px=cross(features,y,s,f,**options)
            result=dict(params=ids,options=options,calibration=fit,fit=val,cv=check)
            print(recipe,limit,ridge,int(residual),*(round(check[k],3) for k in ['MAE','PCC','worst','top5','over','under40','mid','mid_MAE']),"full",*(round(val[k],3) for k in ['MAE','worst','over']),flush=True)
            logs.append(result)
    (OUT/filename).write_text(json.dumps(logs,indent=2,allow_nan=False),'utf8')
    return logs
