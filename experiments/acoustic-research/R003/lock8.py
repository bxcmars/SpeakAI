"""Freeze training-only recipe and OOF cue threshold before any test or new human reviews."""
from fit8_final import *
from repeat8 import matched,rank
from scale7 import single_prediction,word_signal
from select3 import intervals
from frames import sha
import sys
def create(path,content):
    if path.exists():
        if path.read_bytes()!=content:raise ValueError(f'Frozen file differs: {path.name}')
    else:
        with path.open('xb') as f:f.write(content)
def choose(version):
    rows=sum([json.loads((OUT/f'repeat8_{k}.json').read_text('utf8')) for k in ('j','k')],[])
    good=[t for t in rows if t['cv']['ok'] and t['cv']['converged']==5]
    assert good
    best=min(good,key=rank)
    heads=best['ids']
    opts=best['opts']
    print('chosen',best)
    y,sp,f=train_data()
    data=tensors(heads)
    aug=tensors(heads,aug=True)
    check,q,aq=matched(data,aug,y,sp,f,opts)
    for key in ['MAE','PCC','worst','over','d95','d95_low']:
        assert abs(check[key]-best['cv'][key])<.0001
    cfg=fit_model(data,y,sp,paired=aug,**opts)
    assert cfg['converged']
    p=calibrated(*data,cfg)
    result=dict(params=heads,options=opts,calibration=cfg,cv=check,fit=brief(p,y,sp),
        speech_guard=json.loads((OUT/'guard8.json').read_text('utf8')),
        selection='MAE + 0.60 positive overage under 40 + 0.17 paired p95 + 0.22 under-40 paired p95')
    grade,words,ordinal,phones,coverage=data
    # Verify unpadded inference of all arrays against batch form.
    z=np.load(OUT/'targets_train.npz')
    assert np.array_equal(z['ids'],np.load(OUT/'cleanfolds/oof0.npz')['ids'])
    for i in range(0,len(y),25):
        nw=z['nw'][i];n=z['n'][i]
        pred=single_prediction(grade[i],words[i,:nw],ordinal[i,:nw],phones[i,:n],coverage[i],result['calibration'])
        assert abs(pred-p[i])<1.e-5
    labels=(z['wf']<6).sum(1)>=3
    conf=word_signal(ordinal)[np.isfinite(ordinal[:,:,1])]
    assert len(conf)==len(labels)
    idx=np.argsort(-conf)
    prec=np.cumsum(labels[idx])/np.arange(1,len(idx)+1)
    ok=(prec>=.65)&(np.arange(1,len(idx)+1)>=.02*len(idx))
    cut=float(conf[idx[np.where(ok)[0][-1]]]) if ok.any() else 2.
    flagged=conf>=cut
    result.update(version=version,train_mean=float(y.mean()),review_cut=cut,
        word_target='at least three of five word accuracy grades below 6/10',
        intervals=intervals(y,q),cv_precision=float(labels[flagged].mean()) if flagged.any() else None,
        cv_recall=float(flagged[labels].mean()),cv_flags=int(flagged.sum()))
    result['train_source']={name:sha(OUT/FOLDERS[name[0]]/('oof'+name[1:]+'.npz')) for name in heads}
    result['assets']={f'{name}_{k}.pt':sha(OUT/FOLDERS[name[0]]/f'g{name[1:]}_{k}.pt') for name in heads for k in range(5)}
    result['cover_sha256']=sha(OUT/'occupancy_frozen.npz')
    result['additional']={n:sha(OUT/n) for n in ('crit4_params.npz','crit6_params.npz','support_trial.npz','phone_margin.py','scale7.py','occupancy.py','word_forest.py','guard8.json','capacity8.py','signal8.py','fit8_final.py','repeat8.py')}
    dest=OUT/('cal'+version+'.json')
    create(dest,json.dumps(result,indent=2,allow_nan=False).encode('utf8'))
    print('training-only configuration',sha(dest),result['cv'],cut)
    np.savez(OUT/f'oof{version}.npz',ids=z['ids'],sp=sp,y=y,p=p,meta_cv=q,coverage=coverage)
if __name__=='__main__':choose(sys.argv[1])
