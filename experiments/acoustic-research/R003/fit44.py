"""Fit a passage evidence bridge with original out-of-fold estimates. No new short models or artificial targets."""
from capture44 import HERE,STORE,dump,read,sources,digest
from bridge44 import apply,phone_matrix,word_matrix,accuracy_matrix,physical,ensure
import numpy as np
from scipy.optimize import nnls
from pathlib import Path
CONFIG=STORE/'bridge.json'
def fit(x,y):
    center=x.mean(0)
    coef,_=nnls(x-center,y-y.mean())
    return [float(y.mean()-center@coef)]+coef.tolist()
def load_inputs(part):
    ensure(part in ('train','test'),'split')
    train=part=='train'
    zname='oof' if train else 'test'
    path=['targets_'+part+'.npz','restored_'+part+'.npz','model9/e1/'+zname+'.npz','model9/e2/'+zname+'.npz',
            'model9/e1_e2_dev.npz' if train else 'selected9.npz','occupancy_'+('oof' if train else 'test')+'.npz']
    z,r,a,b,y,cp=[np.load(HERE/p,allow_pickle=False) for p in path]
    ids=z['ids'];sp=y['sp']
    ensure(len(np.unique(ids))==len(ids)==2500 and len(set(sp))==125 and all(np.array_equal(ix['ids'],ids) for ix in (r,a,b,y)),'order')
    if train:
        old=np.load(HERE/'cleanfolds/oof0.npz')
        ensure(np.array_equal(old['ids'],ids) and np.array_equal(old['fold'],a['fold']) and np.array_equal(old['fold'],b['fold'])
               and len(set(zip(sp,old['fold'])))==125 and len(np.unique(old['fold']))==5,'speaker_fold')
    n,nw=z['n'].astype(int),z['nw'].astype(int)
    wi=r['wi'];counts=r['wlen'].astype(int)
    ensure(np.array_equal(np.add.reduceat(counts,nw.cumsum()-nw),n) and len(wi)==sum(n)
          and np.array_equal(wi,np.repeat(np.arange(sum(nw))-np.repeat(nw.cumsum()-nw,nw),counts)),'inconsistent_phone_groups')
    target=z['raters'].mean(2);c=cp['coverage'].astype(float)
    ensure(np.allclose(target[:,0],y['y'],rtol=0,atol=1.e-5),'nonmatching_expert_labels')
    if not train:ensure(np.array_equal(y['completion'],c),'inconsistent_completion')
    pred={k:(a[k].astype(float)+b[k].astype(float))*.5 for k in ['pred','word','ordinal','phones','aux']}
    if not train:
        from scale9 import apply as short_9
        cal=read(HERE/'cal9.json')
        computed=short_9(pred|dict(nw=nw),c,cal['calibration'])
        ensure(np.allclose(computed,y['before'],rtol=0,atol=.0001),'not_the_historical_short_prediction')
    words=np.arange(pred['word'].shape[1])[None,:]<nw[:,None]
    phones=np.arange(pred['phones'].shape[1])[None,:]<n[:,None]
    return dict(ids=ids,sp=sp,phones=pred['phones'][phones],word=pred['word'][words],ordinal=pred['ordinal'][words],
        pred=pred['pred'],target=target,ph=r['ph'],wf=z['wf'],n=n,nw=nw,counts=counts,completion=c,wi=wi,
        before=y['p' if train else 'before'],short=y['p'],cap=np.full(len(c),100.) if train else y['cap'],
        hashes={p:digest(HERE/p) for p in path})
def predict(x,cfg=None):
    fitting=cfg is None
    cfg={} if fitting else dict(cfg)
    # A -1 is an unlabelled phone, never an erroneous one.
    mask=(x['ph']>=0).all(axis=1)
    pmat=phone_matrix(x['phones'])
    if fitting:cfg['phone']=fit(pmat[mask],50*x['ph'][mask].mean(axis=1))
    phone=apply(pmat,cfg['phone'])
    wmat=word_matrix(x['word'],x['ordinal'],phone,x['counts'])
    if fitting:cfg['word']=fit(wmat,10*x['wf'].mean(axis=1))
    word=apply(wmat,cfg['word'])
    c=x['completion'];cap=x['cap'];g=x['pred']
    amat=accuracy_matrix(g,x['before'],c,word,phone,x['nw'],x['n'])
    if fitting:cfg['accuracy']=fit(amat,x['target'][:,1])
    acc=apply(amat,cfg['accuracy'])
    factor=np.minimum(1.,cap/np.maximum(c,1.e-6))
    yhat=physical(acc,np.minimum(c,cap),factor*g[:,2],factor*g[:,3])
    return cfg,dict(accuracy=acc,estimate=yhat,phone=phone,mask=mask,word=word)
def fit_config():
    train=load_inputs('train')
    cfg,stats=predict(train)
    dev=list(sources('dev'))
    ensure(len(dev)==12,'unexpected_development_examples')
    times={}
    for k in ('sentence','paragraph'):
        pauses=[t.get('speech_break_seconds') or 0. for *_,r in dev for t in r['transitions'] if t['kind']==k]
        times[k]=dict(count=len(pauses),p95_s=round(float(np.percentile(pauses,95)),6))
    packet=cfg|dict(version='R003.44',protocol_sha=digest(HERE/'方案44.md'),short_model='speakai-en-R003.9',
       train= dict(utterances=len(train['ids']),speakers=len(set(train['sp'])),labeled_phones=int(sum(stats['mask'])),
       unlabelled_phones=int(sum(~stats['mask'])),words=len(train['wf']),prior=float(train['target'][:,0].mean())),
       training_sources=train['hashes'],pause=times,transition_sources={key:digest(src) for key,_,src,_ in dev},
       official_score=None,whole_score_enabled=False,whole_label_count=0)
    dump(CONFIG,packet)
    print('Saved',CONFIG.name,digest(CONFIG))
    for k in ['phone','word','accuracy','train','pause']:print(k,packet[k])
if __name__=='__main__':fit_config()
