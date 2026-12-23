"""Real severe word labels independent of sentence score. Split jointly with the other heads."""
from frames import *
from word_forest import *
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
import sys
def score(y,p,n):
    boundaries=np.cumsum(n)-n
    truth=np.add.reduceat(y,boundaries)>=2
    second=np.array([np.sort(r)[-2] if len(r)>1 else 0. for r in np.split(p,boundaries[1:])])
    return dict(pr=float(average_precision_score(y,p)),roc=float(roc_auc_score(y,p)),brier=float(np.mean((y-p)**2)),
          pair_pr=float(average_precision_score(truth,second)),pair_roc=float(roc_auc_score(truth,second)))
def load(part):
    a=dict(np.load(OUT/f'critical_{part}.npz'))
    t=dict(np.load(OUT/f'targets_{part}.npz'))
    assert np.array_equal(a['ids'],t['ids']) and np.array_equal(a['n'],t['nw'])
    assert not a['x'][:,4].any()
    return a,t['wf']
def fit(x,y,seed=817,small=False,soft=False):
    kwargs=dict(max_iter=105 if small else 190,max_leaf_nodes=10 if small else 16,max_depth=6,
          min_samples_leaf=32,l2_regularization=2.,learning_rate=.055,early_stopping=False,random_state=seed)
    model=(HistGradientBoostingRegressor if soft else HistGradientBoostingClassifier)(**kwargs)
    return model.fit(x,y)
def trial():
    a,w=load('train')
    f=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    k=np.repeat(f,a['n'])
    logs=[]
    for lim in [4,6]:
        y=(w<lim).sum(1)>=3
        for width,small,soft in [(42,True,False),(173,True,False),(173,False,False),(173,False,True)]:
            t=time.perf_counter()
            x=a['x'][:,:width]
            p=np.zeros(len(w))
            for g in range(5):
                target=(w<lim).mean(1) if soft else y
                model=fit(x[k!=g],target[k!=g],small=small,soft=soft)
                val=x[k==g]
                expected=model.predict(val) if soft else model.predict_proba(val)[:,1]
                table=encode_forest(model,not soft)
                out=forest(table,val)
                assert np.max(abs(expected-out))<1e-8
                p[k==g]=np.clip(out,0,1)
            info=score(y,p,a['n'])
            code=f'c{lim}_{width}_{int(small)}_{int(soft)}'
            np.savez(OUT/f'{code}.npz',p=p,n=a['n'])
            logs.append(dict(lim=lim,width=width,small=small,soft=soft,name=code,**info))
            print(code,[round(v,4) for v in info.values()],round(time.perf_counter()-t,2),flush=True)
    (OUT/'critical_study.json').write_text(json.dumps(logs,indent=2),'utf8')
def freeze():
    a,w=load('train')
    logs=json.loads((OUT/'critical_study.json').read_text('utf8'))
    for lim in [4,6]:
        # Use discrimination on unseen training speakers. Pair-level discrimination is the primary target.
        choice=max([r for r in logs if r['lim']==lim and not r['soft']],key=lambda r:r['pair_pr']+r['pr']*.5)
        y=(w<lim).sum(1)>=3
        model=fit(a['x'][:,:choice['width']],y,small=choice['small'])
        t=encode_forest(model,True)
        p=OUT/f'crit{lim}_params.npz'
        if not p.exists():np.savez_compressed(p,**t)
        assert all(np.array_equal(np.load(p)[k],v) for k,v in t.items())
        oof=np.load(OUT/(choice['name']+'.npz'))['p']
        np.savez(OUT/f'crit{lim}_oof.npz',p=oof,n=a['n'])
        print(lim,choice['name'],sha(p),flush=True)
def test():
    a,w=load('test')
    for lim in [4,6]:
        y=(w<lim).sum(1)>=3
        par=dict(np.load(OUT/f'crit{lim}_params.npz'))
        p=forest(par,a['x'])
        print(lim,score(y,p,a['n']),flush=True)
        np.savez(OUT/f'crit{lim}_test.npz',p=p,n=a['n'])
if __name__=='__main__':
    for action in sys.argv[1:]:{'trial':trial,'freeze':freeze,'test':test}[action]()
