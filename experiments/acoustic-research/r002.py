from r002data import *
from sklearn.ensemble import ExtraTreesRegressor
from collections import Counter
energy=json.loads((out/'energy.json').read_text())
def prepare(rows,hub=None):
    r=[z for z in rows if hub is None or z['id'] in hub]
    x=[]
    for z in r:
        n=z['word_count']
        d=z['duration_seconds']
        q=z['raw_predictions']
        x.append([n,d,n/d,*energy[z['id']],*[q[k] for k in (a,'pronunciation_accuracy','fluency','prosody','completeness')],*(hub[z['id']] if hub else [])])
    return np.array(x),np.array([z['labels'][a] for z in r]),np.array([z['speaker'] for z in r])
def weights(s):
    c=Counter(s)
    return np.array([len(s)/len(c)/c[i] for i in s])
def model(x,y,s,extra=None):
    w=weights(s)
    if extra is not None:
        u,l,g=extra
        x=np.vstack([x,u])
        y=np.r_[y,l]
        w=np.r_[w,weights(g)*.25]
    return ExtraTreesRegressor(n_estimators=100,min_samples_leaf=5,random_state=42).fit(x,y,sample_weight=w)
def metrics(p,y,s):
    e=p-y
    w=weights(s)
    cov=np.cov(y,p,aweights=w)
    per=np.array([abs(e[s==i]).mean() for i in np.unique(s)])
    return np.array([per.mean(),cov[0,1]/np.sqrt(cov[0,0]*cov[1,1]),per.max(),e[y<60].mean()])
def compare(hub=None):
    x,y,s=prepare(sets[0],hub)
    print('fit',x.shape)
    for split in [1,2]:
        u,t,g=prepare(sets[split],hub)
        print('eval',split,u.shape,len(set(g)))
        cols={'energy':slice(0,9),'frozen':slice(0,14)}
        if hub:cols.update(hubert_energy=np.r_[0:9,14:24],fusion=slice(None))
        preds={}
        for key,c in cols.items():
            pred=model(x[:,c],y,s).predict(u[:,c])
            preds[key]=pred
            print(key,metrics(pred,t,g).round(4))
        if hub:
            diff=abs(preds['fusion']-t)-abs(preds['frozen']-t)
            d=np.array([diff[g==i].mean() for i in np.unique(g)])
            print('paired fusion CI',np.percentile(np.random.default_rng(12).choice(d,(3000,len(d))).mean(1),[2.5,97.5]))
def pseudo():
    x,y,s=prepare(sets[0])
    trials=[]
    for seed in range(10):
        mask=np.isin(s,np.random.default_rng(seed).permutation(np.unique(s))[:24])
        teacher=model(x[mask],y[mask],s[mask])
        pool=x[~mask]
        votes=np.array([tree.predict(pool) for tree in teacher.estimators_])
        conf=votes.std(0)
        keep=conf<=np.median(conf)
        labels=votes.mean(0)
        student=model(x[mask],y[mask],s[mask],(pool[keep],labels[keep],s[~mask][keep]))
        row=[mask.sum(),keep.sum(),abs(labels[keep]-y[~mask][keep]).mean(),(y[~mask][keep]<60).mean(),(y[~mask]<60).mean()]
        for split in [1,2]:
            u,t,g=prepare(sets[split])
            for learner in (teacher,student):row.extend(metrics(learner.predict(u),t,g))
        trials.append(row)
    z=np.array(trials)
    print('mean across 10',z.mean(0).round(4))
    for i in [5,13]:print('student minus teacher MAE', (z[:,i+4]-z[:,i]).round(4))
    np.savetxt(out/'r002seeds.csv',z,delimiter=',',header='labeled,pseudo,pseudoMAE,keptLow,poolLow,'+','.join(k+'_'+j+'_'+m for k in ['dev','test'] for j in ['teacher','student'] for m in ['MAE','PCC','worst','lowBias']))
if __name__=='__main__':
    if 'hub' in sys.argv:
        h=dict(json.loads(line) for line in (out/'r002hub.jsonl').read_text().splitlines())
        assert len(h)==sum(min(4,n) for n in Counter(z['speaker'] for rows in sets for z in rows).values())
        compare(h)
    else:
        compare()
        pseudo()
