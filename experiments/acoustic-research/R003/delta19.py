"""One prespecified shrinkage diagnostic. Never infer a score from identity or prompt."""
import numpy as np,json
from itertools import combinations
def paired(sp):
    return np.array([ij for s in np.unique(sp) for ij in combinations(np.flatnonzero(sp==s),2)],dtype=int).reshape(-1,2)
def estimate(x,y,s):
    idx=paired(s)
    keep=(x>=60)
    i,j=idx[keep[idx].all(1)].T
    v=x[i]-x[j];w=y[i]-y[j]
    if not len(v) or v@v<1e-6:raise ValueError('No genuine within-speaker contrasts')
    beta=float(np.clip(w@v/(v@v),0.,1.))
    center=float(np.median(y[keep]-beta*x[keep])/max(1.-beta,1e-5))
    return dict(slope=beta,center=float(np.clip(center,70.,90.)),count=len(v))
def correct(x,d,cfg):
    severe=d['ordinal'][:,:,1]
    n=np.asarray(d['nw']).reshape(-1)
    expected=(severe*(np.arange(severe.shape[1])[None,:]<n[:,None])).sum(1)
    u=np.clip((x-50.)/20.,0.,1.)
    w=np.exp(-expected)*u*u*(3.-2.*u)
    return np.clip(x+w*(1.-cfg['slope'])*(cfg['center']-x),0.,100.)
def run():
    from fit9 import B,OUT,combine,short,sha
    from contrast10 import score
    d=combine(['e1','e2'])
    a=np.load(B/'e1_e2_dev.npz')
    x=a['p'];y=a['y'];s=a['sp']
    folds=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    assert np.array_equal(d['ids'],a['ids'])
    p=np.full_like(x,np.nan);cfg=[]
    for k in range(5):
        tr=folds!=k;ev=~tr
        assert not set(s[ev])&set(s[tr])
        c=estimate(x[tr],y[tr],s[tr]);cfg.append(c)
        p[ev]=correct(x,d,c)[ev]
    indices=paired(s)
    assert len(indices)==23750 and np.isfinite(p).all()
    def stats(q):
        base=score(y,q,indices,2.000001,9.999999)
        return dict(**short(y,q,s),**base)
    original=stats(x);final=stats(p)
    checks=dict(large=final['large_delta_mae']<=original['large_delta_mae']+.5,mae=final['MAE']<=original['MAE']+.15,
          direction=final['large_direction']>=.8,delta=final['delta_mae']<original['delta_mae'],tied=final['tied95']<original['tied95'],
          low=final['over']<=8,other=final['worst']<=15 and final['improvement']>=.3 and final['PCC']>=.8)
    results=dict(train_diagnostic='not nested; other utterances by the same speaker, never a proof of true progress',
       folds=cfg,model=estimate(x,y,s),baseline=original,trial=final,checks=checks,eligible=all(checks.values()),
       sources={f:sha(B/f) for f in ['e1_e2_dev.npz','e1/oof.npz','e2/oof.npz']})
    (B/'delta19.json').write_text(json.dumps(results,indent=2,allow_nan=False),'utf8')
    np.savez(B/'delta19_dev.npz',p=p,ids=d['ids'],y=y,sp=s)
    print(results['model'],checks)
    for k in ['MAE','PCC','worst','over','delta_mae','tied95','large_delta_mae','large_direction','large_mid_pred','large_mid_true']:
        print(k,round(original[k],4),round(final[k],4))
if __name__=='__main__':run()
