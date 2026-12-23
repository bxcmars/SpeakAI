"""Shared regression metrics. No classifier fitting or benchmark filtering here."""
from frames import *
from sklearn.metrics import average_precision_score,roc_auc_score
from validation import metrics
import sys
B=OUT/'model9'
def scores_of(y,q,budget=None):
    y=np.array(y,bool);q=np.array(q,float)
    assert len(y)==len(q) and np.isfinite(q).all()
    n=budget or max(1,round(.09*len(q)))
    ix=np.argsort(-q,kind='stable')[:n]
    return dict(n=len(y),count=int(y.sum()),rate=float(y.mean()),ap=float(average_precision_score(y,q)),roc=float(roc_auc_score(y,q)),
             brier=float(((y-q)**2).mean()),budget=len(ix),hits=int(y[ix].sum()),precision=float(y[ix].mean()),recall=float(y[ix].sum()/max(y.sum(),1)))
def stats(part,arrays):
    z=np.load(OUT/f'targets_{part}.npz')
    ph=np.load(OUT/f'restored_{part}.npz')['ph']
    n=z['nw'];np0=z['n']
    assert np.array_equal(z['ids'],arrays['ids'])
    mw=np.arange(20)[None,:]<n[:,None]
    mp=np.arange(arrays['phones'].shape[1])[None,:]<np0[:,None]
    p=arrays['phones'][mp];w=arrays['word'][mw];o=arrays['ordinal'][mw]
    start=n.cumsum()-n
    truth=z['wf'];approved=(ph>=0).all(1)
    v=ph[approved];t=p[approved]
    d={'phones':scores_of((v==0).sum(1)>=3,t[:,0],round(.06*len(v))),'word_mae':float(abs(w-truth.mean(1)*10).mean())}
    for k,lim in enumerate([2,4,6]):
        y=(truth<lim).sum(1)>=3
        d['w'+str(lim)]=scores_of(y,o[:,k],round((.087 if lim==6 else .06)*len(y)))
    pairs=np.add.reduceat((truth<4).sum(1)>=3,start)>=2
    second=np.array([np.sort(s)[-2] if len(s)>1 else 0. for s in np.split(o[:,1],start[1:])])
    d['pair']=scores_of(pairs,second)
    if 'aux' in arrays:
        d['joint']=scores_of(pairs,arrays['aux'][:,0])
        d['under40detector']=scores_of(z['raters'][:,0].mean(1)<40,arrays['aux'][:,2],round(.05*len(n)))
    e=truth.mean(1)*10
    d['severe_word_prediction']=float(w[(truth<4).sum(1)>=3].mean())
    d['good_word_prediction']=float(w[(truth==10).sum(1)>=4].mean())
    d['word_corr']=float(np.corrcoef(w,e)[0,1])
    return d
def baseline(part):
    import fit8_final as ft
    d=ft.tensors(['J1','J3','J5'],part=='train')
    p,w,o,f,c=d
    ords=np.stack([o[:,:,0],o[:,:,4],.68*o[:,:,1]+.32*o[:,:,5]],-1)
    return dict(pred=p,word=w,ordinal=ords,phones=f,ids=np.load(OUT/f'targets_{part}.npz')['ids'])
def show(name,report):
    print(name,*[k+'='+str(round(report[k]['ap'],4))+'('+str(report[k]['hits'])+')' for k in ['phones','w2','w4','w6','pair','joint','under40detector'] if k in report],
        'severe',round(report['severe_word_prediction'],2),'good',round(report['good_word_prediction'],2),'wordMAE',round(report['word_mae'],2),flush=True)
def run(part,recipes):
    for name in recipes:
        if name=='base':a=baseline(part)
        else:a=np.load(B/name/('oof.npz' if part=='train' else part+'.npz'))
        report=stats(part,a)
        show(name,report)
        (B/f'{name}_{part}_metrics.json').write_text(json.dumps(report,allow_nan=False,indent=2),'utf8')
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
