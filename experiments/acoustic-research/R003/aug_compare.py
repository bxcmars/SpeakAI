"""Cross-fold pairs to select a stable calibrated recipe, using training speakers only."""
from fit7 import *
from study7 import CHOICES
import sys
_SHIFTS=[]
def cross_pair(ids,limit=4.,ridge=.05):
    y,sp,f=train_data()
    features=tensors(ids)
    aug=tensors(ids,aug=True)
    p=np.zeros(len(y));b=np.zeros_like(p)
    for k in range(5):
        tr=f!=k;te=~tr
        c=fit_model([x[tr] for x in features],y[tr],sp[tr],limit=limit,ridge=ridge,residual=True)
        p[te]=calibrated(*[v[te] for v in features],c)
        b[te]=calibrated(*[v[te] for v in aug],c)
    dif=b-p
    q=brief(p,y,sp)
    shift=_SHIFTS
    for k in ([] if shift else np.load(OUT/'targets_train.npz')['ids']):
        with np.load(OUT/'voice_variants/augment'/(k+'.npz')) as z:shift.append(json.loads(str(z['info']))['factors']['variant'][1]>1)
    high=np.array(shift)
    q.update(abs50=float(np.median(abs(dif))),abs95=float(np.percentile(abs(dif),95)),up=float(dif[high].mean()),
        down=float(dif[~high].mean()),low95=float(np.percentile(abs(dif[y<40]),95)),low_up=float(dif[high&(y<40)].mean()),
        gt8=int((abs(dif)>8).sum()),max=float(abs(dif).max()))
    return q
def run(phase):
    choices=[s for s in CHOICES if ('K' in s)==(phase=='mix')]
    results=[]
    for h in choices:
        ids=h.split()
        for l,r in [(4.,.05),(4.,.14)]:
            q=cross_pair(ids,l,r)
            obj=dict(params=ids,limit=l,ridge=r,cv=q)
            results.append(obj)
            print(h,r,*[round(q[t],3) for t in ['MAE','PCC','worst','over','abs50','abs95','low95','low_up','gt8']],flush=True)
    (OUT/('paired_summary_'+phase+'.json')).write_text(json.dumps(results,indent=2),'utf8')
if __name__=='__main__':
    for z in sys.argv[1:]:run(z)
