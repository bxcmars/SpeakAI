"""Single fixed calibration for all acoustic experiments using conditional out-of-fold speaker estimates."""
from frames import *
from scipy.optimize import minimize
from validation import metrics
from measure9 import B,stats,show
from scale9 import KNOTS,basis,apply
from capacity8 import sparse_guard,adjust
import sys
def combine(models,part='train',view=''):
    arr={}
    for j,name in enumerate(models):
        path=B/name/('oof.npz' if part=='train' else part+'.npz')
        with np.load(path) as u:
            if j==0:arr['ids']=u['ids']
            else:assert np.array_equal(arr['ids'],u['ids'])
            if part=='train':
                assert np.array_equal(u['fold'],np.load(OUT/'cleanfolds/oof0.npz')['fold'])
            for key in ['pred','ordinal','word','phones','aux']:
                value=u[view+key].astype(float)
                if j==0:arr[key]=value/len(models)
                else:arr[key]+=value/len(models)
    with np.load(B/(part+'.npz')) as d:
        assert np.array_equal(arr['ids'],d['ids'])
        arr['nw']=d['nw']
    return arr
def fit(z,alt,y,sp):
    g=np.unique(sp,return_inverse=True)[1].reshape(-1)
    count=np.bincount(g)
    q=len(KNOTS)-1
    scales=np.diff(KNOTS)
    low=y<40;mid=(y>=40)&(y<60)
    initial=np.r_[scales,np.zeros(z.shape[1]-q)]
    changes=alt-z
    def objective(w):
        e=z@w-y
        ab=np.sqrt(e*e+.15)
        val=(ab+.010*e*e).mean()
        ge=(e/ab+.02*e)/len(y)
        ma=np.bincount(g,weights=ab)/count
        penalty=np.maximum(0.,ma-13.4)
        val+=.18*(penalty**2).sum()
        ge+=.36*penalty[g]*e/ab/count[g]
        hi=max(0.,e[low].clip(0).mean()-3.8)
        lo=max(0.,-e[mid].mean()-4.5)
        val+=1.1*hi**2+.35*lo**2
        ge[low]+=2.2*hi*(e[low]>0)/low.sum()
        ge[mid]-=.7*lo/mid.sum()
        gw=z.T@ge
        diff=changes@w
        val+=.018*np.mean(diff**2)
        gw+=.036*(changes.T@diff)/len(y)
        steep=w[:q]/scales-1.
        val+=.13*(steep**2).sum()
        gw[:q]+=.26*steep/scales
        anchor=w[:q+1].sum()-100.
        val+=.035*anchor**2+.008*w[q]**2+.0035*(w[q+1:]**2).sum()
        gw[:q+1]+=.07*anchor
        gw[q]+=.016*w[q]
        gw[q+1:]+=.007*w[q+1:]
        return val,gw
    bounds=[(.50*v,1.44*v) for v in scales]+[(-8.,8.)]+[(-12.,0.)]*(len(initial)-q-1)
    sol=minimize(objective,initial,jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':1400,'ftol':1.e-11,'maxcor':30,'maxls':60})
    assert sol.success and np.isfinite(sol.x).all(),sol.message
    return dict(weights=sol.x.tolist(),iterations=int(sol.nit),loss=float(sol.fun))
def short(y,p,sp):
    d=metrics(y,p,sp,y.mean())
    return dict(MAE=d['MAE'],PCC=d['PCC'],worst=d['worst'],improvement=d['improvement'],over=d['under40']['positive_mean'],
         low_signed=d['under40']['signed_mean'],mid=d['bins']['40']['signed_mean'],midMAE=d['bins']['40']['MAE'],bias=d['bias'])
def evaluate(models):
    data=combine(models)
    alt=combine(models,view='alt_')
    p0=np.load(OUT/'oof3.npz')
    y,sp=p0['y'],p0['sp']
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    c=np.load(OUT/'occupancy_oof.npz')['coverage']
    z=basis(data,c)
    zz=basis(alt,np.load(OUT/'occupancy_aug.npz')['coverage'])
    p=np.zeros(len(y));a=np.zeros(len(y))
    for k in range(5):
        tr=fold!=k;te=~tr
        assert not set(sp[tr])&set(sp[te])
        cfg=fit(z[tr],zz[tr],y[tr],sp[tr])
        p[te]=(z[te]@cfg['weights']).clip(0,100)
        a[te]=(zz[te]@cfg['weights']).clip(0,100)
    cfg=fit(z,zz,y,sp)
    score=apply(data,c,cfg)
    assert np.allclose(score,(z@cfg['weights']).clip(0,100))
    local=stats('train',data)
    overall=short(y,p,sp)
    overall['d95']=float(np.percentile(abs(a-p),95))
    overall['d95_low']=float(np.percentile(abs(a[y<40]-p[y<40]),95))
    overall['gt8']=int((abs(a-p)>8).sum())
    group='_'.join(models)
    print(group,'raw',*[round(v,4) for v in short(y,data['pred'][:,0],sp).values()],flush=True)
    print(group,'cv',*[round(v,4) for v in overall.values()],flush=True)
    show(group,local)
    inputs={k:sha(B/k/'oof.npz') for k in models}
    result=dict(models=models,params=cfg,mean=float(y.mean()),cv=overall,raw=short(y,data['pred'][:,0],sp),local=local,source=inputs,
        guard=json.loads((OUT/'guard8.json').read_text('utf8')))
    (B/f'{group}_cal.json').write_text(json.dumps(result,indent=2),'utf8')
    np.savez(B/f'{group}_dev.npz',p=p,alt=a,sp=sp,y=y,ids=data['ids'])
    return result
if __name__=='__main__':
    for arg in sys.argv[1:]:evaluate(arg.split('+'))
