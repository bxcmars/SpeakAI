"""Monotone combination of frozen grade distributions with a separate paired-error objective."""
import numpy as np
KNOTS=np.array([0.,30.,42.,54.,66.,76.,86.,94.,100.])
def basis(data,coverage):
    overall,acc,flu,pros,frac=np.asarray(data['pred'],float).T
    c=np.asarray(coverage,float)
    raw=.30*overall+.70*(.008*acc*c+.1*(flu+pros))
    n=np.asarray(data['nw']).reshape(-1)
    l=np.asarray(data['n']).reshape(-1)
    w=np.asarray(data['word'],float)
    o=np.asarray(data['ordinal'],float)
    ph=np.asarray(data['phones'],float)
    wm=np.arange(o.shape[1])[None,:]<n[:,None]
    pm=np.arange(ph.shape[1])[None,:]<l[:,None]
    a=np.asarray(data['aux'],float)
    assert min(n)>0 and min(l)>0
    def heavy(v):
        return np.sort(np.pad(v,((0,0),(0,2))),axis=1)[:,-2:]
    strong=np.where(wm,o[:,:,1],0.)
    word_bad=np.where(wm,(100.-w)/100.,0.)
    badp=np.where(pm,ph[:,:,0],0.)
    weakp=np.where(pm,ph[:,:,1]+ph[:,:,0],0.)
    two=heavy(strong)
    badw=heavy(word_bad)
    worstp=heavy(badp)
    grouped=np.stack([np.where(wm,o[:,:,k],0.).sum(1)/n for k in range(5)],1)
    totals=np.c_[two,two[:,0]*two[:,1],np.minimum(strong.sum(1),4)*.3,grouped,
        word_bad.sum(1)/n,badw,badp.sum(1)/l,weakp.sum(1)/l,worstp,a,
        (100.-overall)/100.,(100.-.01*acc*c)/100.,(100.-flu)/100.,(100.-pros)/100.,(100.-frac)/100.,(100.-c)/100.]
    steps=np.clip((raw[:,None]-KNOTS[:-1])/np.diff(KNOTS),0,1)
    out=np.c_[steps,np.ones(len(raw)),-totals]
    assert np.isfinite(out).all()
    return out
def apply(data,coverage,cfg):
    return (basis(data,coverage)@np.array(cfg['weights'])).clip(0.,100.)
def objective(z,alt,y,sp):
    # z contains no speaker features. Pairing is a training loss only.
    _,g,count=np.unique(sp,return_inverse=True,return_counts=True)
    g=g.reshape(-1)
    n=len(y)
    scale=np.diff(KNOTS);q=len(scale)
    low=y<40;mid=(y>=40)&(y<60);hi=y>=86
    assert low.any() and mid.any() and hi.any()
    groups=[np.flatnonzero(g==k) for k in range(len(count))]
    r,s=np.concatenate([u[np.array(np.triu_indices(len(u),1))] for u in groups],1)
    dy=y[s]-y[r]
    stable=np.abs(dy)<=2.000001;large=np.abs(dy)>=9.999999
    assert stable.any() and large.any()
    org=np.r_[scale,np.zeros(z.shape[1]-q)]
    bounds=[(.28*v,1.32*v) for v in scale]+[(-14.,16.)]+[(0.,17.)]*(len(org)-q-1)
    jitter=alt-z
    def evaluate(w):
        p=z@w;e=p-y;ae=np.sqrt(e**2+.15)
        cost=(ae+.010*e**2).mean()
        grad=(e/ae+.020*e)/n
        # Respect large changes and avoid inflated scatter for nearly equal human ratings.
        de=e[s]-e[r]
        ad=np.sqrt(de**2+.25)
        cost+=.23*ad.mean()
        gp=.23*de/ad/len(ad)
        tail=(np.abs(de[stable])-3.).clip(0.)
        cost+=.046*np.mean(tail**2)
        gp[stable]+=.092*tail*np.sign(de[stable])/stable.sum()
        dd=dy[large]
        direction=np.sign(dd)
        missed=(.45*np.minimum(20.,np.abs(dd))-direction*(dd+de[large])).clip(0.)
        cost+=.075*np.mean(missed**2)
        gp[large]-=.15*direction*missed/large.sum()
        grad+=np.bincount(s,weights=gp,minlength=n)-np.bincount(r,weights=gp,minlength=n)
        ma=np.bincount(g,weights=ae)/count
        worst=(ma-13.4).clip(0.)
        cost+=.22*np.sum(worst**2)
        grad+=.44*worst[g]*e/ae/count[g]
        lp=max(0.,e[low].clip(0.).mean()-4.5)
        mp=max(0.,-e[mid].mean()-4.)
        hp=max(0.,-e[hi].mean()-4.)
        cost+=1.25*lp*lp+.5*mp*mp+.32*hp*hp
        grad[low]+=2.5*lp*(e[low]>0)/low.sum()
        grad[mid]-=mp/mid.sum()
        grad[hi]-=.64*hp/hi.sum()
        direction_grad=z.T@grad
        delta=jitter@w
        cost+=.04*np.mean(delta**2)
        direction_grad+=.08*(jitter.T@delta)/n
        anchor=w[:q+1].sum()-100.
        steep=w[:q]/scale-1.
        cost+=.10*(steep**2).sum()+.03*anchor**2+.003*w[q]**2+.0018*np.sum(w[q+1:]**2)
        direction_grad[:q]+=.20*steep/scale
        direction_grad[:q+1]+=.06*anchor
        direction_grad[q]+=.006*w[q]
        direction_grad[q+1:]+=.0036*w[q+1:]
        return cost,direction_grad
    return evaluate,org,bounds
def fit(z,alt,y,sp):
    from scipy.optimize import minimize
    loss,start,bounds=objective(z,alt,y,sp)
    sol=minimize(loss,start,jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':1600,'ftol':1.e-11,'maxcor':40,'maxls':60})
    assert sol.success and np.isfinite(sol.x).all(),sol.message
    return dict(weights=sol.x.tolist(),iterations=int(sol.nit),loss=float(sol.fun))
