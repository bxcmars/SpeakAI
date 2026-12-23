"""User's Dec 17 2026 acceptance metrics. No numeric gate authorizes deployment."""
import numpy as np
def icc_stats(matrix,verified_design=False):
    x=np.asarray(matrix,dtype=float)
    if x.ndim!=2 or min(x.shape)<2 or not np.isfinite(x).all() or x.min()<0 or x.max()>100:raise ValueError("Incomplete or invalid rating panel")
    n,k=x.shape
    mu=x.mean()
    means=x.mean(1)
    msr=k*((means-mu)**2).sum()/(n-1)
    within=((x-means[:,None])**2).sum()
    def ss(t):return n*((t.mean(0)-mu)**2).sum()
    def ratio(a,b):return float(a/b) if b>1.e-12 else None
    def absolute(b):
        msc=b/(k-1)
        mse=(within-b)/((n-1)*(k-1))
        return (ratio(msr-mse,msr+(k-1)*mse+k*(msc-mse)/n),ratio(msr-mse,msr+(msc-mse)/n))
    single,average=absolute(ss(x))
    # Unknown column order. Column SS cannot be negative. Sorting each row the same
    # way maximizes column SS by rearrangement. ICC(A,k) is nondecreasing in that SS
    # because its numerator and denominator have equal slope and D-N>=0.
    low=absolute(0)[1]
    high=absolute(ss(np.sort(x,axis=1)))[1]
    return dict(n=n,k=k,ICC_A1=single,ICC_Ak=average,permutation_bounds=[low,high],
        ICC_1k=ratio(msr-within/(n*(k-1)),msr),range_mean=float(np.ptp(x,axis=1).mean()),
        score_span=float(np.ptp(means)),position_means=x.mean(0).tolist(),
        verified_design=bool(verified_design),confirmed_design_ICC=average if verified_design else None)
def summarize(y,p,sp,mask):
    a=mask&np.isfinite(p)
    diff=(p-y)[a]
    n=len(diff)
    return dict(all=int(mask.sum()),n=n,denominator_speakers=len(set(sp[mask])),speakers=len(set(sp[a])),
        coverage=n/int(mask.sum()) if mask.any() else None,
        positive_mean=float(diff.clip(min=0).mean()) if n else None,
        conditional_positive_mean=float(diff[diff>0].mean()) if (diff>0).any() else None,
        over_count=int(sum(diff>0)),signed_mean=float(diff.mean()) if n else None,MAE=float(abs(diff).mean()) if n else None)
def metrics(y,p,sp,prior):
    y,p,sp=np.asarray(y,float),np.asarray(p,float),np.asarray(sp)
    if not (y.ndim==1 and len(y)>0 and y.shape==p.shape==sp.shape and np.isfinite(y).all() and 0<=prior<=100):raise ValueError('Targets or fixed prior')
    if (y<0).any() or (y>100).any() or np.isinf(p).any() or (p<0).any() or (p>100).any():raise ValueError('Out of range')
    ok=np.isfinite(p)
    low=summarize(y,p,sp,y<40)
    bins={str(lo):summarize(y,p,sp,(y>=lo)&(y<hi)) for lo,hi in [(0,20),(20,40),(40,60),(60,80),(80,101)]}
    d=dict(n=int(ok.sum()),all=len(y),coverage=float(ok.mean()),speakers=len(set(sp[ok])),all_speakers=len(set(sp)),fixed_mean=float(prior),
        under40=low,bins=bins,performance_pass=False)
    if not ok.any():return d
    a,b=y[ok],p[ok]
    speakers,g,count=np.unique(sp[ok],return_inverse=True,return_counts=True)
    g=g.reshape(-1)
    mae=np.bincount(g,weights=abs(a-b))/count
    baseline=np.bincount(g,weights=abs(a-prior))/count
    def corr(x,y,w):
        m=x-np.average(x,weights=w);n=y-np.average(y,weights=w)
        den=np.sqrt(np.sum(w*m*m)*np.sum(w*n*n))
        return float(np.sum(w*m*n)/den) if den>1.e-12 else None
    d.update(MAE=float(mae.mean()),PCC=corr(a,b,1/count[g]),worst=float(mae.max()),
        worst_n=int(count[mae.argmax()]),top5=float(np.sort(mae)[-5:].mean()),
        base_MAE=float(baseline.mean()),improvement=float(1-mae.mean()/baseline.mean()) if baseline.sum()>0 else None,
        micro_MAE=float(abs(a-b).mean()),micro_PCC=corr(a,b,np.ones(len(a))),bias=float((b-a).mean()),
        percentiles_abs_error=np.percentile(abs(a-b),[50,90,95,99,100]).tolist())
    checks=dict(MAE=d['MAE']<=8,worst=d['worst']<=15,PCC=d['PCC']>=.8 if d['PCC'] is not None else None,
        improvement=d['improvement']>=.3 if d['improvement'] is not None else None,
        under40=low['positive_mean']<=8 if low['n'] else None)
    d['checks']=checks
    d['performance_pass']=all(value is True for value in checks.values()) and d['speakers']==d['all_speakers']
    return d
def clustered_icc(x,sp,seed=20261217,reps=1500):
    groups=[x[sp==k] for k in np.unique(sp)]
    rng=np.random.default_rng(seed)
    a=[]
    for _ in range(reps):
        t=icc_stats(np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]))
        if t['ICC_Ak'] is not None:a.append([t['ICC_Ak'],t['permutation_bounds'][0]])
    return dict(reps=len(a),intervals=np.percentile(a,[2.5,97.5],axis=0).T.tolist() if a else [])

