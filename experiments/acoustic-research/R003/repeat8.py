"""Speaker cross-fit on training data. Calibration CV is conditional on existing OOF acoustic heads."""
from fit8_final import OUT,tensors,train_data,brief,fit_model,calibrated,np,json
import sys,time,itertools
def matched(features,other,y,s,f,opts):
    p=np.zeros_like(y);q=np.zeros_like(y)
    status=[]
    for k in range(5):
        a=f!=k;b=~a
        assert not set(s[a])&set(s[b])
        cfg=fit_model([u[a] for u in features],y[a],s[a],paired=[u[a] for u in other],**opts)
        status.append(cfg['converged'])
        p[b]=calibrated(*[v[b] for v in features],cfg)
        q[b]=calibrated(*[v[b] for v in other],cfg)
    r=brief(p,y,s)
    d=abs(p-q)
    r.update(d50=float(np.median(d)),d95=float(np.percentile(d,95)),d99=float(np.percentile(d,99)),d95_low=float(np.percentile(d[y<40],95)),
         worst_nuisance=float(d.max()),gt8=int(sum(d>8)),low17=float(np.maximum(p-y-17,0)[y<40].mean()),converged=sum(status))
    r['ok']=bool(r['MAE']<=5.75 and r['worst']<=15 and r['over']<=4.5 and r['mid']>=-5)
    return r,p,q
def batch(name):
    y,s,f=train_data()
    options={
        'j':['J1 J3 J5','J2 J3 J4 J5','J0 J1 J2 J3 J4 J5','J3 J5','J1 J3 J4 J5'],
        'k':['J3 J4 J5 K1 K3 K5','J1 J3 J4 J5 K0 K1','J1 J3 J5 K1 K3 K5','J3 J5 K3 K5','K0 K1 K2 K3 K4 K5']}
    tic=time.perf_counter()
    path=OUT/f'study8_{name}.jsonl'
    done=[json.loads(v) for v in path.read_text('utf8').splitlines()] if path.is_file() else []
    for recipe in options[name]:
        ids=recipe.split()
        a=tensors(ids);b=tensors(ids,aug=True)
        for lim in [4.,3.5,3.]:
            for ridge,stability,risk in [(.14,0.,0.),(.12,.20,0.),(.12,.55,0.),(.06,.27,.002),(.06,.5,.005),(.15,.75,.005),(.1,.82,.0015),(.05,.12,.003)]:
                opts=dict(limit=lim,ridge=ridge,stability=stability,risk=risk)
                if any(t['opts']==opts and t['ids']==ids for t in done):continue
                r,p,q=matched(a,b,y,s,f,opts)
                fields=['MAE','worst','over','mid','d95','d95_low','gt8','low17']
                print(round(time.perf_counter()-tic,1),recipe,lim,ridge,stability,risk,int(r['ok']),*[round(r[k],3) for k in fields],flush=True)
                with path.open('a',encoding='utf8') as dest:
                    print(json.dumps(dict(ids=ids,opts=opts,cv=r),allow_nan=False),file=dest)
def rank(q):
    r=q['cv']
    return r['d95_low']*.22+r['d95']*.17+r['MAE']+r['over']*.6
def remeasure(name):
    y,s,f=train_data()
    path=OUT/f'study8_{name}.jsonl'
    original=[json.loads(z) for z in path.read_text('utf8').splitlines()]
    assert len(original)==120
    eligible=sorted([r for r in original if r['cv']['ok']],key=rank)
    # Also repeat the best of each family and an exact V7 baseline.
    todo=eligible[:10]
    for recipe in sorted({tuple(r['ids']) for r in eligible}):
        top=next(r for r in eligible if tuple(r['ids'])==recipe)
        if top not in todo:todo.append(top)
    if original[0] not in todo:todo.append(original[0])
    dest=OUT/f'repeat8_{name}.json'
    result=[];cache={}
    for row in todo:
        ids=row['ids']
        if tuple(ids) not in cache:cache[tuple(ids)]=tensors(ids),tensors(ids,aug=True)
        a,b=cache[tuple(ids)]
        r,p,q=matched(a,b,y,s,f,row['opts'])
        print(name,ids,row['opts'],r['converged'],*[round(r[k],3) for k in ['MAE','PCC','worst','over','mid','d95','d95_low']],flush=True)
        result.append(dict(ids=ids,opts=row['opts'],cv=r))
    result=sorted(result,key=rank)
    dest.write_text(json.dumps(result,indent=2),'utf8')
if __name__=='__main__':
    for n in sys.argv[1:]:remeasure(n)

