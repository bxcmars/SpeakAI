from fit9 import B,OUT,np,sys,sha,json,combine as combine9,short,metrics
from fusion14 import fit,apply,basis
from contrast10 import score,comparisons
def combine(models,part='train',view=''):
    a=combine9(models,part,view)
    with np.load(B/(part+'.npz')) as f:a['n']=f['n']
    return a
def fit_group(models):
    name='F14_'+'_'.join(models)
    data=combine(models)
    other=combine(models,view='alt_')
    human=np.load(OUT/'oof3.npz')
    y,sp=human['y'],human['sp']
    f=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    c=np.load(OUT/'occupancy_oof.npz')['coverage']
    aug=np.load(OUT/'occupancy_aug.npz')['coverage']
    z,zz=basis(data,c),basis(other,aug)
    p=np.zeros_like(y);alt=np.zeros_like(y)
    trace=[]
    for j in range(5):
        t=f!=j;u=~t
        assert not set(sp[t])&set(sp[u])
        params=fit(z[t],zz[t],y[t],sp[t])
        p[u]=(z[u]@params['weights']).clip(0,100)
        alt[u]=(zz[u]@params['weights']).clip(0,100)
        trace.append(params)
    frozen=fit(z,zz,y,sp)
    assert np.allclose(apply(data,c,frozen),(z@frozen['weights']).clip(0,100))
    a=short(y,p,sp)
    a['perturb95']=float(np.percentile(abs(alt-p),95))
    a['perturb95_low']=float(np.percentile(abs(alt-p)[y<40],95))
    _,s,u=comparisons()
    assert np.array_equal(data['ids'],u['ids']) and np.max(abs(y-u['raters'][:,0].mean(1)))<1.e-4
    compare=score(y,p,s,2.000001,9.999999)
    print(name,{k:round(v,4) for k,v in a.items()},flush=True)
    print(name,'cross_sentence', {k:round(v,4) for k,v in compare.items()},flush=True)
    result=dict(models=models,params=frozen,mean=float(y.mean()),cv=a,contrast=compare,
       source={k:sha(B/k/'oof.npz') for k in models},cross_fit=trace,code=sha(OUT/'fusion14.py'),guard=json.loads((OUT/'guard8.json').read_text('utf8')))
    (B/f'{name}_cal.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
    np.savez(B/f'{name}_dev.npz',ids=data['ids'],y=y,sp=sp,p=p,alt=alt)
if __name__=='__main__':
    for group in sys.argv[1:]:fit_group(group.split('+'))
