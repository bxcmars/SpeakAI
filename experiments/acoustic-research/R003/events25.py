"""Matched comparisons of human labelled deletions and substitutions. No use of sentence scores."""
import numpy as np
def attach(x,meta,aux,count):
    if count not in (0,12,51):raise ValueError('unknown attachment')
    for k in 'ids n tar wi'.split():
        if not np.array_equal(meta[k],aux[k]):raise ValueError('mismatch '+k)
    a=aux['x']
    if len(x)!=sum(meta['n']) or a.shape!=(len(x),51) or not np.isfinite(a).all():raise ValueError('invalid CTC')
    return np.column_stack((x,a[:,:count]))
def paired_counts(y,a,b,person,k,reps=2000):
    y=np.asarray(y,bool);sp,g=np.unique(person,return_inverse=True)
    order=[np.argsort(-x,kind='stable') for x in (a,b)]
    def flagged(u):return np.isin(np.arange(len(y)),u[:k])&y
    x,z=map(flagged,order)
    ci=[];rng=np.random.default_rng(25)
    for _ in range(reps):
        w=np.bincount(rng.integers(len(sp),size=len(sp)),minlength=len(sp))[g]
        budget=round(w.sum()*k/len(w))
        def hits(ix):
            ends=w[ix].cumsum()
            j=np.searchsorted(ends,budget,side='left')
            return np.dot(w[ix[:j]],y[ix[:j]])+(budget-(ends[j-1] if j else 0))*y[ix[j]]
        ci.append((hits(order[1])-hits(order[0]))*k/max(budget,1))
    return dict(common=int((x&z).sum()),won=int((z&~x).sum()),lost=int((x&~z).sum()),
        total_change=int(z.sum()-x.sum()),by_person_95CI=np.percentile(ci,[2.5,97.5]).tolist())
def run():
    from fit_types15 import fit,predict,check,targets,GroupKFold,B,OUT,sha,json,make_inputs
    def pack(part):
        z=dict(np.load(B/f'{part}.npz'))
        a=dict(np.load(B/f'evidence25_{part}.npz'))
        assert a['inventory']==sha(B/f'{part}.npz') and a['source']==sha(OUT/'gop22.py')
        return z,make_inputs(z),a
    z,base,aux=pack('epa')
    labels=z['labels'];n=z['n']
    p={};reports={}
    for count in (0,12,51):
        name='c'+str(count)
        x=attach(base,z,aux,count);d={}
        for key,group in [('speaker',z['speaker']),('prompt',np.array([v.split('_')[-1] for v in z['ids']]))]:
            sp=np.repeat(group,n)
            q=np.full((len(x),3),np.nan)
            for tr,te in GroupKFold(5).split(x,labels,sp):
                assert not set(sp[te])&set(sp[tr])
                spec=fit(x,labels,np.isin(np.arange(len(x)),tr))
                q[te]=predict(x[te],spec)
            assert np.isfinite(q).all() and np.allclose(q.sum(1),1.)
            if count==0:np.testing.assert_allclose(q,np.load(B/f'word_type_oof_{key}.npz')['p'],atol=1e-8)
            d[key]=check(labels[None,:],q[None,:,:],name+' '+key)
            np.savez(B/f'events25_{name}_{key}.npz',p=q,y=labels)
        spec=fit(x,labels,labels>=0)
        np.savez(B/f'events25_{name}.npz',**spec)
        d['sha']=sha(B/f'events25_{name}.npz')
        reports[name]=d
    a,bb,aa=pack('arc')
    rows,w,gold=targets()
    valid=np.arange(gold.shape[1])[None,:]<a['n'][:,None]
    people=np.array([r['speaker'] for r in rows])
    for count in (0,12,51):
        name='c'+str(count)
        spec=np.load(B/f'events25_{name}.npz')
        z=predict(attach(bb,a,aa,count),spec)
        u=np.zeros((*valid.shape,3));u[valid]=z
        if not count:np.testing.assert_allclose(u,np.load(B/'phone_types15_arc.npz')['p'],atol=1e-8)
        reports[name]['arc']=check(gold,u,name+' ARC')
        p[name]=u
        np.savez(B/f'events25_{name}_arc.npz',p=u,ids=a['ids'])
    for name in ['c12','c51']:
        paired={}
        for key,valid,y,channel in [('delAll',gold>=0,gold==2,2),('sub',(gold>=0)&(gold!=2),gold==1,1),('phone',gold>=0,gold>0,0)]:
            def ph(key):
                u=p[key][:,:,channel][valid]
                return u if channel else 1-u
            paired[key]=paired_counts(y[valid],ph('c0'),ph(name),np.broadcast_to(people[:,None],gold.shape)[valid],round(.06*valid.sum()))
            print(name,key,paired[key],flush=True)
        reports[name]['comparison']=paired
    (B/'events25.json').write_text(json.dumps(reports,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run()
