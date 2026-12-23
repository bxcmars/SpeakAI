"""Frozen per-phone deletion evidence on exactly the original 5,000 prompt controls."""
from units import segments,window,softmax
from phone_margin import word_margins
from occupancy_inputs import insert,defaultdict,load_rows
from frames import *
from types15 import predict,make_inputs
B=OUT/'model9'
def condition(q,zz,text,words):
    ix,tar,wi,num,_=segments(np.zeros((len(q),1),'float32'),q,text)
    margins=word_margins(q,zz,tar,wi,words)
    prob=window(softmax(zz*.55,axis=-1),ix-1,3).astype('float16')
    return dict(tar=tar,wi=wi,num=num,zip=prob,margins=margins)
def reference():
    dest=B/'missing15.npz'
    if dest.exists():print(sha(dest));return
    rows=[r for r in load_rows() if r['split']=='train']
    by=defaultdict(list)
    for j,r in enumerate(rows):by[r['speaker']].append(j)
    data=np.load(OUT/'occupancy_train.npz')
    ids=data['ids'];a=data['missing'];n=data['n'];b=n.cumsum()-n;w=data['x']
    orig=np.load(B/'train.npz');s=orig['nw'].cumsum()-orig['nw'];tw=orig['margins'];tn=orig['n'];tns=tn.cumsum()-tn
    raw={key:orig[key] for key in ('tar','wi','num','zip','margins')}
    out=[];start=time.perf_counter()
    for i,r in enumerate(rows):
        k=r['id'];assert k==orig['ids'][i]
        with np.load(OUT/'neutral'/(k+'.npz')) as z,np.load(OUT/'zip'/(k+'.npz')) as u:
            q=z['logits'];zz=u['p0']
        if i%125==0:
            slot=slice(s[i],s[i]+orig['nw'][i]);si=slice(tns[i],tns[i]+tn[i])
            test=condition(q,zz,r['reference'],tw[slot,:42])
            for key,v in test.items():
                t=raw[key][slot] if key=='margins' else raw[key][si]
                if key=='zip':t=t[:,:127]
                np.testing.assert_allclose(t,v,atol=.0002,rtol=.0001)
        for phase in (0,1):
            j=i*2+phase;sl=slice(b[j],b[j]+n[j])
            text,label=insert(i,rows,by,phase)
            assert ids[j]==k and np.array_equal(a[sl],label)
            cur=condition(q,zz,text,w[sl])
            assert len(cur['margins'])==n[j]
            out.append(cur)
        if (i+1)%250==0:print('controls',i+1,round(time.perf_counter()-start,1),flush=True)
    fields={k:np.concatenate([r[k] for r in out]) for k in out[0]}
    fields.update(n=np.array([len(r['tar']) for r in out]),nw=n)
    spec=dict(np.load(B/'phone_types15.npz'))
    q=predict(make_inputs(fields),spec)
    np.savez(dest,ids=ids,n=fields['n'],nw=n,p=q,wi=fields['wi'],tar=fields['tar'])
    print('complete',len(q),sha(dest))
if __name__=='__main__':reference()
