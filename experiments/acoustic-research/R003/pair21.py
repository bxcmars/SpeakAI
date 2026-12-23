"""Human-rated same word and exact target sequence. Independent training speakers only."""
import numpy as np
from collections import defaultdict
def make_pool(tokens,nw,n,sp,word,tar,wi,ph,tr):
    starts=n.cumsum()-n
    loc=nw.cumsum()-nw
    good=defaultdict(list);bad=[]
    assert len(tokens)==len(word)==nw.sum() and len(ph)==len(wi)==len(tar)==n.sum()
    for i in tr:
        r=starts[i];local=wi[r:r+n[i]]
        for j in range(nw[i]):
            index=loc[i]+j
            ix=np.flatnonzero(local==j)
            assert len(ix)>0
            key=tokens[index].lower(),tuple(tar[ix+r].tolist())
            row=(i,j,ix,ph[ix+r])
            if (word[index]<4).sum()>=3:bad.append((key,row))
            elif (word[index]>=8).sum()>=4:good[key].append(row)
    out=[]
    for key,a in bad:
        items=[k for k in good[key] if sp[k[0]]!=sp[a[0]]]
        if items:out.append((a,items))
    return out
def draw(pool,rng,count):
    examples=[]
    for ix in rng.integers(len(pool),size=count):
        a,options=pool[ix]
        b=options[rng.integers(len(options))]
        examples.append((a,b))
    n=max(len(i[0][2]) for i in examples)
    inds=np.zeros(2*count,dtype='int64');words=inds.copy()
    phones=np.zeros((2*count,n),'int64');valid=np.zeros((count,n),bool)
    for j,(a,b) in enumerate(examples):
        for k,(i,w,l,p) in enumerate([a,b]):
            r=j+count*k
            inds[r]=i;words[r]=w;phones[r,:len(l)]=l
        valid[j,:len(a[2])]=((a[3]==0).sum(1)>=3)&((b[3]==2).sum(1)>=4)
    return inds,words,phones,valid
def examples(tr):
    from corpus import load_rows,OUT
    rows=[r for r in load_rows() if r['split']=='train']
    z=dict(np.load(OUT/'targets_train.npz'))
    b=dict(np.load(OUT/'restored_train.npz'))
    assert np.array_equal(z['ids'],b['ids']) and list(z['ids'])==[r['id'] for r in rows]
    tokens=[w for r in rows for w in r['reference'].split()]
    sp=np.array([r['speaker'] for r in rows])
    assert all(len(r['reference'].split())==n for r,n in zip(rows,z['nw']))
    return make_pool(tokens,z['nw'],z['n'],sp,z['wf'],z['tar'],b['wi'],b['ph'],tr)
if __name__=='__main__':
    from corpus import OUT
    f=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    for k in range(5):
        tr=np.flatnonzero(f!=k)
        pool=examples(tr)
        assert all(f[a[0]]!=k and all(f[c[0]]!=k for c in v) for a,v in pool)
        print(k,len(pool),sum(len(v) for a,v in pool),flush=True)
