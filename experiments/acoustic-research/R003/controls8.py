"""Word-boundary retention diagnostics. Never create or assign synthetic human grades."""
from presence8 import *
from corpus import load_rows
from signal8 import phonation
from collections import Counter
import hashlib
def selected():
    all_train=[r for r in load_rows() if r['split']=='train' and r['y'][-1]>=95]
    order=sorted(all_train,key=lambda r:hashlib.sha256(('activity8-'+r['id']).encode()).digest())
    count=Counter()
    chosen=[]
    for r in order:
        if count[r['speaker']]<2:
            count[r['speaker']]+=1
            chosen.append(r)
    assert len(chosen)==250
    return chosen
def direct(x,voice,tar):
    s=voice.frames(x)
    v=np.isin(tar,[0,1,2,3,4,5,10,11,12,16,17,24,25,32,33]).sum()
    return np.array([len(tar),max(1,int(v)),*phonation(x),*[(s>=t).sum()*.032 for t in [.15,.35,.50,.70]]])
def retained(x,tar,wi,ix):
    n=wi[-1]+1
    a=np.flatnonzero(np.diff(wi)>0)
    assert len(a)==n-1
    cuts=np.r_[0,np.asarray((ix[a]+ix[a+1])*160+200).clip(1,len(x)-2),len(x)]
    assert (np.diff(cuts)>0).all()
    yield 'original',1.,x
    for j in {1,max(1,int(n*.25)),n//2,int(n*.75)}:
        for left in (True,False):
            c=cuts[j if left else n-j]
            h=np.zeros_like(x)
            if left:
                h[:c]=x[:c]
                k=min(100,c)
                h[c-k:c]*=np.linspace(1,0,k)
            else:
                h[c:]=x[c:]
                k=min(100,len(x)-c)
                h[c:c+k]*=np.linspace(0,1,k)
            yield 'prefix' if left else 'suffix',j/n,h
    yield 'attenuate',1.,x*.08
    yield 'silence',0.,x*0.
def run():
    out=OUT/'controls8.npz'
    if out.exists():raise FileExistsError(out)
    voice=Voice()
    tic=time.perf_counter()
    curves=[];ids=[];fraction=[];names=[]
    for i,r in enumerate(selected(),1):
        k=r['id']
        x=read(DATA/r['wav'])
        with np.load(OUT/'neutral'/(k+'.npz')) as z:
            tar,wi,ix=z['tar'],z['wi'],z['ix']
        for condition,q,y in retained(x,tar,wi,ix):
            curves.append(direct(controlled_gain(y)[0],voice,tar))
            ids.append(k);fraction.append(q);names.append(condition)
        if i%25==0 or i==1:print(i,round(time.perf_counter()-tic,2),flush=True)
    np.savez(out,x=np.stack(curves),ids=ids,retained=fraction,kind=names)
    print(Counter(names),sha(out),flush=True)
if __name__=='__main__':run()
