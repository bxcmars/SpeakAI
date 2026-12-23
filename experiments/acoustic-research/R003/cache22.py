"""Reuse stored HuBERT frame logits, independent of all human labels."""
from frames import *
from gop22 import features
import sys
B=OUT/'model9'
def run(part):
    assert part in ('train','test')
    x=np.load(B/f'{part}.npz');ids=x['ids'];lens=x['n'];tar=x['tar'];wi=x['wi']
    dest=B/f'evidence22_{part}.npz'
    if dest.exists():
        with np.load(dest) as z:assert np.array_equal(ids,z['ids']) and z['source']==sha(OUT/'gop22.py')
        return
    data=[];t=time.perf_counter()
    for j,(k,n,l) in enumerate(zip(ids,lens,lens.cumsum()-lens),1):
        with np.load(OUT/'neutral'/(k+'.npz')) as f:
            assert np.array_equal(f['tar'],tar[l:l+n]) and np.array_equal(f['wi'],wi[l:l+n])
            data.append(features(f['logits'],tar[l:l+n]))
        if j%500==0:print(part,j,round(time.perf_counter()-t,1),flush=True)
    val=np.concatenate(data)
    assert val.shape==(lens.sum(),51) and np.isfinite(val).all()
    print(part,len(val),'unresolved',val[:,11].sum(),flush=True)
    np.savez(dest,ids=ids,n=lens,tar=tar,wi=wi,x=val,source=sha(OUT/'gop22.py'))
if __name__=='__main__':run(sys.argv[1])
