"""Cache one row per original phone. No identity, label or ASR transcription goes into the features."""
from frames import *
import sys
BASE=OUT/'model9'
BASE.mkdir(exist_ok=True)
def pack(name):
    part='test' if name=='test' else 'train'
    assert name in ('train','test','voice','rim')
    target=BASE/f'{name}.npz'
    if target.exists():print('stored',name,sha(target),flush=True);return
    raw=name in ('train','test')
    z=np.load(OUT/f'targets_{part}.npz')
    ids=z['ids'];n=z['n'];nw=z['nw']
    count=n.sum()
    wcount=nw.sum()
    nstart=n.cumsum()-n;wstart=nw.cumsum()-nw
    t=time.perf_counter()
    v=dict(ids=ids,n=n,nw=nw,tar=np.zeros(count,'int64'),wi=np.zeros(count,'int32'),cov=np.zeros((len(n),85),'float32'),
           ctx=np.zeros((count,7,1024),'float16'),num=np.zeros((count,57),'float32'),
           zip=np.zeros((count,1407),'float16'),margins=np.zeros((wcount,173),'float32'))
    if raw:
        with np.load(OUT/f'nz_{part}.npz') as q:
            assert np.array_equal(ids,q['ids']) and np.array_equal(n,q['n'])
            v['zip'][:]=q['seq']
        with np.load(OUT/f'critical_{part}.npz') as q:
            assert np.array_equal(ids,q['ids']) and np.array_equal(nw,q['n'])
            v['margins'][:]=q['x']
    for i,k in enumerate(ids):
        a=slice(nstart[i],nstart[i]+n[i]);b=slice(wstart[i],wstart[i]+nw[i])
        root='neutral' if raw else 'paired_'+name
        with np.load(OUT/root/(k+'.npz')) as u:
            for key in ['tar','wi','num']:v[key][a]=u[key]
            v['cov'][i]=u['cov']
            if raw:
                v['ctx'][a,:5]=np.load(OUT/'alt_bf_large'/(k+'.npy'))
                v['ctx'][a,5:,:768]=u['h'][:,-2:]
            else:
                v['ctx'][a]=u['h']
                v['zip'][a]=u['zip']
                v['margins'][b]=np.load(OUT/'paired_evidence'/(k+'.npy')) if name=='voice' else u['margins']
        if (i+1)%500==0:print(name,i+1,round(time.perf_counter()-t,2),flush=True)
    assert np.array_equal(z['tar'],v['tar'])
    assert np.array_equal(np.load(OUT/f'restored_{part}.npz')['wi'],v['wi'])
    assert not v['margins'][:,4].any()
    for key in v:
        if key!='ids':assert np.isfinite(v[key]).all(),key
    tmp=target.with_suffix('.partial.npz')
    np.savez(tmp,**v);tmp.replace(target)
    print('ok',name,round(time.perf_counter()-t,1),sha(target),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:pack(name)
