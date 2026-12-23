"""Re-extract only absent frame logits from hashed existing waveforms, also for consistency pairs."""
from frames import *
from gop22 import features
from real_checks import pairs
from new_real import material
import sys
sys.path.insert(0,str(OUT/'runtime9'))
from score import policy,load_file,controlled_gain,Neutral,torch
B=OUT/'model9'
def sources(part,ids):
    if part=='voice':
        base=OUT/'voice_variants/augment'
        manifest=base/'inventory.json'
        assert sha(manifest)=='4a41e30ffba595bf9aedea0bd6c10c1ff229bd2628715272c36f8d647844de68'
        book=json.loads(manifest.read_text('utf8'))
        for k in ids:
            path=base/(k+'.npz')
            assert sha(path)==book[path.name]
            with np.load(path) as z:x=controlled_gain(z['variant'])[0]
            with np.load(OUT/'paired_voice'/(k+'.npz')) as z:assert str(z['xhash'])==hashlib.sha256(x.tobytes()).hexdigest()
            yield k,x
    elif part in ('learn','fresh'):
        it=pairs('learners') if part=='learn' else material()
        for m,p,t in it:
            if m['skip']:continue
            x,bad=load_file(p,m['start'],m['end']);assert not bad
            yield m['key'],controlled_gain(x)[0]
    else:raise ValueError(part)
def run(part,hub):
    dest=B/f'evidence22_{part}.npz'
    if dest.exists():
        assert np.load(dest)['source']==sha(OUT/'gop22.py')
        return
    with np.load(B/(part+'.npz')) as z:
        ids=z['ids'];n=z['n'];tar=z['tar'];wi=z['wi']
    folder=B/('evidence22_'+part);folder.mkdir(exist_ok=True)
    pieces=[];tic=time.perf_counter()
    for j,((k,w),l,r) in enumerate(zip(sources(part,ids),n.cumsum()-n,n,strict=True),1):
        assert k==ids[j-1]
        p=folder/(k+'.npz')
        digest=hashlib.sha256(w.tobytes()).hexdigest()
        if p.exists():
            with np.load(p) as z:
                assert z['id']==k and z['audio']==digest and z['source']==sha(OUT/'gop22.py')
                pieces.append(z['x'])
        else:
            q,_=hub(w)
            e=features(q,tar[l:l+r])
            tmp=p.with_suffix('.partial.npz')
            np.savez(tmp,id=k,source=sha(OUT/'gop22.py'),audio=digest,x=e)
            tmp.replace(p);pieces.append(e)
        if j%250==0:print(part,j,round(time.perf_counter()-tic,1),flush=True)
    val=np.concatenate(pieces)
    assert val.shape==(n.sum(),51) and np.isfinite(val).all()
    print(part,len(val),'unresolved',val[:,11].sum(),'seconds',time.perf_counter()-tic,flush=True)
    np.savez(dest,ids=ids,n=n,tar=tar,wi=wi,x=val,source=sha(OUT/'gop22.py'))
if __name__=='__main__':
    sys.addaudithook(policy);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.23)
    hub=Neutral('cuda')
    for part in sys.argv[1:]:run(part,hub)
