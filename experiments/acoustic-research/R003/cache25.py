"""Existing waveform inventory, no targets from human annotation enter the CTC features."""
from frames import *
from gop22 import features
from epa13 import training_sources,B
import sys
sys.path.insert(0,str(OUT/'runtime8'))
from score import Neutral,controlled_gain,policy,torch,load_file,combine
def source(part):
    if part=='epa':
        info=json.loads((B/'epa13_inventory.json').read_text('utf8'))
        assert info['sha']==sha(B/'epa.npz')
        known={r['id']:r for r in info['inventory'] if not r['reason']}
        for r in training_sources():
            key=r['name']
            if key not in known:continue
            wav,bad=load_file(r['path'])
            assert not bad and hashlib.sha256(wav.tobytes()).hexdigest()==known[key]['pcm']
            yield key,controlled_gain(wav)[0],r['text']
    elif part=='arc':
        d=OUT/'external'/'l2arctic'
        prompts=json.loads((d/'locked.json').read_text('utf8'))['selection']
        for r in json.loads((d/'corpus.json').read_text('utf8')):
            p=d/'corpus'/r['speaker']/(r['prompt']+'.wav')
            assert sha(p)==r['wav_sha']
            wav,bad=load_file(p)
            assert not bad
            yield r['id'],controlled_gain(wav)[0],prompts[r['group']][r['prompt']]
    else:raise ValueError(part)
def collect(part,hub):
    start=time.perf_counter()
    base=B/(part+'.npz')
    dest=B/f'evidence25_{part}.npz'
    cache=B/f'frames25_{part}'
    cache.mkdir(exist_ok=True)
    inventory=sha(base);src=sha(OUT/'gop22.py')
    if dest.exists():
        with np.load(dest) as f:assert str(f['inventory'])==inventory and str(f['source'])==src
        return
    with np.load(base) as z:n,ids,tar,wi=[z[k] for k in ['n','ids','tar','wi']]
    info=[];off=0
    for i,(k,x,t) in enumerate(source(part)):
        assert k==ids[i],(k,ids[i])
        sub=slice(off,off+n[i])
        f=cache/f'{i}.npz'
        signature=hashlib.sha256(x.tobytes()+t.encode()).hexdigest()
        if not f.exists():
            q,h=hub(x)
            z,al=combine(x,t,np.zeros((len(q),4,768),'float16'),q,h)
            assert not al['unresolved']
            tmp=f.with_suffix('.part.npz')
            np.savez(tmp,q=q.astype('float16'),sig=signature,tar=z['tar'],wi=z['wi'])
            tmp.replace(f)
        with np.load(f) as saved:
            assert str(saved['sig'])==signature
            assert np.array_equal(saved['tar'],tar[sub]) and np.array_equal(saved['wi'],wi[sub])
            info.append(features(saved['q'],tar[sub]))
        off+=n[i]
        if (i+1)%200==0 or i==0:print(part,i+1,off,round(time.perf_counter()-start,2),flush=True)
    assert len(info)==len(ids) and off==len(tar)
    a=np.concatenate(info)
    assert a.shape==(len(tar),51) and np.isfinite(a).all()
    print(part,len(ids),len(a),'unresolved',a[:,11].sum(),'elapsed',round(time.perf_counter()-start,1),flush=True)
    temp=dest.with_suffix('.part.npz')
    np.savez(temp,ids=ids,n=n,tar=tar,wi=wi,x=a,source=src,inventory=inventory)
    temp.replace(dest)
if __name__=='__main__':
    sys.addaudithook(policy)
    torch.set_num_threads(2)
    hub=Neutral()
    for part in sys.argv[1:]:collect(part,hub)
