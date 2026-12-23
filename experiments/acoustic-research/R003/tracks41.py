"""Restore the cached article CTC signal only. Never train or adjust the frozen short reader."""
from article_engine34 import plan,Tracks,digest,controlled_gain,assemble,load_file,Neutral,V,lexicon,torch,HERE,sys
from phones37 import evidence
from line39 import clean
from passage_records import read_back
import numpy as np,json,time
D=HERE/'passage34'
A=D/'scope41'
TARGET=A/'phones'
def read(path):return json.loads(path.read_text('utf8'))
def track(net,src,row):
    if digest(src)!=row['wave_sha256']:raise ValueError('audio_changed')
    x,bad=load_file(src,maximum=1200.)
    if bad:raise ValueError(bad)
    if row.get('interference_check',{}).get('applied'):
        z=clean(x,'insufficient_level_contrast')
        if z is None:raise ValueError('correction_unavailable')
        x=z[0]
    x=controlled_gain(x)[0]
    t=Tracks(x)
    blocks=plan(t)
    units=[]
    for w,k in zip(row['windows'],blocks,strict=True):
        a,b,c,d=k
        if abs(w['core_seconds'][0]-c/16000)>.0002 or abs(w['core_seconds'][1]-d/16000)>.0002:
            raise ValueError('different_partition')
        logits,hidden=net(x[a:b]);del hidden
        units.append((k,logits))
    x=assemble(units,t)
    compare=evidence(row['document'],x,lexicon(),V,t.seconds)
    if compare!=row['phonetic_coverage']:raise ValueError('nonreproducible_phone_track')
    return x
def main():
    s=read(D/'protocol40.json');TARGET.mkdir(parents=True,exist_ok=True)
    if digest(HERE/'整篇补漏方案-20261221.md')!='8c14399675f9cfee372f0c951c318aff64dc234481f54f333b0b7157217e6a00':raise ValueError('plan')
    if digest(D/'edited.json')!=s['config']['datasets']['edited']:raise ValueError('unrecognized_assembly')
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.76)
    model=Neutral('cuda');t=time.perf_counter()
    samples=[e for e in read(D/'edited.json') if e['kind']=='intact']
    assert len(samples)==24
    for e in samples:
        name=e['key']
        row=read((D/'final40' if e['group']=='holdout' else A/'development')/(name+'.json'))
        assert row['code']==s['config']['versions'] and row['device']=='cuda'
        path=TARGET/(name+'.npz')
        if not path.exists():
            q=track(model,D/e['audio'],row)
            with path.open('xb') as f:np.savez_compressed(f,logits=q,wave=e['sha'])
        with np.load(path) as z:
            assert z['wave'].item()==e['sha'] and np.isfinite(z['logits']).all()
            print(name,z['logits'].shape,round(time.perf_counter()-t,2),flush=True)
    print('peak',round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
if __name__=='__main__':main()
