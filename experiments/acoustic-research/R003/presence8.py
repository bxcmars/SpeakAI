"""Acoustic quantity diagnostics, matched by immutable source ID. Does not train with ratings."""
from corpus import OUT,DATA,MAN,read,sha,np,json,time
from voice import Voice
from signal8 import presence
import sys
sys.path.insert(0,str(OUT/'runtime7'))
from level import controlled_gain
def run(split):
    assert split in ('train','test')
    rows={r['id']:r for r in json.loads(MAN.read_text('utf-8-sig'))['recordings']}
    ids=np.load(OUT/f'targets_{split}.npz')['ids']
    dest=OUT/f'presence8_{split}.npz'
    if dest.exists():raise FileExistsError(dest)
    tic=time.perf_counter()
    voice=Voice()
    v=[]
    for i,k in enumerate(ids,1):
        r=rows[k]
        assert (r['split']=='train')==(split=='train')
        x=read(DATA/r['wav'])
        u,g=controlled_gain(x)
        with np.load(OUT/'neutral'/(k+'.npz')) as z, np.load(OUT/'zip'/(k+'.npz')) as gp:
            q,p,t=z['logits'],gp['p0'],z['tar']
            b=presence(u,voice,q,p,t)
            v.append([b,presence(x,voice,q,p,t) if g else b])
        if i==1 or i%250==0:print(split,i,round(time.perf_counter()-tic,1),flush=True)
    x=np.stack(v)
    assert x.shape==(2500,2,16) and np.isfinite(x).all()
    np.savez(dest,ids=ids,levelled=x[:,0],raw=x[:,1])
    print(sha(dest),flush=True)
if __name__=='__main__':
    for part in sys.argv[1:]:run(part)
