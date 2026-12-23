"""Real waveform derivatives for content validation only. Never construct a human grade."""
from corpus import *
from pairs import word_data,analyze,words
from match import one,run_export
from neutral import Neutral
import sys,torch
sys.path.insert(0,str(OUT/'runtime5'))
from level import controlled_gain
from recognizer import Parakeet
from reading import compare
from score import quality,policy
def pool(part,count):
    used=Counter()
    # Keep the original V4 stress set separate for regression.
    skip=set()
    if part=='test':skip={json.loads(r)['id'] for r in (OUT/'stress_test_v4.jsonl').read_text('utf8').splitlines()}
    rows=sorted((r for r in load_rows() if r['part']==part and r['id'] not in skip and 5<=len(words(r['reference']))<=9),
          key=lambda r:hashlib.sha256(('20261217-occlusion-'+r['id']).encode()).digest())
    for r in rows:
        g=r['speaker']
        if used[g]<count:
            used[g]+=1
            yield r
def subset(r,part):
    x=read(DATA/r['wav'])
    with np.load(OUT/'neutral'/(r['id']+'.npz')) as q:
        wi=q['wi'];ix=q['ix']*320+200
    mids=((ix[1:]+ix[:-1])//2)[wi[1:]!=wi[:-1]]
    mid=int(mids[len(mids)//2])
    shapes={'tail_cut':x[:mid].copy(),'tail_mute':np.r_[x[:mid],x[mid:]*0.],'head_cut':x[mid:].copy()}
    if part=='fit':
        j=int(hashlib.sha256((r['id']+'f').encode()).hexdigest()[:5],16)%3
        return [list(shapes.items())[j]]
    return list(shapes.items())
def run(part):
    assert part in ('fit','dev','test')
    torch.set_num_threads(3)
    model=Neutral('cpu')
    asr=Parakeet(threads=3) if part!='fit' else None
    dest=OUT/f'proof_audio_{part}.jsonl'
    seen={(z['id'],z['case'])for z in map(json.loads,dest.read_text('utf8').splitlines())} if dest.exists() else set()
    match=dict(np.load(OUT/'match.npz'))
    start=time.perf_counter()
    n=0
    with dest.open('a',encoding='utf8') as f:
        for i,r in enumerate(pool(part,{'fit':10,'dev':4,'test':1}[part]),1):
            for name,x in subset(r,part):
                if (r['id'],name) in seen:continue
                item=dict(id=r['id'],case=name,n=len(x),speaker=r['speaker'])
                if len(x)<12800:item['bad']='duration'
                else:
                    t=r['reference']
                    wave,change=controlled_gain(x)
                    item['bad']=quality(wave)[1]
                    q=model(wave)[0]
                    x1=analyze(q,t)
                    w=word_data(q,t)
                    a=one(x1,w)
                    item['old']=float(run_export(match,a[None,:])[0])
                    item['features']=a.astype(float).tolist()
                    if asr is not None:
                        wordseq=asr(wave)
                        item['check']=compare(t,wordseq['words'],len(x)/16000)['block']
                print(json.dumps(item,allow_nan=False),file=f,flush=True)
                n+=1
                if n%100==0:print(part,n,round(time.perf_counter()-start,2),flush=True)
    print(part,'done',len(dest.read_text('utf8').splitlines()),flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    for part in sys.argv[1:]:run(part)

