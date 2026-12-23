"""Real human waves under controlled perturbations. These are never scored as human ratings."""
import sys, tempfile, argparse, csv
from corpus import *
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
from score import Scorer,policy,VERSION,words
def save(p,x):
    with wave.open(str(p),'wb') as f:
        f.setparams((1,2,16000,len(x),'NONE',''))
        f.writeframes(np.clip(np.rint(x*32768),-32768,32767).astype('<i2').tobytes())
def cases(r):
    x=read(DATA/r['wav'])
    k=r['id']
    gen=np.random.default_rng(int(hashlib.sha256(k.encode()).hexdigest()[:7],16))
    with np.load(OUT/'neutral'/(k+'.npz')) as d:
        ix=d['ix']*320+200
        wi=d['wi']
    cut=((ix[:-1]+ix[1:])//2)[wi[1:]!=wi[:-1]]
    center=len(cut)//2
    a,b=cut[center-1],cut[center]
    mid=cut[center]
    env=np.sqrt(np.convolve(x*x,np.ones(320)/320,mode='same')+1e-12)
    noise=gen.normal(size=len(x))
    norm=np.sqrt((x*x).mean())
    yield 'original',x
    yield 'gain_-6dB',.5*x
    yield 'silence',x*0
    yield 'clip',x*(3./max(np.quantile(abs(x),.95),1e-8))
    yield 'steady_tone',.1*np.sin(np.arange(len(x))*2*np.pi*300/16000)
    yield 'noise_like_speech',noise*env
    yield 'tonal_like_speech',np.sin(np.arange(len(x))*2*np.pi*180/16000)*env
    yield 'backwards',x[::-1]
    yield 'half_tail_muted',np.r_[x[:mid],x[mid:]*0]
    yield 'middle_word_spliced',np.r_[x[:a],x[b:]]
    yield 'duplicate_word',np.r_[x[:b],x[a:b],x[b:]]
    yield 'pause_2s',np.r_[x[:mid],np.zeros(32000),x[mid:]]
    yield 'white_noise_20dB',x+noise*norm*.1
    yield 'white_noise_5dB',x+noise*norm*(10**(-5/20))
    yield 'shift_200ms',np.r_[np.zeros(3200),x,np.zeros(3200)]
def choose(part,per):
    used=Counter()
    for r in load_rows():
        g=r['speaker']
        if r['part']==part and 5<=len(words(r['reference']))<=9 and used[g]<per:
            used[g]+=1
            yield r
def summarize(records):
    keys=list(dict.fromkeys(r['case'] for r in records))
    original={r['id']:r['research_score'] for r in records if r['case']=='original'}
    print('type n accepted median_delta median_absolute_delta 95pct_absolute_delta')
    for key in keys:
        sub=[r for r in records if r['case']==key]
        delta=np.array([r['research_score']-original[r['id']] for r in sub if r['research_score'] is not None and original[r['id']] is not None])
        print(key,len(sub),sum(r['research_score'] is not None for r in sub),
           [round(float(t),2) for t in (np.median(delta),*np.percentile(abs(delta),[50,95]))] if len(delta) else '-',flush=True)
def main(a):
    sys.addaudithook(policy)
    log=OUT/('stress_'+a.part+a.label+'.jsonl')
    old=[json.loads(x) for x in log.read_text('utf8').splitlines()] if log.exists() else []
    assert all(r['model']==VERSION for r in old)
    used={(r['id'],r['case']) for r in old}
    if not a.summary:
        model=Scorer(a.device)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp,log.open('a',encoding='utf8') as w:
            p=Path(tmp)/'stress.wav'
            for r in choose(a.part,a.per):
                for key,x in cases(r):
                    if (r['id'],key) in used:continue
                    save(p,x)
                    row=model.score(p,r['reference'])
                    assert row['official_score'] is None
                    v=dict(id=r['id'],case=key,**row)
                    old.append(v)
                    print(json.dumps(v,allow_nan=False),file=w,flush=True)
    summarize(old)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('--label',required=True)
    q.add_argument('--part',default='dev',choices=['fit','dev','test'])
    q.add_argument('--per',type=int,default=1)
    q.add_argument('--device',default='cuda')
    q.add_argument('--summary',action='store_true')
    main(q.parse_args())
