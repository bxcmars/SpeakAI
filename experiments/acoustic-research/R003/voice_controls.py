"""Duration-preserving perturbations for independence tests. No pseudo-grades."""
import sys
from corpus import *
sys.path.insert(0,str(OUT/'external/praat'))
import parselmouth as pm
from parselmouth.praat import call
DIR=OUT/'voice_variants'
FACTORS=dict(neutral=(1.,1.),copy=(1.,1.),pitch_up=(1.15,1.),pitch_down=(1/1.15,1.),formant_up=(1.,1.1),formant_down=(1.,1/1.1))
def f0(snd):
    z=snd.to_pitch(pitch_floor=75.,pitch_ceiling=550.).selected_array['frequency']
    if (z>0).sum()<5:return 0.
    return float(np.median(z[z>0]))
def change(x,factors):
    s=pm.Sound(x.astype('float64'),16000)
    result={}
    m=f0(s)
    info=dict(samples=len(x),median=m,measured={})
    for name,(p,v) in factors.items():
        try:
            if m<=0:raise ValueError('unvoiced')
            # A zero pitch argument asks Praat to retain the median.
            t=call(s,'Change gender',75.,550.,float(v),m*p if p!=1 else 0.,1.,1.)
            y=t.values[0]
            if abs(len(y)-len(x))>2 or not np.isfinite(y).all():raise ValueError('duration or invalid waveform')
            y=np.pad(y[:len(x)],(0,max(0,len(x)-len(y))))
            y=y*(min(.97/(np.max(abs(y))+1e-9),np.linalg.norm(x)/(np.linalg.norm(y)+1e-9)))
            result[name]=np.ascontiguousarray(y,dtype=np.float32)
            info['measured'][name]=[round(f0(t),2),int(t.values.shape[1]-len(x))]
        except (pm.PraatError,ValueError) as ex:
            info['measured'][name]=str(ex)[:120]
    return result,info
def cohort(part):
    rows=load_rows()
    if part=='test':
        expected={z['id'] for z in json.loads((OUT/'stability_set.json').read_text('utf8'))}
        source=[r for r in rows if r['id'] in expected and r['part']=='test']
        assert len(source)==48
    elif part=='dev':
        import re
        ordered=sorted((r for r in rows if r['part']==part and 5<=len(re.findall(r"[A-Z]+(?:'[A-Z]+)?",r['reference'].upper()))<=9),
            key=lambda r:hashlib.sha256(('20261217-occlusion-'+r['id']).encode()).digest())
        used=Counter()
        source=[]
        for r in ordered:
            if used[r['speaker']]<2:source.append(r);used[r['speaker']]+=1
        assert len(source)==62
    elif part=='augment':source=[r for r in rows if r['split']=='train']
    else:raise ValueError(part)
    return source
def run(part):
    dest=DIR/part
    dest.mkdir(exist_ok=True,parents=True)
    tic=time.perf_counter()
    stats=Counter()
    for i,r in enumerate(cohort(part),1):
        k=r['id']
        f=dest/(k+'.npz')
        factors=FACTORS
        if part=='augment':
            # Hash selects perturbations before scores are examined.
            rng=np.random.default_rng(int(hashlib.sha256(('augA'+k).encode()).hexdigest()[:10],16))
            sign=int(rng.choice([-1,1]))
            factors={'variant':(float(rng.uniform(1.04,1.23))**sign,float(rng.uniform(1.02,1.12))**sign)}
        if not f.exists():
            x=read(DATA/r['wav'])
            results,info=change(x,factors)
            obj=dict(praat=pm.PRAAT_VERSION,sha256=sha(DATA/r['wav']),factors=factors,**info)
            tmp=f.with_suffix('.tmp.npz')
            np.savez(tmp,info=json.dumps(obj),**results)
            tmp.replace(f)
        with np.load(f) as z:
            stats[len(z.files)-1]+=1
        if i%100==0:print(part,i,round(time.perf_counter()-tic,2),flush=True)
    inv={p.name:sha(p) for p in sorted(dest.glob('*.npz'))}
    record=dest/'inventory.json'
    if record.exists():assert json.loads(record.read_text())==inv
    else:record.write_text(json.dumps(inv,indent=2),'utf8')
    print(part,stats,sha(record),round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    for part in sys.argv[1:]:run(part)
