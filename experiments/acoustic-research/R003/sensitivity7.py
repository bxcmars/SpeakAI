"""Frozen root acoustic response without directions or ASR. Keep denominators and fixed WAV hashes."""
from real_checks import pairs
from run_release import deployment
from voice_controls import DIR,cohort
from corpus import *
import sys
def batch(group):
    if group=='edges':
        for row,p,words in pairs('learners'):
            if row['skip']:
                yield row['key'],row['actor'],words,dict(original=(None,row['skip']))
                continue
            with wave.open(str(p)) as w:length=w.getnframes()/w.getframerate()
            start,end=row['start'],row['end']
            items={'original':(start,end)}
            for ms in [40,80]:
                for delta,prefix in [(ms/1000,'in'),(-ms/1000,'out')]:
                    items[f'start_{prefix}{ms}']=(start+delta,end)
                    items[f'end_{prefix}{ms}']=(start,end-delta)
            signals={name:load_file(p,a,b) if 0<=a<b<=length else (None,'end_of_file') for name,(a,b) in items.items()}
            yield row['key'],row['actor'],words,signals
    else:
        d=DIR/group
        inv=json.loads((d/'inventory.json').read_text('utf8'))
        for r in cohort(group):
            k=r['id']
            f=d/(k+'.npz')
            assert inv[f.name]==sha(f)
            with np.load(f) as z:
                assert json.loads(str(z['info']))['sha256']==sha(DATA/r['wav'])
                variants={'original':(read(DATA/r['wav']),None),**{s:(z[s],None) for s in z.files if s!='info'}}
            yield k,r['speaker'],r['reference'],variants
def measure(model,x,text):
    signal,change=controlled_gain(x)
    info,bad=quality(signal)
    q,h=model.hub(signal)
    base=np.zeros((len(q),4,768),dtype='float16')
    z,a=combine(signal,text,base,q,h)
    word=word_data(q,text)
    m=float(run_export(model.match,one(z['cov'][8:],word)[None,:])[0])
    if not a['valid'] or a['unresolved']:bad=bad or 'alignment_not_supported'
    if m<float(model.match['cuts'][0]):bad=bad or 'review_reading_against_reference'
    outputs=model.zip(signal)
    zipx=zipseg({'p'+str(i):v for i,v in enumerate(outputs)},z['ix'])
    features=word_margins(q,outputs[0],z['tar'],z['wi'],word)
    z['risk']=np.column_stack([forest(m,features) for m in model.risk])
    if model.bert is not None:z['bert']=model.bert(signal,z['ix'])
    alt=model.large(signal,z['ix']) if model.large is not None else None
    g,w,o,p,c=model.project(z,zipx,word,alt)
    score=single_prediction(g,w,o,p,c,model.config['calibration'])
    if 'speech_guard' in model.config:
        from capacity8 import voice_evidence,adjust,sparse_guard
        cap=sparse_guard(voice_evidence(signal,model.speech.frames(signal),z['tar']),model.config['speech_guard'])[0]
        score=float(adjust(score,c,cap))
    if c<70:bad=bad or 'coverage_requires_review'
    return dict(score=score,dimensions=g.tolist(),coverage=float(c),word=w.tolist(),risks=o.tolist(),reason=bad,match=m,
            n=len(signal),first_peak=int(z['ix'][0]),last_peak=int(z['ix'][-1]),sha256=hashlib.sha256(x.tobytes()).hexdigest())
def run(model,folder,group):
    stamp=deployment(folder)
    path=OUT/f'probe_{folder.name}_{group}.jsonl'
    old=[json.loads(x) for x in path.read_text('utf8').splitlines()] if path.exists() else []
    assert all(x['deployment']==stamp for x in old)
    seen={z['id'] for z in old}
    assert len(seen)==len(old)
    start=time.perf_counter()
    with path.open('a',encoding='utf8') as f:
        for i,(k,s,text,cases) in enumerate(batch(group),1):
            if k in seen:continue
            row=dict(id=k,sp=s,deployment=stamp,variants={})
            for name,(x,bad) in cases.items():
                row['variants'][name]=measure(model,x,text) if x is not None else dict(score=None,reason=bad)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if i%10==0 or i==1:print(group,i,round(time.perf_counter()-start,2),flush=True)
    print('ok',group,i,sha(path),flush=True)
if __name__=='__main__':
    folder=OUT/sys.argv[1]
    sys.path.insert(0,str(folder))
    from score import *
    sys.addaudithook(policy)
    model=Scorer('cuda')
    assert set(z[0] for z in model.config['params'])<={'L','O','J','K','W'}
    for group in sys.argv[2:]:run(model,folder,group)
