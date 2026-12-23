"""Prompt-blind ASR with word timing on established local cases plus external speech."""
from asr_models import *
from collections import Counter
from scipy.signal import resample_poly
from dataclasses import asdict
from math import gcd
from statistics import mean
sys.path.insert(0,str(ROOT/'experiments/asr'))
import benchmark as b
AUDIO=LOCAL/'reports/pronunciada/independent-input'
CFG=OUT/'external/l2arctic'
def inputs(group):
    if group=='local':
        for r in json.loads((AUDIO/'cases.json').read_text('utf8'))['recordings']:
            if r['id'] not in b.CASES:continue
            yield r['id'],AUDIO/r['wav'],list(b.CASES[r['id']])
    elif group in ('fit','dev','test'):
        from corpus import load_rows
        for r in load_rows():
            if r['part']==group:yield r['id'],DATA/r['wav'],b.tokens(r['reference'])
    elif group=='arctic':
        for r in json.loads((CFG/'corpus.json').read_text('utf8')):
            f=CFG/'corpus'/r['speaker']/(r['prompt']+'.wav')
            assert sha(f)==r['wav_sha']
            yield r['id'],f,b.tokens(r['text'])
    elif group=='epa':
        from epa_probe import rows
        from epa_wav import normalized
        for r in rows():yield r['id'],normalized(r['wav']),b.tokens(r['text'])
    elif group=='control':
        d=LOCAL/'reports/pronunciada/robustness-input-v2'
        for r in json.loads((d/'manifest.json').read_text('utf8'))['recordings']:
            if r['id'] in ['invalid_format','very_short']:continue
            yield r['id'],d/r['wav'],b.tokens(r['reference'])
def signal(path):
    import math
    with wave.open(str(path),'rb') as f:
        assert f.getsampwidth()==2
        raw=f.readframes(f.getnframes())
        assert len(raw)==2*f.getnframes()*f.getnchannels()
        x=np.frombuffer(raw,dtype='<i2').astype('float32')/32768
        sr=f.getframerate()
        if f.getnchannels()>1:x=x.reshape(-1,f.getnchannels()).mean(1)
        if sr!=16000:
            g=math.gcd(sr,16000)
            x=resample_poly(x,16000//g,sr//g)
    return np.ascontiguousarray(x,dtype=np.float32)
def inspect(r):
    ref=r['spoken']
    words=[b.Word(**v) for v in r['words']]
    edits=b.align(ref,words)
    miss=[t for t in edits if t[0]!='matched']
    if b.tokens(r['transcript'])!=[z.text for z in words]:
        raise ValueError((r['id'],r['transcript'],[z.text for z in words]))
    return len(miss),len(ref)
def report(records,which):
    diffs=[inspect(r) for r in records]
    e,n=np.sum(diffs,axis=0)
    print(which,len(records),'WER' if which=='local' else 'prompt deviation',round(e/n,5),int(e),int(n),'exact',sum(t==0 for t,_ in diffs),'median s',round(np.median([r['elapsed'] for r in records]),3),flush=True)
    if which=='local':
        ann=b.read_annotations(LOCAL/'data/asr/R02-word-boundaries.csv',{r['id']:r['duration'] for r in records})
        for r in records:
            m=b.evaluate(r['id'],[b.Word(**v) for v in r['words']],r['duration'],ann.get(r['id']))
            r['benchmark']=m
            print(r['id'],r['transcript'],round(m['wer'],3),m['aloud']['status'],len(m['repetitions']),m['annotated_boundaries'],flush=True)
def run(model,key,group):
    log=OUT/f'asr_{key}_{group}.jsonl'
    old=[json.loads(v) for v in log.read_text('utf8').splitlines()] if log.exists() else []
    seen={z['id'] for z in old}
    with log.open('a',encoding='utf8') as stream:
        for k,path,spoken in inputs(group):
            if k in seen:continue
            x=signal(path)
            st=time.perf_counter()
            row=model(x)
            r=dict(id=k,elapsed=time.perf_counter()-st,duration=len(x)/16000,spoken=spoken,sha=sha(path),**row)
            print(json.dumps(r,allow_nan=False),file=stream,flush=True)
            old.append(r)
            if len(old)%100==0:print(group,len(old),flush=True)
    report(old,group)
    if group=='local':log.with_suffix('.results.json').write_text(json.dumps(old,indent=2,allow_nan=False),'utf8')
def main():
    import argparse
    opt=argparse.ArgumentParser()
    opt.add_argument('name');opt.add_argument('groups',nargs='+')
    opt.add_argument('--device',default='cpu');opt.add_argument('--level',default=None);opt.add_argument('--alias',default=None)
    a=opt.parse_args()
    st=time.perf_counter()
    model=build(a.name,a.device,a.level)
    print(a.name,'loaded',round(time.perf_counter()-st,3),flush=True)
    for group in a.groups: run(model,a.alias or a.name,group)
if __name__=='__main__':main()
