"""Diagnostic ASR comparison on unmodified segments vs padding confined to ASR only."""
import json,sys,numpy as np
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent
def framed(reader,x):
    t=len(x)/16000
    a=reader(np.pad(x,(2560,5120)))
    words=[]
    for w in a['words']:
        i,j=w['start'],w['end']
        if i is None or j is None or not 0<=i<j:continue
        lo,hi=max(0.,i-.16),min(t,j-.16)
        if hi-lo<.01:continue
        words.append(dict(w,start=lo,end=hi))
    return dict(words=words,transcript=' '.join(w['text'] for w in words),outside=len(a['words'])-len(words))
def run():
    from new_real import material
    sys.path.insert(0,str(OUT/'runtime9'))
    from score import policy,load_file,controlled_gain
    from recognizer import Parakeet
    from reading import alignment,split,compare
    sys.addaudithook(policy)
    reader=Parakeet(2)
    def quality(s,t,n):
        a=split(t);b=[v['text'] for v in s['words']]
        err=Counter(c[0] for c in alignment(a,b))
        return dict(**s,block=compare(t,s['words'],n)['block'],n=len(a),match=err['match'],miss=err['omission'],
            extra=err['addition']+err['repeat'],sub=err['substitution'])
    data=[json.loads(k) for k in (OUT/'runtime9_fresh_cuda.jsonl').read_text().splitlines()]
    out=[]
    for (m,p,s),r in zip(material(),data,strict=True):
        assert m['key']==r['key']
        if m['skip']:continue
        x,why=load_file(p,m['start'],m['end'])
        assert not why
        x=controlled_gain(x)[0]
        native=reader(x)
        v=quality(dict(words=native['words'],transcript=native['transcript']),s,len(x)/16000)
        if 'content' in r:assert r['content']['recognized']==v['transcript']
        u=quality(framed(reader,x),s,len(x)/16000)
        out.append(dict(key=m['key'],old=r['reason'],orig=v,pad=u))
        if len(out)%96==0:print(len(out),flush=True)
    assert len(out)==383
    print('all',len(out))
    for name in ('orig','pad'):
        print(name,Counter(r[name]['block'] for r in out),{k:sum(d[name].get(k,0) for d in out) for k in ['n','match','miss','sub','extra','outside']})
    for k in sorted({r['old'] for r in out},key=str):
        z=[r['pad'] for r in out if r['old']==k]
        print(k,len(z),Counter(r['block'] for r in z),sum(r['n']==r['match'] and not r['extra'] and not r['outside'] for r in z))
    (OUT/'edges18.json').write_text(json.dumps(out,allow_nan=False),'utf8')
if __name__=='__main__':run()
