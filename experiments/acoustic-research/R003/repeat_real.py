"""No human grades for RAVDESS. Fixed-condition differences include genuine production changes."""
from pathlib import Path
from repetition17 import criteria,record
from collections import Counter
import sys,json,hashlib,time
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
FROZEN='de4b4d2cba301dc5dc248e7380e24ed6f652306d554533dba512e52b35320223'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
    root=OUT/'external/ravdess'
    book=root/'locked.json'
    if digest(book)!=FROZEN:raise ValueError('Unrecognized inventory')
    rows=json.loads(book.read_text('utf8'))
    keys=set(); hashes=set()
    for r in rows:
        key=r['actor'],r['statement'],r['rep']
        assert key not in keys and r['sha256'] not in hashes
        keys.add(key);hashes.add(r['sha256'])
        p=root/r['file']
        assert digest(p)==r['sha256'] and p.stem==r['key'] and p.stem.startswith('03-01-01-01')
    assert keys=={(s,t,k) for s in range(1,25) for t in [1,2] for k in [1,2]}
    return [(r,root/r['file']) for r in rows]
def analyze(records,field='research_score'):
    speakers=sorted(set(x['actor'] for x in records))
    d={(r['actor'],r['statement'],r['rep']):r[field] for r in records}
    keys=sorted(set(k[:2] for k in d))
    pairs=[(s,k,d[s,k,1],d[s,k,2]) for s,k in keys if None not in (d[s,k,1],d[s,k,2])]
    result=dict(speakers_all=len(speakers),all_pairs=len(keys),valid_pairs=len(pairs),
        coverage=len(pairs)/len(keys),speakers_valid=len(set(r[0] for r in pairs)))
    if len(pairs)<2:
        result.update(record(result));return result
    diff=np.array([b-a for _,_,a,b in pairs])
    ids=np.array([s for s,_,_,_ in pairs])
    def stats(x):return np.array([np.median(abs(x)),np.percentile(abs(x),95),x.mean(),abs(x).mean()])
    point=stats(diff)
    rng=np.random.default_rng(20261217)
    unique=np.unique(ids)
    grouped=[diff[ids==k] for k in unique]
    draws=[stats(np.concatenate([grouped[j] for j in rng.integers(len(grouped),size=len(grouped))])) for i in range(3000)]
    ci=np.percentile(draws,[2.5,97.5],axis=0).T
    for j,name in enumerate(['absolute_median','absolute_p95','signed_mean','absolute_mean']):
        result[name]=float(point[j]);result[name+'_95CI']=ci[j].tolist()
    result.update(absolute_max=float(max(abs(diff))),within_3=int(sum(abs(diff)<=3)),
        unique_recordings=2*len(pairs),**criteria(len(unique),len(pairs),result['coverage'],point[0],point[1],point[2]))
    return result
def main(label):
    from coach import Coach,VERSION
    from score import policy
    sys.addaudithook(policy)
    inp=manifest()
    model=Coach('cuda')
    out=OUT/('ravdess_'+label+'.jsonl')
    done=[json.loads(r) for r in out.read_text('utf8').splitlines()] if out.exists() else []
    assert all(r['model']==VERSION for r in done)
    seen={r['key'] for r in done}
    with out.open('a',encoding='utf8') as f:
        for i,(row,w) in enumerate(inp,1):
            if row['key'] in seen:continue
            t=time.perf_counter()
            a=model.score(w,row['text'])
            assert a['official_score'] is None
            item=dict(**row,**a,time=time.perf_counter()-t)
            done.append(item)
            print(json.dumps(item,allow_nan=False),file=f,flush=True)
            if i%24==0:print(i,flush=True)
    assert len(done)==len({s['key'] for s in done})==len(inp)
    result=dict(source='https://zenodo.org/records/1188976',model=VERSION,group='controlled neutral speech, two different takes, no expert quality grades',
        reasons=Counter(str(r['reason']) for r in done),**analyze(done))
    print(result)
    out.with_suffix('.json').write_text(json.dumps(result,allow_nan=False,indent=2),'utf8')
if __name__=='__main__':main(sys.argv[1])
