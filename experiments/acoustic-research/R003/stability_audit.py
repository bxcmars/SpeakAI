"""Queue, repeat and device differential checks. File hashes and row counts must match."""
from stable_cli import items,OUT,hexdigest,deployment
import numpy as np,json,sys
from collections import Counter
def cli(pack,device,n):
    f=OUT/f'stable_{pack}_{device}_{n}.jsonl'
    meta=json.loads(f.with_suffix('.meta.json').read_text('utf8'))
    assert meta['deployment']==deployment(OUT/pack) and meta['sha256']==hexdigest(f) and meta['queue']==hexdigest(OUT/f'stable_batch_{n}.jsonl')
    values=[json.loads(r) for r in f.read_text('utf8').splitlines()]
    assert len(values)==n*48==meta['n']
    byid={z['id']:z for z in values}
    return [{r['id']:byid[f"{j}_{r['id']}"] for r in items()} for j in range(n)]
def full(pack):
    f=OUT/f'release_{pack}_test_cuda.jsonl'
    rows=[json.loads(a) for a in f.read_text('utf8').splitlines()]
    assert len(rows)==2500 and {r['deployment'] for r in rows}=={deployment(OUT/pack)}
    keys={r['id'] for r in items()}
    sub={z['id']:z for z in rows if z['id'] in keys}
    assert len(sub)==48
    return sub
def span(z):
    v=[w['replay_seconds'] for w in z.get('word_evidence',[])]
    return np.array(v).reshape(-1)
def compare(a,b,threshold,secs):
    assert set(a)==set(b)
    diff=[];peaks=[];flags=0;decisions=[];content=0;missing_evidence=0
    for k,l in a.items():
        r=b[k]
        assert l['model']==r['model'] and l['official_score'] is r['official_score'] is None
        if (l['state'],l['reason'])!=(r['state'],r['reason']):decisions.append(k)
        content+=int(l.get('content')!=r.get('content'))
        if l['research_score'] is not None and r['research_score'] is not None:
            diff.append(abs(l['research_score']-r['research_score']))
            t1,t2=span(l),span(r)
            if not len(t1) or len(t1)!=len(t2):
                missing_evidence+=1;continue
            peaks.append(float(max(abs(t1-t2))))
            flags+=sum(i['suggest_replay']!=j['suggest_replay'] for i,j in zip(l['word_evidence'],r['word_evidence']))
    return dict(all=len(a),both_valid=len(diff),withheld_first=sum(q['research_score'] is None for q in a.values()),withheld_second=sum(q['research_score'] is None for q in b.values()),
        inconsistent_decisions=len(decisions),inconsistent_content=content,flag_differences=flags,incomplete_evidence=missing_evidence,
        abs_diff_median_p95_max=np.percentile(diff,[50,95,100]).tolist() if diff else None,max_seconds=max(peaks) if peaks else None,
        target_delta=threshold,target_seconds=secs,passed=bool(diff and peaks and not decisions and not missing_evidence and max(diff)<=threshold+1e-6 and max(peaks)<=secs+1e-6))
def audit(pack,full_gpu=True):
    out={}
    batches={}
    for device in ['cpu','cuda']:
        for n in [1,5]:
            if not (OUT/f'stable_{pack}_{device}_{n}.meta.json').exists():continue
            q=cli(pack,device,n)
            batches[device,n]=q
            if n==5:
                details=[compare(q[i],q[j],.01,.020) for i in range(5) for j in range(i+1,5)]
                out[device+'_five_runs']=dict(pairs=len(details),all_pairs_pass=all(r['passed'] for r in details),
                    worst=max(details,key=lambda r:r['abs_diff_median_p95_max'][2]),
                    maximum_time_delta=max(r['max_seconds'] for r in details),maximum_changed_flags=max(r['flag_differences'] for r in details),
                    maximum_content_differences=max(r['inconsistent_content'] for r in details))
        if (device,1) in batches and (device,5) in batches:
            out[device+'_independent_process']=compare(batches[device,1][0],batches[device,5][0],.01,.020)
    if full_gpu:
        a=full(pack)
        if ('cuda',5) in batches:out['gpu_crop_queue']=compare(a,batches['cuda',5][4],.1,.020)
        b=(batches.get(('cpu',1)) or batches.get(('cpu',5)))[0]
        out['cpu_vs_gpu']=compare(a,b,.50,.040)
    print(json.dumps(out,indent=1))
    (OUT/(pack+'_stability.json')).write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':audit(sys.argv[1],'partial' not in sys.argv)
