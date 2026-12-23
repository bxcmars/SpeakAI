"""Same exact PCM at a new location in controlled article edits. Descriptive, no progress labels."""
from measure34 import read_runs, D, dist, total, sha, np, sys, json, Counter, defaultdict, wave
import hashlib
def intervals(ex):
    path=D/ex['audio']
    if sha(path)!=ex['sha']:raise ValueError(path)
    with wave.open(str(path),'rb') as f:
        assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,1)
        h={}
        for w in ex['utterances']:
            a,b=[round(16000*t) for t in w['seconds']]
            f.setpos(a)
            pcm=f.readframes(b-a)
            assert len(pcm)==2*(b-a)>0
            h[w['index']]=(w['source'],hashlib.sha256(pcm).hexdigest(),a/16000,b/16000)
        return h

def compare(ex,r,base,baseline):
    assert ex['text']==base['text'] and ex['speaker']==base['speaker']
    original=intervals(base);shifted=intervals(ex)
    assert sorted(set(original)-set(shifted))==ex['expected_missing']
    if ex['expected_missing']:
        first=ex['expected_missing'][0]
        following=ex['expected_missing'][-1]+1
    else:first=following=ex['events'][0]['before']
    def mapping(u,k):
        return {(a['first'],a['stop']):a for a in u['segments'] if a['sentence']==k}
    for k,s in shifted.items():
        q=original[k]
        assert q[:2]==s[:2]
        area=('preceding' if k==first-1 else 'following' if k==following else 'upstream' if k<first else 'downstream')
        ma=mapping(baseline,k);mb=mapping(r,k)
        assert ma or mb
        for unit in sorted(set(ma)|set(mb)):
            a,b=ma.get(unit,{}),mb.get(unit,{})
            x,y=a.get('research_score'),b.get('research_score')
            span1,span2=a.get('source_range_seconds'),b.get('source_range_seconds')
            rec=dict(key=ex['key'],source=s[0],kind=ex['kind'],speaker=ex['speaker'],sentence=k,first=unit[0],stop=unit[1],
                     same_partition=bool(a and b),area=area,before=x,after=y,base_reason=a.get('reason'),edit_reason=b.get('reason'),
                     base_span=span1,edit_span=span2,shift_s=round(s[2]-q[2],6),pcm_hash=s[1])
            if span1 and span2:
                d=np.array(span2)-np.array(span1)-(s[2]-q[2])
                rec.update(edge_delta_s=round(float(abs(d).max()),6),center_delta_s=round(float(abs(d.mean())),6))
            if x is not None and y is not None:
                rec['change']=round(y-x,4)
                rec['abs_change']=abs(rec['change'])
            yield rec

def stats(rows):
    good=[r for r in rows if 'change' in r]
    return dict(windows=len(rows),speakers=len(set(r['speaker'] for r in rows)),unique_source_audio=len(set(r['pcm_hash'] for r in rows)),
        changes_to_partition=sum(not r['same_partition'] for r in rows),both=total(len(good),len(rows)),
        before_only=sum(r['before'] is not None and r['after'] is None for r in rows),
        after_only=sum(r['after'] is not None and r['before'] is None for r in rows),
        neither=sum(r['after'] is r['before'] is None for r in rows),signed=dist([r['change'] for r in good]),
        absolute=dist([r['abs_change'] for r in good]),above_8=sum(r['abs_change']>8 for r in good),
        above_12=sum(r['abs_change']>12 for r in good),
        edge=dist([r.get('edge_delta_s') for r in good]),center=dist([r.get('center_delta_s') for r in good]))
def report(folder,partial=False):
    meta,pairs=read_runs(folder,partial)
    by_sp={e['speaker']:(e,r) for e,r in pairs if e['kind']=='intact'}
    rows=[z for e,r in pairs if 'utterances' in e and e['kind']!='intact' and e['speaker'] in by_sp
          for z in compare(e,r,*by_sp[e['speaker']])]
    ret=dict(config=meta,partial=partial,all=stats(rows))
    print('all',ret['all'])
    for category in ('area','kind'):
        ret[category]={}
        for k in sorted(set(q[category] for q in rows)):
            res=stats([v for v in rows if v[category]==k])
            ret[category][k]=res
            print(k,res['both'],[res['absolute'].get(j) for j in ('p50','p95','hi')],res['above_8'],res['above_12'])
    ret['rows']=sorted(rows,key=lambda r:r.get('abs_change',-1),reverse=True)
    target=D/(folder+('_partial' if partial else '')+'_context35.json')
    target.write_text(json.dumps(ret,indent=1,allow_nan=False),'utf8')
if __name__=='__main__':report(sys.argv[1],'--partial' in sys.argv)
