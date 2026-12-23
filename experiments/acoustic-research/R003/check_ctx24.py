"""Which full, uncut recordings could change with 18a? Re-run the exact affected inputs only."""
from run_chain import full_rows,OUT,hexdigest,deployment
from context18 import follow
from challenge18 import stamp
from coach18 import ContextCoach
from score import policy
from corpus import load_rows
import time,sys,json,collections
def read(p):return list(map(json.loads,p.read_text('utf8').splitlines()))
def main():
    sys.addaudithook(policy)
    base=deployment(OUT/'runtime9')
    token=stamp()
    records={r['id']:r for r in load_rows() if r['part']=='test'}
    eligible={}
    unchanged={}
    for kind in ('test','control','local'):
        p=OUT/f'release_runtime9_{kind}_cuda.jsonl'
        old=read(p)
        inputs={k:(p,t,b) for k,p,t,b in full_rows(kind)}
        assert len(inputs)==len(old)==len({z['id'] for z in old})
        changes=[]
        for z in old:
            wav,t,parts=inputs[z['id']]
            assert z['deployment']==base and z['wave_sha256']==hexdigest(wav)
            if follow(z['reason'],False):
                assert not parts and z['official_score'] is None and z['research_score'] is None
                eligible[z['id']]=(wav,t,z)
                changes.append(z['id'])
        unchanged[kind]=dict(n=len(old),before=sum(z['research_score'] is not None for z in old),recheck=changes,log=hexdigest(p))
    for dev in ('cpu','cuda'):
        old=read(OUT/f'stable_runtime9_{dev}_5.jsonl')
        unchanged[dev]=dict(n=len(old),recheck=sum(follow(x['reason'],False) for x in old))
    print(unchanged,flush=True)
    model=ContextCoach('cuda')
    results=[]
    for key,(wav,t,z) in eligible.items():
        r=model.score(wav,t)
        assert r['official_score'] is None
        assert r.get('additional_check',{}).get('initial_reason')==z['reason']
        if r['research_score'] is not None:assert z['acoustic_score']==r['research_score']
        record=dict(id=key,y=float(records[key]['y'][0]),wave_sha256=hexdigest(wav),old=z['reason'],**r)
        results.append(record)
        print(key,record['y'],z['reason'],'=>',r['reason'],r['research_score'],flush=True)
    assert token==stamp()
    report=dict(context=token,baseline=base,coverage=unchanged,rechecks=results,
                added=sum(z['research_score'] is not None for z in results))
    (OUT/'check_ctx24.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),'utf8')
if __name__=='__main__':main()
