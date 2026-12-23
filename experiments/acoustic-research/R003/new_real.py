"""Prospective fresh utterances for the repeated-phrase study. Speakers overlap earlier L2 study."""
from run_release import *
from collections import Counter
from real_checks import evaluate
D=OUT/'external/l2arctic/paired-new'
def material():
    p=D/'excerpts.json'
    assert hexdigest(p)=='24ff9ef29014d53924202ca54dcb851d0a08e2eb4e1ccafc01a2e77e8496b8a5'
    src=json.loads(p.read_text('utf8'))
    old=json.loads((D.parent/'paired-phrases/excerpts.json').read_text('utf8'))
    assert not {r['prompt'] for r in old}&{r['prompt'] for r in src}
    assert not {r['wav_sha'] for r in old if 'wav_sha' in r}&{r['wav_sha'] for r in src if 'wav_sha' in r}
    n=Counter()
    for r in src:
        s=r['speaker'];g=r['group']
        n[(s,g)]+=1
        path=D/s/(r['prompt']+'.wav')
        meta=dict(key=r['id'],actor=s,statement=g,rep=n[s,g],start=r.get('start'),end=r.get('end'),
            seconds=r.get('duration'),skip=r.get('skip'),source_hash=r.get('wav_sha'))
        if not r.get('skip'):assert hexdigest(path)==r['wav_sha']
        yield meta,path,r['target']
    assert len(n)==192 and set(n.values())=={2}
def verify(records):
    assert len(records)==len(set(r['key'] for r in records))==384
    assert all(z['official_score'] is None for z in records)
    info=evaluate(records)
    info['short']=dict(count=sum(bool(x.get('seconds') and x['seconds']<.8) for x in records),
                       accepted=sum(bool(x.get('seconds') and x['seconds']<.8 and x['research_score'] is not None) for x in records))
    return info
def evaluate_new(runtime,device,report):
    folder=OUT/runtime
    stamp=deployment(folder)
    dest=OUT/f'{runtime}_fresh_{device}.jsonl'
    source=list(material())
    old=[json.loads(q) for q in dest.read_text('utf8').splitlines()] if dest.exists() else []
    seen={r['key'] for r in old}
    assert len(seen)==len(old) and all(z['deployment']==stamp for z in old)
    if not report:
        sys.path.insert(0,str(folder))
        from coach import Coach
        from score import policy
        sys.addaudithook(policy)
        model=Coach(device)
        start=time.perf_counter()
        with dest.open('a',encoding='utf8') as out:
            for i,(m,path,text) in enumerate(source,1):
                if m['key'] in seen:continue
                if m['skip']:z=dict(state='source_missing',reason=m['skip'],research_score=None,official_score=None)
                else:z=model.score(path,text,m['start'],m['end'])
                assert z['official_score'] is None
                rec=dict(**m,**z,deployment=stamp)
                old.append(rec)
                print(json.dumps(rec,allow_nan=False),file=out,flush=True)
                if i%24==0:print(runtime,i,round(time.perf_counter()-start,2),flush=True)
    if report:
        info=verify(old)
        print({k:v for k,v in info.items() if k in ('all_pairs','valid_pairs','absolute_median','absolute_p95','pass_study_targets','reasons','short')})
        dest.with_suffix('.json').write_text(json.dumps(info,indent=2),'utf8')
    else:print(runtime,len(old),hexdigest(dest),flush=True)
if __name__=='__main__':evaluate_new(sys.argv[1],sys.argv[2],'report' in sys.argv)
