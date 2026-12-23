"""Run the frozen main candidate on every new learner utterance. All decisions are logged.
CPU follow-up used existing receipts, this run uses a single device for the entire set."""
from run_release import *
from new_real import material
from real_checks import evaluate,pairs
from coach18 import ContextCoach
from score import policy
VERSION='18a'
def stamp():
    parts=[deployment(OUT/'runtime9')]+[hexdigest(OUT/p) for p in ['context18.py','edges18.py','crop18.py','coach18.py']]
    return hashlib.sha256(''.join(parts).encode()).hexdigest()
def run(model,group):
    device=model.device
    path=OUT/f'challenge18_{group}_{device}.jsonl'
    old=OUT/f'runtime9_{group}_cuda.jsonl'
    baseline={r['key']:r for r in map(json.loads,old.read_text('utf8').splitlines())}
    token=stamp()
    records=[json.loads(z) for z in path.read_text('utf8').splitlines()] if path.exists() else []
    seen={r['key']:r for r in records}
    assert len(seen)==len(records)
    assert all(z['validation_signature']==token for z in records)
    if group=='fresh':items=list(material())
    elif group=='learners':items=list(pairs('learners'))
    else:raise ValueError(group)
    assert set(baseline)=={m['key'] for m,p,t in items}
    tic=time.perf_counter()
    with path.open('a',encoding='utf8') as out:
        for j,(m,p,t) in enumerate(items,1):
            if m['key'] in seen:
                assert seen[m['key']]['source_hash']==m['source_hash']
                continue
            if m['skip']:result=dict(reason=m['skip'],state='source_missing',official_score=None,research_score=None)
            else:result=model.score(p,t,m['start'],m['end'])
            assert result['official_score'] is None
            rec=dict(**m,**result,validation_signature=token)
            records.append(rec);print(json.dumps(rec,allow_nan=False),file=out,flush=True)
            if j%96==0:print(group,j,round(time.perf_counter()-tic,1),flush=True)
    assert len(records)==len(baseline) and stamp()==token
    seen={r['key']:r for r in records}
    assert len(seen)==len(records)
    changes=[];old_deltas=[];regressions=[]
    for r in records:
        a=baseline[r['key']]
        assert all(a[k]==r[k] for k in ['actor','statement','rep','source_hash','start','end'])
        if a['research_score']!=None:
            if r['research_score']==None:regressions.append(r['key'])
            else:old_deltas.append(abs(a['research_score']-r['research_score']))
        elif r['research_score']!=None:
            assert r['additional_check']['promoted']
            changes.append(a['reason'])
    cpu=[json.loads(q) for q in (OUT/f'context18_{group}_cpu.jsonl').read_text('utf8').splitlines()]
    subset=[(u,seen[u['key']]) for u in cpu if not u.get('unchanged_prior_receipt')]
    cv=sum(a['reason']!=b['reason'] for a,b in subset)
    deltas=[abs(a['research_score']-b['research_score']) for a,b in subset if None not in (a['research_score'],b['research_score'])]
    chk=evaluate(records)
    chk.update(original=hexdigest(old),records=hexdigest(path),context=token,development=True,n_lost=len(regressions),
         original_delta_max=max(old_deltas),recovered_by_reason=collections.Counter(changes),
         retry_device_check=dict(both_tested=len(subset),changed=cv,both_valid=len(deltas),maximum=max(deltas) if deltas else None))
    print(group,{k:chk[k] for k in ['valid_pairs','all_pairs','coverage','absolute_median','absolute_p95','signed_mean','n_lost','original_delta_max','recovered_by_reason','retry_device_check','pass_study_targets','optimization_met']},flush=True)
    path.with_suffix('.json').write_text(json.dumps(chk,indent=2,allow_nan=False),'utf8')
    assert not regressions and not cv and max(old_deltas)<=.01 and max(deltas,default=0.)<=.5
if __name__=='__main__':
    sys.addaudithook(policy)
    model=ContextCoach('cuda')
    for group in sys.argv[1:]:run(model,group)
