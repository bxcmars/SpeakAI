"""Immutably replay prior receipts that are unaffected by the validation change."""
from run_release import *
from new_real import material
from real_checks import evaluate,pairs
from context18 import follow
from coach18 import ContextCoach
from score import policy
def records(name):
    if name=='fresh':
        assert hexdigest(OUT/'runtime9_fresh_cuda.jsonl')=='bb0a01b71769914eeb73707cb76650c70ae7c6bbe26d221502c46a6e5b5205d7'
        return material()
    elif name=='learners':return pairs('learners')
    else:raise ValueError(name)
def run(name,model,device):
    before=OUT/f'runtime9_{name}_cuda.jsonl'
    prev=[json.loads(v) for v in before.read_text('utf8').splitlines()]
    stamp=deployment(OUT/'runtime9')
    sig=hashlib.sha256(''.join(hexdigest(OUT/p) for p in ['context18.py','edges18.py','crop18.py','coach18.py']).encode()).hexdigest()
    assert all(d['deployment']==stamp for d in prev)
    all_rows=[]
    changes=0
    tag=f'context18_{name}_{device}'
    out=OUT/(tag+'.jsonl')
    tic=time.perf_counter()
    for (m,p,t),old in zip(records(name),prev,strict=True):
        assert old['key']==m['key'] and old['source_hash']==m['source_hash']
        if not m['skip'] and follow(old['reason'],m['start']!=None and m['end']!=None):
            n=model.score(p,t,m['start'],m['end'])
            assert n['official_score'] is None
            if n['research_score']!=None:assert n.get('additional_check',{}).get('promoted')
            new=dict(**m,**n,deployment=stamp,eligibility=sig)
            changes+=1
            if changes%10==0:print(name,'checked',changes,round(time.perf_counter()-tic,1),flush=True)
        else:new=old|dict(unchanged_prior_receipt=True)
        if old['research_score']!=None:assert old['research_score']==new['research_score']
        all_rows.append(new)
    report=evaluate(all_rows)
    report.update(eligibility=sig,old_data=hexdigest(before),replayed=changes,changed_scores=0,
         scope='Development regression using cached GPU receipts except eligibility reconsidered on '+device)
    print(name, {k:v for k,v in report.items() if k in ['reasons','valid_pairs','coverage','absolute_median','absolute_p95','signed_mean','pass_study_targets']},flush=True)
    print(collections.Counter(r.get('additional_check',{}).get('independent_acoustic_block') for r in all_rows if r['reason']),flush=True)
    out.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in all_rows),'utf8')
    out.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':
    sys.addaudithook(policy)
    device=sys.argv[1]
    model=ContextCoach(device)
    for group in sys.argv[2:]:run(group,model,device)
