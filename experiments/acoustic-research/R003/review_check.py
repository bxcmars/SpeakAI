"""Check an independent panel without exposing any scores until both panels are complete.
Do not create human annotations. A release pin is distinct from human approval."""
from prepare_review import clips,R,OUT,immutable
import rate
from run_release import deployment
from validation import metrics,icc_stats,clustered_icc
from collections import Counter
from pathlib import Path
import argparse,numpy as np,json,sys
PIN=R/'frozen-model.json'
def status():
    h=clips()
    if h['clips_sha256']!=rate.CLIPS:raise ValueError('Clip inventory')
    answers=[rate.read_panel(p) for p in 'AB']
    if all(answers):rate.distinct(*(next(iter(v.values()))['reviewer'] for v in answers))
    lock=json.loads(PIN.read_text('utf8')) if PIN.exists() else None
    summary=dict(materials=h,panels={k:len(a) for k,a in zip('AB',answers)},
        requested_per_panel=160,complete=all(len(v)==160 for v in answers),frozen_model=lock,
        production_enabled=False,expert_qualification='manual verification required',upstream='manual provenance check required')
    if lock:
        folder=OUT/lock['folder']
        assert folder.resolve().parent==OUT
        if lock['digest']!=deployment(folder):raise ValueError('Frozen scoring code changed')
    return summary,answers
def pin(folder):
    pack=(OUT/folder).resolve()
    if pack.parent!=OUT or not (pack/'coach.py').is_file() or not (pack/'assets/sha256.json').is_file():raise ValueError('Expected a prepared offline release')
    digest=deployment(pack)
    v=dict(folder=pack.name,digest=digest,content=rate.LOCK,clips=rate.CLIPS)
    immutable(PIN,json.dumps(v,indent=2).encode('utf8'))
    return v
def get_targets(rows,answers):
    result=[]
    for q in rows:
        k=q['key']
        pair=[a[k] for a in answers]
        if any('exclude' in x for x in pair):
            result.append((q,None));continue
        result.append((q,[rate.overall(q,x) for x in pair]))
    return result
def report(all_rows,records,release_prior):
    figures={}
    usable=[(r,t) for r,t in all_rows if t is not None]
    ref=[np.mean(t) for r,t in usable if r['split']=='train']
    if len(ref)==0:return {'state':'training_reference_missing'}
    for split in ('train','holdout'):
        eligible=[(r,t) for r,t in usable if r['split']==split]
        block={'original_n':sum(r['split']==split for r,t in all_rows),'rated_n':len(eligible)}
        block['excluded_by_any_judge']=block['original_n']-block['rated_n']
        figures[split]=block
        if len(eligible)<2:continue
        a=np.array([t for r,t in eligible],float)
        y=a.mean(1)
        sp=np.array([r['speaker'] for r,t in eligible])
        icc=icc_stats(a,verified_design=True)
        rat=icc['ICC_Ak']
        block.update(panel=icc,panel_ci=clustered_icc(a,sp,reps=2000),icc_pass=bool(rat is not None and rat>=.80),
            # Two distinct self-declared IDs permit a panel calculation, not credential validation.
            supported_size=bool(len(y)>=(40 if split=='train' else 20) and len(set(sp))>=(8 if split=='train' else 4) and np.ptp(y)>=25))
        score=np.array([records[r['key']]['research_score'] for r,t in eligible],float)
        block['model_vs_panel_train_mean']=metrics(y,score,sp,float(np.mean(ref)))
        block['model_vs_model_train_mean']=metrics(y,score,sp,float(release_prior))
        block['withheld']=Counter(records[r['key']]['reason'] for r,t in eligible if records[r['key']]['reason'])
        block['model_outputs_all_80']=sum(records[r['key']]['research_score'] is not None for r,t in all_rows if r['split']==split)
        block['expert_review_flagged']=int(sum(np.ptp(a,axis=1)>15))
    figures['manual_disposition']='Independent review of credentials, distribution, refusals and upstream overlap required.'
    figures['production_enabled']=False
    return figures
def evaluate(summary,answers):
    if not summary['complete']:raise ValueError('Both independent human panels are required')
    lock=summary['frozen_model']
    if not lock:raise ValueError('No scoring model has been frozen')
    rows=rate.assignment()
    targets=get_targets(rows,answers)
    folder=OUT/lock['folder']
    sys.path.insert(0,str(folder))
    from coach import Coach
    from score import policy
    sys.addaudithook(policy)
    model=Coach()
    output=R/'independent-replay.jsonl'
    records={json.loads(line)['key']:json.loads(line) for line in output.read_text('utf8').splitlines()} if output.exists() else {}
    for k,record in records.items():
        if k not in {r['key'] for r in rows} or record['release_digest']!=lock['digest']:raise ValueError('Unexpected prior release')
    with output.open('a',encoding='utf8') as f:
        for q in rows:
            k=q['key']
            if k in records:continue
            value=model.score(R/'clips'/(k+'.wav'),q['text'])
            assert value['official_score'] is None
            records[k]=dict(key=k,release_digest=lock['digest'],**value)
            print(json.dumps(records[k],allow_nan=False),file=f,flush=True)
    assert len(records)==160
    stats=report(targets,records,model.config['train_mean'])
    stats['panels_sha256']=[__import__('hashlib').sha256(json.dumps(a,sort_keys=True).encode()).hexdigest() for a in answers]
    immutable(R/'independent-metrics.json',json.dumps(stats,indent=2,allow_nan=False).encode('utf8'))
    return stats
if __name__=='__main__':
    if (R/'已取消.md').is_file():
        print(json.dumps({'status':'cancelled','new_ratings':False,'action_required':False,'validation_source':'existing_public_expert_ratings'}));sys.exit(0)
    arg=argparse.ArgumentParser()
    arg.add_argument('--pin')
    arg.add_argument('--audit',action='store_true')
    args=arg.parse_args()
    s,a=status()
    if args.pin:
        if args.audit:raise ValueError('Freeze independently before audit.')
        pin(args.pin);s,a=status()
    if args.audit:
        if s['complete']:s['audit']=evaluate(s,a)
        else:s['audit']='not run. Awaiting real human ratings. No predictions made.'
    print(json.dumps(s,indent=2,allow_nan=False))

