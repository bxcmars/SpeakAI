"""One integrated engineering run on the original 358 fixed recordings. Never an independent expert test."""
from lab34 import D,HERE,validate,atomic,digest,deployment,torch
from reading40 import Reader,ARTICLE,signature
from measure34 import read_runs
from collections import Counter
import numpy as np,json,sys,time,hashlib
OUT40=D/'final40'
LOCK=D/'protocol40.json'
OLD='996a4f7afdd53a37530566a83d4a23c5bc7f4afb5593d06cf0599585252323ed'
def protocol():
    assert digest(D/'lock34.json')==OLD
    old=json.loads((D/'lock34.json').read_text('utf8'))
    assert all(digest(HERE/f)==h for f,h in old['versions'].items())
    assert all(digest(HERE/f)==h for f,h in old['evaluation_scripts'].items())
    assert deployment(HERE/'runtime9')==old['release']
    assert digest(D/'ctc37/plan.json')=='42265b0fcb1316286d732c95262ddaee2c21f4138bb7d19238fd4c6cbf940858'
    assert digest(D/'ctc37/review39_plan.json')=='75f42740c7ae875e2ac3972c80045ee00650020aa91890afdd61fd6fe0cc00f7'
    a=json.loads((D/'frozen34/config.json').read_text('utf8'))
    assert a['datasets']==old['data']
    code=signature()
    cfg=a|dict(versions=code)
    checks={f:digest(HERE/f) for f in ('passage.py','passage_records.py','final40.py','stability35.py')}
    return dict(assessment='engineering_regression_previously_exposed',source=OLD,model=ARTICLE,program=checks,
         version=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
         reported_scope=['local_acoustic_evidence','prosody','tempo','pauses','coverage','content_replay'],
         no_article_grades=True,contrast_recovery_separate=True,stability=old['stability'],config=cfg)
def freeze():
    plan=protocol()
    if LOCK.exists():assert json.loads(LOCK.read_text('utf8'))==plan,'locked experiment code changed'
    else:
        if OUT40.exists():raise RuntimeError('cannot lock after running')
        atomic(LOCK,plan)
    print('lock',digest(LOCK),'version',plan['version'],flush=True)
    return plan
def run():
    plan=freeze();cfg=plan['config']
    _,old=read_runs('frozen34')
    assert len(old)==358 and sum(e['kind']=='continuous_reading' for e,r in old)==262
    assert all(e['labels'] is None and r['official_score'] is None for e,r in old)
    OUT40.mkdir(exist_ok=True)
    conf=OUT40/'config.json'
    if conf.exists():assert json.loads(conf.read_text('utf8'))==cfg
    else:atomic(conf,cfg)
    api=Reader('cuda');assert api.fingerprints==cfg['versions']
    states=Counter();adjustments=Counter();start=time.perf_counter()
    for i,(e,prior) in enumerate(old,1):
        name=e['key'];file=OUT40/(name+'.json');src=D/e['audio']
        assert digest(src)==prior['wave_sha256']==e['sha']
        if file.exists():r=json.loads(file.read_text('utf8'))
        else:
            r=api.read(src,e['text'])
            validate(r)
            if r.get('overview'):
                assert all(v is None or np.isfinite(v) for v in r['article_features'].values())
                for j in r['review_only_sentences']:
                    assert r['sentences'][j]['acoustic_words']==0 and r['sentences'][j]['source_range_seconds'] is None
            atomic(file,r)
        assert r['model']==ARTICLE and r['code']==cfg['versions'] and r['wave_sha256']==e['sha'] and r['device']=='cuda'
        assert r['document']['text_sha256']==prior['document']['text_sha256']
        assert r['whole_score'] is r['research_score'] is r['official_score'] is None
        states[r['state']]+=1
        flags=[k for k,v in [('contrast',r.get('interference_check',{}).get('applied')),('review',r['review_only_sentences']),
                            ('edges',r['boundary_adjustments']),('contraction',r.get('contextual_spoken_forms')),('pause',r['pause_adjustments'])] if v]
        adjustments.update(flags)
        if i%10==0 or flags or i in (1,len(old)) or r['state']=='withheld':
            print(i,name,r['state'],r.get('overview',{}).get('acoustic_words'),flags,round(time.perf_counter()-start,2),flush=True)
    assert plan==protocol()
    result=dict(states=dict(states),changes=dict(adjustments),torch_peak=round(torch.cuda.max_memory_allocated()/2**20,1),
           n=len(old),elapsed_current_process=round(time.perf_counter()-start,3),version=plan['version'])
    atomic(D/'summary40.json',result);print('done',result,flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['freeze']:freeze()
    elif sys.argv[1:]==['run']:run()
