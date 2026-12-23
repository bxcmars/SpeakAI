"""One fixed controlled recording, one existing cold run and four warm passes with identical inputs."""
from pathlib import Path
from passage44 import config,collect,check,code,read,read_back,ensure,digest,identity,STORE
from article44 import estimate
from capture44 import D,dump
from article_engine34 import torch
from reading42 import Reader
import time,json
def measurements(r):
    return {w['index']:(w['first_peak_s'],w['last_peak_s'],*w['replay_seconds']) for g in r['segments'] for w in g['word_evidence']}
def run():
    check();cfg=config()
    a=read(STORE/'correct-EBVS_repeat-cuda.json')
    rec=read_back(a['receipt']);base=rec['measurement'];z=read(a['estimate_data'])
    row=next(e for e in read(D/'edited.json') if e['key']=='EBVS_repeat')
    wav=D/row['audio'];text=row['text'];engine=Reader('cuda')
    ensure(digest(wav)==base['wave_sha256']==row['sha'] and identity(text)==rec['text_sha256']==z['text_sha256'],'different_inputs')
    ensure(z['software']==code() and base['device']=='cuda','original_software_changed')
    runs=[];bm=measurements(base)
    for i in range(4):
        tic=time.perf_counter();orig=engine.head;engine.head=collect(orig)
        try:
            r=engine.read(wav,text)
            cues,table=engine.head.extract(r,wav)
        finally:engine.head=orig
        ensure(r['wave_sha256']==base['wave_sha256'] and r['document']['text_sha256']==rec['text_sha256'],'drifted_source')
        v=estimate(r,table,cfg)
        saved_content=json.loads(json.dumps(r['content'],allow_nan=False))
        raw_diffs=[k for k in r['content'] if r['content'][k]!=base['content'][k]]
        normalized_diff=[k for k in saved_content if saved_content[k]!=base['content'][k]]
        same=(v['state']==z['state'] and v['warnings']==z['warnings'] and v['scope']==z['scope'] and v['omissions']==z['omissions']
           and saved_content==base['content'] and [(g['state'],g['reason']) for g in r['segments']]==[(g['state'],g['reason']) for g in base['segments']]
           and all([(w.get('suggest_replay'),w.get('acoustic_evidence',{}).get('independent_phone_check')) for w in x['word_evidence']]==
                 [(w.get('suggest_replay'),w.get('acoustic_evidence',{}).get('independent_phone_check')) for w in y['word_evidence']] for x,y in zip(r['segments'],base['segments'])))
        vals=measurements(r);ensure(set(vals)==set(bm),'coverage_changed')
        ends=max(abs(x-y) for j in vals for x,y in zip(vals[j],bm[j]))
        local=max(abs(q['research_score']-old['research_score']) for q,old in zip(r['segments'],base['segments']) if q['research_score'] is not None)
        delta=abs(v['dimensions']['estimate']-z['dimensions']['estimate'])
        summary=dict(run=i+2,estimate=v['dimensions']['estimate'],max_segment_delta=local,delta=delta,max_endpoint_delta_seconds=ends,
           same_decisions=same,internal_differences=raw_diffs,serialized_differences=normalized_diff,observed_words=len(vals),elapsed_seconds=round(time.perf_counter()-tic,3))
        runs.append(summary);print(summary,flush=True)
    ensure(digest(wav)==base['wave_sha256'],'changed_audio')
    out=dict(version='R003.44',original_receipt=digest(a['receipt']),code=code(),device='cuda',input_count=1,
           wave_sha256=row['sha'],text_sha256=identity(text),reference_recording='EBVS_repeat',n=5,original=z['dimensions']['estimate'],
           stable=all(v['same_decisions'] and max(v['max_segment_delta'],v['delta'])<=.0100001 and v['max_endpoint_delta_seconds']<=.0200001 for v in runs),
           peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),runs=runs,not_genuine_rereading=True,whole_score_enabled=False)
    target=STORE/'repeat-verified.json'
    if target.exists():
        target=STORE/'repeat-history'/('run-'+identity(json.dumps(out,sort_keys=True))[:16]+'.json')
    dump(target,out)
    print('saved',target)
    ensure(out['stable'],'different_repeat_decisions')
if __name__=='__main__':run()
