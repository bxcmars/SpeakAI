"""Paired comparison of original decisions and after CPU review, without changing score, return or replay."""
from inspect42 import S,read,read_back,metadata,scope,check_clips,sha
from stability40 import extract
from stability35 import differences
from scope41 import ensure
from passage_records import replay
from decision43 import render,recover_view
import time,json
def run():
    meta=metadata();results={};raw={};final={}
    for name in ('cpu','cuda'):
        entry=read(S/('captured-cuda.json' if name=='cuda' else 'expanded-cpu.json'))
        src=entry['receipt'];r=read_back(src)['measurement']
        ensure(r['wave_sha256']==meta['sha'] and r['device']==name,'input')
        previous=read(S/('expanded-'+name+'.json'))
        old=read_back(previous['receipt'])['measurement']
        for k in ('content','segments','sentences','transitions','speech_breaks','overview','phonetic_coverage'):
            ensure(old[k]==r[k],'unintended_observer_effect_'+k)
        start=time.perf_counter()
        info=render(src,S/'trial.wav')
        elapsed=time.perf_counter()-start
        view=recover_view(src,info['decision_path'])['measurement']
        for k in ('content','sentences','transitions','speech_breaks','article_features','phonetic_coverage'):
            ensure(r[k]==view[k],'evidence_changed')
        ensure(scope(view)==scope(r),'modified_coverage')
        a=extract(r);b=extract(view)
        ensure(a['scores']==b['scores'] and a['times']==b['times'] and not info['unresolved'],'changes_outside_cues')
        raw[name]=a;final[name]=b
        tags=['issue-0028','issue-0065','issue-0078','issue-0100','transition-258','sentence-1','sentence-147','sentence-177',
            'sentence-265','sentence-308','fragment-142','fragment-172','word-1091','word-2198']
        clips=[str(replay(src,S/'trial.wav',tag)) for tag in tags]
        results[name]=dict(**info,receipt=src,post_processing_seconds=round(elapsed,3),raw_hints=r['overview']['review_word_count'],
              final_hints=view['overview']['review_word_count'],same_raw_output_as_previous=True,
              inference_seconds=r['elapsed_seconds'],clips=check_clips(clips,S/'trial.wav',r),
              max_allocated_mib=entry.get('peak_torch_MiB'))
        print(name,info['reviewed'],info['changes'],info['unresolved'],round(elapsed,3),info['feedback'],flush=True)
    results['baseline']=differences(raw['cpu'],raw['cuda'],'device')
    results['review_channel']=differences(final['cpu'],final['cuda'],'device')
    results['same_14_clips']=results['cpu']['clips']==results['cuda']['clips']
    results['article_score']=None
    results['decision_mismatches']=[(k,x,y) for k,(x,y) in enumerate(zip(final['cpu']['decisions'],final['cuda']['decisions'])) if x!=y]
    print('original',results['baseline'],'with_review',results['review_channel'],'same_14_clips',results['same_14_clips'],flush=True)
    (S/'review43.json').write_text(json.dumps(results,ensure_ascii=False,allow_nan=False,indent=1),'utf8')
if __name__=='__main__':run()
