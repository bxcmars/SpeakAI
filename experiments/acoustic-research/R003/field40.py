"""Exercise the user-facing local entry with pre-existing genuine takes and existing controls."""
from reading40 import Reader,signature
from lab34 import D,validate,atomic,digest,torch
from run_chain import full_rows
from passage import assess,read_back,replay
from frames import LOCAL,ROOT
import json,sys,csv,time
TARGETS=dict(R02=('possible_omission',3,['aloud'],[]),R03=('possible_substitution',9,['notice'],['count']),
             R04=('possible_repetition',9,[],['notice']),R05=('possible_addition',9,[],['quickly']),
             R06=('possible_omission',3,['aloud'],[]))
def run(device):
    engine=Reader(device)
    output=D/'field40'/device;output.mkdir(exist_ok=True,parents=True)
    with (LOCAL/'data/pronunciation/pause-boundaries.csv').open(encoding='utf-8-sig') as f:
        pauses={r['sample_id']:[float(r['start_seconds']),float(r['end_seconds'])] for r in csv.DictReader(f)}
    anchors=json.loads((LOCAL/'data/pronunciation/phone-evidence-cases.json').read_text('utf-8-sig'))['recordings']
    controls=json.loads((D/'control_cuda.json').read_text('utf8'))
    stats={};first=None;start=time.perf_counter()
    for g in ('local','control'):
        for k,p,t,flag in full_rows(g):
            if g=='local' and k not in ('R01',*TARGETS):continue
            marker=output/(k+'.json')
            if marker.exists():summary=json.loads(marker.read_text('utf8'))
            else:
                summary=assess(engine,p,t,version='local-original-v1' if g=='local' else 'control-v2',prior=first if g=='local' else None)
                atomic(marker,summary)
            attempt=read_back(summary['receipt'])
            if g=='local':
                if first is None:
                    assert k=='R01'
                    first=attempt
                else:
                    assert attempt['first_recording_id']==first['recording_id']
                    assert attempt['comparison_to_previous']['kind']=='separate_files_without_progress_labels'
                    assert attempt['comparison_to_previous']['verified_progress'] is None
            r=attempt['measurement']
            validate(r)
            assert r['code']==signature() and r['device']==device and r['wave_sha256']==digest(p) and r['official_score'] is None
            events=r.get('content',{}).get('events',[])
            cues=[(e['kind'],e['before_index'],e['reference'],e['heard']) for e in events]
            out=dict(group=g,receipt=summary['receipt'],report=summary['report'],support=summary['acoustic_words'],
                     state=r['state'],reason=r['reason'],events=cues,elapsed=r.get('elapsed_seconds'),clues=r.get('independent_skip_cues',[]))
            if g=='local':
                ref=json.loads(p.with_name('metrics.json').read_text('utf-8-sig'))['cases'][k]
                assert ref['pcm']['sha256']==r['wave_sha256']
                out['intended_words']=ref['expected_spoken_words']
                out['script_match']=TARGETS[k] in cues if k in TARGETS else not cues
                out['other_cues']=[c for c in cues if c!=TARGETS.get(k)]
                clips=[e['id'] for e in events]+['transition-1']
                if k in pauses:
                    target=next(a for a in anchors if a['id']==k)
                    assert digest(ROOT/target['wav'])==r['wave_sha256']
                    f=next(z for z in target['targets'] if z['word']=='after' and z['phone']=='F')
                    w=f['reference'];event=next(e for e in events if e['reference']==['aloud'])
                    l,h=event['replay_seconds']
                    edge=r['transitions'][0];gap=edge['speech_break_range_seconds']
                    out['manual']=dict(after_f=w,clip=[l,h],includes_anchor=l<=w[0] and h>=w[1],speech_break=gap,
                        human=pauses[k],energy=edge['quiet_range_seconds'],delta=[round(x-y,4) for x,y in zip(gap,pauses[k])] if gap else None)
                    clips.extend(b['id'] for b in r['speech_breaks'] if b['transition']==0)
                out['clips']=[str(replay(summary['receipt'],p,c)) for c in clips]
            else:
                base=controls[k]
                out['same_state_as_earlier']=r['state']==base['state']
                out['same_grade_eligibility']=[s['research_score'] is not None for s in r['segments']]==[s['research_score'] is not None for s in base['segments']]
                if k in ('background_noise','wrong_reference','invalid_format','very_short','silence','low_volume','truncated','partial_content'):
                    assert not any(s['research_score'] is not None for s in r['segments'])
            stats[k]=out
            print(g,k,r['state'],summary['acoustic_words'],out.get('script_match'),len(cues),out.get('manual',''),round(time.perf_counter()-start,2),flush=True)
    totals=dict(cases=stats,peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1) if device=='cuda' else None,
                guarded=all(s.get('same_grade_eligibility',True) for s in stats.values()),scripted_hits=sum(bool(s.get('script_match')) for k,s in stats.items() if k in TARGETS))
    atomic(output/'report.json',totals)
    print(totals['guarded'],totals['scripted_hits'],totals['peak_mib'],flush=True)
if __name__=='__main__':run(sys.argv[1])
