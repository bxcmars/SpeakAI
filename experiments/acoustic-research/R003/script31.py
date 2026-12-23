"""Fixed local script checks. These are intended edits and replay anchors, not expert grades."""
from frames import *
import sys
from collections import Counter
sys.path.insert(0,str(OUT/'runtime9'))
from reading import split,alignment
def main():
    d=LOCAL/'reports/pronunciada/independent-input'
    items=json.loads((d/'cases.json').read_text('utf8'))['recordings']
    logs=OUT/'release_runtime9_local_cuda.jsonl'
    actual={r['id']:r for r in map(json.loads,logs.read_text('utf8').splitlines())}
    counts=Counter();scenes=[]
    for meta in items:
        key=meta['id']
        if key not in [f'R0{k}' for k in range(1,7)]:continue
        r=actual[key]
        path=(d/meta['wav']).resolve()
        orig=json.loads(path.with_name('metrics.json').read_text('utf-8-sig'))['cases'][key]
        assert sha(path)==orig['pcm']['sha256']==r['wave_sha256']
        ref=split(meta['reference']);said=orig['expected_spoken_words']
        intended=[('possible_'+kind,i,ref[i] if i is not None else None,said[j] if j is not None else None)
             for kind,i,j in alignment(ref,said) if kind!='match']
        assert r['official_score'] is None and r['research_score'] is None and r['reason']=='whole_reading_not_validated'
        segments=r['segments'];assert len(segments)==2 and all(s['official_score'] is None for s in segments)
        assert segments[0]['source_range_seconds'][1]==segments[1]['source_range_seconds'][0]
        assert abs(segments[1]['source_range_seconds'][1]-orig['seconds'])<.002
        words=[w for s in segments for w in s['word_evidence']]
        assert [w['word'].lower() for w in words]==ref
        alerts=[]
        for q in r['content']['issues']:
            k=q['kind'];i=q['reference_index'];lo,hi=q['replay_seconds']
            assert 0<=lo<hi<=orig['seconds']+.001
            event=(k,i,q['reference'],q['heard'])
            planned=event in intended
            if planned:intended.remove(event)
            witness=words[i].get('acoustic_evidence',{}) if i is not None else {}
            corroborated=witness.get('independent_phone_check',False)
            e=dict(event=event,as_scripted=planned,range=[lo,hi],reference_phone_support=corroborated)
            counts['planned_found' if planned else 'unexpected']+=1
            if k in ('possible_omission','possible_substitution'):
                counts[('supported_' if corroborated else 'only_transcript_')+('planned' if planned else 'unexpected')]+=1
            if k=='possible_omission' and q['reference']=='aloud':
                after=next(t for t in meta['targets'] if t['word']=='after')
                l,h=after['reference']
                left=words[i-1];right=words[i+1]
                assert right['word']=='AFTER' and left['word']=='READ'
                e.update(anchor_seconds=[l,h],after_phone_included=lo<=l<h<=hi,
                     contains_left_peak=lo<=left['last_peak_s']<=hi,contains_right_peak=lo<=right['first_peak_s']<=hi)
            alerts.append(e)
        counts['planned_missing']+=len(intended)
        scenes.append(dict(case=key,segments_available=sum(s['research_score'] is not None for s in segments),
             alerts=alerts,unmatched=intended,sha=r['wave_sha256']))
    assert len(scenes)==6
    report=dict(scope='script-level checks only. No new listening or teacher scores.',input=sha(logs),counts=counts,examples=scenes)
    print(counts)
    for r in scenes:
        for z in r['alerts']:
            if 'after_phone_included' in z:print(r['case'],z)
    (OUT/'script31.json').write_text(json.dumps(report,indent=2),'utf8')
if __name__=='__main__':main()
