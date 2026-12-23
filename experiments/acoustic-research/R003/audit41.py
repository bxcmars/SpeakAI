"""Recompute scope without rescoring. No input filtering. Compare every available recording."""
from measure34 import read_runs,D
from scope41 import scope,export,ensure,digest,render
from passage_records import read_back
from collections import Counter
import json
A=D/'scope41'
def load(f):
    return json.loads((D/f).read_text('utf-8-sig'))
def summarize(rows):
    states=Counter();counts=Counter();reasons=Counter()
    reports={}
    for name,r in rows:
        z=scope(r)
        for k in ('acoustic','matched_with_support','substitution_with_support','reference','observed_without_evidence',
                'no_reference_alignment','unassessable','sentence_count','sentence_local','retry_cues'):
            counts[k]+=z[k]
        counts['all_acoustic']+=int(z['acoustic']==z['reference']>0)
        counts['some_acoustic']+=int(z['acoustic']>0)
        counts['contains_speech_unmeasured']+=int(z['observed_without_evidence']>0)
        counts['contains_gap']+=int(z['no_reference_alignment']>0)
        counts['contains_warning']+=int(bool(z['warnings']))
        counts['all_sentences_measured']+=int(z['sentence_local']==z['sentence_count']>0)
        counts['some_signal_without_local']=counts.get('some_signal_without_local',0)+int(any(
            not s['acoustic'] and s['observed_without_evidence'] for s in z['per_sentence']))
        states.update(z['warnings']);reasons.update(z['unmeasured_by_reason'])
        reports[name]={k:v for k,v in z.items() if k!='per_sentence'}
        if z['warnings'] and z['acoustic']:
            body=render(z)
            (A/(name+'.md')).write_text(body,encoding='utf8')
    ensure(counts['reference']==counts['acoustic']+counts['observed_without_evidence']+counts['no_reference_alignment']+counts['unassessable'],'total')
    ensure(len(reports)==len(rows),'duplicate_file')
    return dict(n=len(rows),summary=dict(counts),warnings=dict(states),by_reason=dict(reasons),rows=reports)
def main():
    A.mkdir(exist_ok=True)
    _,items=read_runs('final40')
    ensure(len(items)==358,'incomplete')
    out={}
    for group in ('natural','edited'):
        out[group]=summarize([(e['key'],r) for e,r in items if (group=='natural')==(e['kind']=='continuous_reading')])
    cases=load('field40/cpu/report.json')['cases']
    for grp in ('local','control'):
        out[grp]=summarize([(k,read_back(x['receipt'])['measurement']) for k,x in cases.items() if x['group']==grp])
    ensure(out['local']['n']==6 and out['control']['n']==16,'field_count')
    for dev in ('cpu','cuda'):
        reps=load(f'long40/{dev}/report.json')
        out[dev]=summarize([(k,read_back(reps[k]['receipt'])['measurement']) for k in ('intact','changed')])
        if dev=='cuda':
            for k in ('intact','changed'):print(export(reps[k]['receipt']))
    ensure(out['cpu']==out['cuda'],'unequal_scope')
    for group,report in out.items():
        print(group,report['n'],report['summary'],report['warnings'],report['by_reason'])
    (A/'results.json').write_text(json.dumps(dict(protocol=digest(D/'protocol40.json'),groups=out),indent=1,allow_nan=False),'utf8')
if __name__=='__main__':main()
