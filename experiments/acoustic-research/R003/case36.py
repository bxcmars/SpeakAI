"""Only rerun cases affected by the contextual alignment change, with the original files unchanged."""
from measure34 import read_runs, D, sha, event_check, sys, json
from contextual36 import attach
import copy

def candidates(folder,partial):
    meta,pairs=read_runs(folder,partial)
    eligible=0;cases=[]
    for ex,r in pairs:
        if not r.get('overview'):continue
        eligible+=1
        row={k:r[k] for k in ['observed','document','spoken_forms','raw_asr_words'] if k in r}
        if attach(row,r['audio']['seconds']):cases.append((ex,r))
    print('checked',folder,len(pairs),eligible,'affected',len(cases),[e['key'] for e,_ in cases],flush=True)
    return cases
def test(device,partial):
    matched=[]
    for folder in ('full_dev2','frozen34'):matched+=candidates(folder,partial)
    if not device or not matched:return
    from reading36 import Reader,signature
    from lab34 import validate,atomic
    from run_chain import deployment
    assert deployment(D.parent/'runtime9')=='2210b0ca9bb533bd8782f5710c0da05fd8703ab52fea3a2d1776c7e5f0b2efbf'
    out=D/'correction36'/device
    out.mkdir(parents=True,exist_ok=True)
    api=Reader(device);measures=[]
    # Handle paragraph skips first so a regression is visible early.
    for ex,r in sorted(matched,key=lambda z:z[0]['kind']!='skip_paragraph'):
        target=out/(ex['key']+'.json')
        if target.exists():
            new=json.loads(target.read_text('utf8'))
        else:
            p=D/ex['audio'];assert sha(p)==ex['sha']
            new=api.read(p,ex['text'])
            validate(new)
            atomic(target,new)
        assert new['wave_sha256']==r['wave_sha256'] and new['code']==signature() and new['device']==device
        alt=new.get('overview',{});old=r['overview']
        result=dict(key=ex['key'],corrected=new.get('contextual_spoken_forms'),before=old['acoustic_words'],after=alt.get('acoustic_words'),
             before_events=old['events'],after_events=alt.get('events'),before_omitted=old.get('omitted_words'),after_omitted=alt.get('omitted_words'))
        if 'expected_missing' in ex:
            a=event_check(ex,r);b=event_check(ex,new)
            result.update(initial=a,proposed=b)
        measures.append(result)
        print(ex['key'],result['corrected'],result['before'],result['after'],result.get('initial',{}).get('hit'),result.get('proposed',{}).get('hit'),result.get('proposed',{}).get('erroneous_acoustic_words'),flush=True)
    atomic(out/('partial_results.json' if partial else 'results.json'),measures)
if __name__=='__main__':test(sys.argv[1] if len(sys.argv)>1 and sys.argv[1] in ('cpu','cuda') else None,'--partial' in sys.argv)
