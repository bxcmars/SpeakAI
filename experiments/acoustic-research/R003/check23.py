"""Verification of the first frozen end-to-end candidate. No training or model selection."""
from run_release import OUT,hexdigest,deployment
from validation import summarize,metrics
from probe_report import age_map
from corpus import load_rows
from stability_audit import cli,compare
import json,numpy as np,collections
def read(p):return [json.loads(l) for l in (OUT/p).read_text('utf8').splitlines()]
def paired(a,b):
    assert len(a)==len(b)==75
    assert all(v['id']==z['id'] and v['wave_sha256']==z['wave_sha256'] and v['deployment']==z['deployment'] for v,z in zip(a,b))
    return compare({r['id']:r for r in a},{r['id']:r for r in b},.01,.020)
def build():
    full=read('release_runtime9_test_cuda.jsonl')
    low=read('release_runtime9_low_cuda.jsonl')
    book=dict(np.load(OUT/'selected9.npz'))
    stamp=deployment(OUT/'runtime9')
    assert [r['id'] for r in full]==list(book['ids']) and len(set(book['ids']))==len(full)==2500
    assert all(r['deployment']==stamp and r['official_score'] is None for r in full+low)
    rows=[r for r in load_rows() if r['part']=='test']
    y=book['y'];sp=book['sp'];vad=book['vad']
    assert np.array_equal(sp,[r['speaker'] for r in rows]) and np.allclose([r['y'][0] for r in rows],y)
    m=y<40
    young=age_map();minor=np.array([young[s]<18 for s in sp])
    prior=json.loads((OUT/'cal9.json').read_text('utf8'))['train_mean']
    a=np.asarray([r['research_score'] for r in full],float)
    recheck=paired([z for z,v in zip(full,m) if v],low)
    print('low paired',recheck)
    counts=np.asarray([sum(sum(v<4 for v in w['accuracy'])>=3 for w in r['raw']['words']) for r in rows])
    complete=np.array([r['y'][4] for r in rows])
    tests=[('all',np.ones(len(y),bool)),('adult',~minor),('minor',minor),('under40',m),('full_low',m&(complete>=80)),
            ('ordinary_low',m&(vad>=.24)),('low_adult',m&~minor),('low_minor',m&minor),('under20',y<20),
            ('one_or_no_severe',m&(counts<=1)),('two_severe',m&(counts==2)),('many_severe',m&(counts>=3)),
            ('ordinary_complete_low',m&(vad>=.24)&(complete>=95)),('grade40_60',(y>=40)&(y<60))]
    groups={}
    for label,mask in tests:
        measures={k:summarize(y,p,sp,mask) for k,p in [('before',book['before']),('guarded',book['p']),('returned',a)]}
        measures['reasons']=dict(collections.Counter(str(t['reason']) for t,v in zip(full,mask) if v))
        groups[label]=measures
        print(label,*[round(measures['returned'][k],4) if measures['returned'][k]!=None else None for k in ['n','all','speakers','MAE','positive_mean']],flush=True)
    common=[cli('runtime9',c,5) for c in ('cpu','cuda')]
    paired_device=[compare(common[0][j],common[1][j],.50,.040) for j in range(5)]
    valid=np.isfinite(a)
    quality={'all':metrics(y,a,sp,prior),'all_raw':metrics(y,book['before'],sp,prior),'all_guard':metrics(y,book['p'],sp,prior)}
    check=json.loads((OUT/'runtime9_audit.json').read_text('utf8'))['metrics']['integrated']
    for key in ['n','PCC','MAE','improvement','worst']:
        assert abs(quality['all'][key]-check[key])<1e-6
    # Coverage at the speaker level does not replace recording-level coverage.
    per_low=[]
    for s in np.unique(sp[m]):
        ix=(sp==s)&m
        per_low.append(summarize(y,a,sp,ix))
    result={'deployment':stamp,'source':hexdigest(OUT/'release_runtime9_test_cuda.jsonl'),'groups':groups,
       'low_independent_repeat':recheck,'device_runs':paired_device,'speaker_low_coverage':per_low,'metrics':quality,
       'scope':'Historical regression, unchanged deployment. Study only. No formal score.',
       'all_hardware_checks_in_this_file':bool(recheck['passed'] and all(v['passed'] for v in paired_device))}
    (OUT/'runtime9_checks23.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':build()
