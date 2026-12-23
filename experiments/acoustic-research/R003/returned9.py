"""Gate-matched diagnostics with all low-grade recordings retained in the denominator."""
from corpus import *
from validation import summarize
from probe_report import age_map
import sys
def assess(version='8',base='8'):
    ids=[r['id'] for r in load_rows() if r['part']=='test']
    rows=[r for r in load_rows() if r['part']=='test' and r['y'][0]<40]
    idx=np.array([ids.index(v['id']) for v in rows])
    sp=np.array([r['speaker'] for r in rows]);ages=age_map()
    y=np.array([r['y'][0] for r in rows]);co=np.array([r['y'][4] for r in rows])
    minor=np.array([ages[k]<18 for k in sp])
    raw=np.load(OUT/f'selected{version}.npz')
    val=np.load(OUT/'presence8_test.npz')['levelled'][idx]
    assert [r['id'] for r in rows]==list(raw['ids'][idx])
    src=OUT/f'release_runtime{base}_low_cuda.jsonl'
    data=[json.loads(q) for q in src.read_text('utf8').splitlines()]
    assert len(data)==75 and all(t['official_score']==None and sha(DATA/r['wav'])==t['wave_sha256'] and t['id']==r['id'] for r,t in zip(rows,data))
    p0=raw['before'][idx];p=raw['p'][idx]
    returned=np.array([d['research_score'] for d in data],float)
    actual=version==base
    source=returned if actual else np.where(np.isfinite(returned),p,np.nan)
    speech=val[:,10]>=.24
    results={}
    for name,m in [('all',y<40),('adult',~minor),('minor',minor),('speech',speech),('normal_minor',speech&minor),
                   ('no_guard',raw['cap'][idx]>=99.999),('complete_minor',minor&(co>=80)),('grade20_40',y>=20),('grade_lt20',y<20)]:
        entry={k:summarize(y,v,sp,m) for k,v in [('raw',p0),('guarded',p),('returned' if actual else 'matched',source)]}
        entry['reasons']=dict(Counter(str(d['reason']) for keep,d in zip(m,data) if keep))
        results[name]=entry
        print(name,*(('%d/%d'%(e['n'],e['all']),round(e['positive_mean'],2) if e['n'] else 'n/a') for e in list(entry.values())[:3]))
    if actual:
        results['numeric_delta_returned']=float(np.nanmax(abs(source-p)))
        print('maximum difference on returns',results['numeric_delta_returned'],results['all']['reasons'])
    target=OUT/(('actual' if actual else 'fixedmask')+f'_{version}_{base}_low.json')
    target.write_text(json.dumps(results,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':assess(*sys.argv[1:])
