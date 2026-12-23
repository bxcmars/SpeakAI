"""Scorer replay, eligibility, group effects and paired bootstrap using official ratings."""
from corpus import *
def log(which,version='_v2'):
    rows=list(map(json.loads,(OUT/('wave_'+which+version+'.jsonl')).read_text(encoding='utf8').splitlines()))
    assert len({z['id'] for z in rows})==len(rows)
    assert len({z['model'] for z in rows})==1
    return {z['id']:z for z in rows}
def oof_interval(diff,sp,rng):
    # paired, equal speaker weight
    a=np.array([diff[sp==g].mean() for g in np.unique(sp)])
    roll=rng.choice(a,(10000,len(a))).mean(1)
    return [float(a.mean()),*np.quantile(roll,[.025,.975]).tolist()]
def analyze_all(which='test_cuda',output='audit_v2.json',version='_v2'):
    rows=[r for r in load_rows() if r['part']=='test']
    wr=log(which,version); ids=[r['id'] for r in rows]
    assert set(wr)==set(ids) and len(wr)==2500
    for v in wr.values():assert v['official_score'] is None and (v['research_score'] is None)==bool(v['reason'])
    y=np.array([r['y'][0] for r in rows])
    speaker=np.array([r['speaker'] for r in rows])
    a=np.array([wr[k]['research_score'] for k in ids],float)
    valid=np.isfinite(a)
    t=np.array([wr[k]['runtime'] for k in ids])
    oldr=old()
    native=np.array([oldr[k]['predictions'].get('overall',np.nan) for k in ids])
    prev=native*.9063334977086515+9.907456777974403
    paired=np.array([eligible(oldr[k]) for k in ids])
    full=np.load(OUT/('selected3.npz' if version.startswith(('_v3','_v4','_v5','_v6')) else 'selected.npz'))['p']
    assert list(np.load(OUT/'cleanfolds/test_replay.npz')['ids'])==ids
    assert list(np.load(OUT/'consistency_test.npz')['ids'])==ids
    expected=np.load(OUT/'consistency_test.npz')['keep']
    rng=np.random.default_rng(20261217)
    cfg=json.loads((OUT/('cal3.json' if version.startswith(('_v3','_v4','_v5','_v6')) else 'calibration.json')).read_text())
    prior=cfg['train_mean']
    levels=DATA/'speechocean762-release/speechocean762/test'
    age=dict(line.split() for line in (levels/'spk2age').read_text().splitlines())
    minors=np.array([int(age[g])<18 for g in speaker])
    ratings=np.stack([r['raters'][0] for r in rows])
    all_scores={}
    for name,mask,p in [('unfiltered',np.ones_like(valid),full),('replay',valid,a),('previous',paired,prev),
                        ('paired_new',paired&valid,a),('paired_old',paired&valid,prev),('raw_paired',paired,full),
                        ('under18',minors&valid,a),('adult',~minors&valid,a)]:
        m=scores(y[mask],p[mask],speaker[mask])
        q=np.abs(y-p)
        base=np.abs(y-prior)
        m['baseline']=float(np.mean([base[speaker==k][mask[speaker==k]].mean() for k in np.unique(speaker[mask])]))
        m['improvement']=1-m['MAE']/m['baseline']
        m['abs_error_percentiles']=np.percentile(q[mask],[50,80,90,95,99,100]).tolist()
        m['exceed_15']=int(sum(q[mask]>15))
        m['mean_range']=np.ptp(ratings[mask],axis=1).mean()
        m['delta_vs_constant_95']=oof_interval((q-base)[mask],speaker[mask],rng)
        if name in ['paired_new','raw_paired']:
            m['delta_vs_previous_95']=oof_interval((q-np.abs(prev-y))[mask],speaker[mask],rng)
        all_scores[name]=m
        print(name,summary({k:v for k,v in m.items() if k in ['n','speakers','MAE','PCC','worst','lowBias','improvement','mean_range']}),m.get('delta_vs_previous_95',''))
    difference=abs(full[valid]-a[valid])
    more=dict(model=next(iter(wr.values()))['model'],recordings_checked=len(wr),actual_gate=Counter(str(v['reason']) for v in wr.values()),match_disagreement=int(sum(wr[k]['reason'] in (None,'review_reading_against_reference') and bool(expected[i])!=(wr[k]['reason'] is None) for i,k in enumerate(ids))),
      runtime_quantile=np.percentile(t[valid],[50,95,100]).tolist(),cache_delta=np.percentile(difference,[50,95,100]).tolist(),
      valid_range=[int(min(Counter(speaker[valid]).values())),int(max(Counter(speaker[valid]).values()))])
    low=y<60
    more['low_coverage']=[int(sum(low&valid)),int(sum(low))]
    more['by_grade']={}
    for i,j in [(0,40),(40,60),(60,80),(80,101)]:
        s=(y>=i)&(y<j)
        chosen=s&valid
        more['by_grade'][str(i)]={'all':int(sum(s)),'eligible':int(sum(chosen)),'mae':float(abs(a[chosen]-y[chosen]).mean()),'bias':float((a[chosen]-y[chosen]).mean())}
    if (OUT/f'wave_smoke_cpu{version}.jsonl').exists():
        cpu,gpu=log('smoke_cpu',version),log('smoke_cuda',version)
        assert set(cpu)==set(gpu) and all(cpu[k]['model']==gpu[k]['model']==more['model'] and cpu[k]['reason']==gpu[k]['reason'] for k in cpu)
        difference=[abs(cpu[k]['research_score']-gpu[k]['research_score']) for k in cpu if cpu[k]['research_score'] is not None and gpu[k]['research_score'] is not None]
        more['cpu_smoke']=[len(difference),float(np.mean(difference)),max(difference)]
    print(more)
    res=dict(evaluation=all_scores,audit=more)
    (OUT/output).write_text(json.dumps(res,indent=2,default=float,allow_nan=False),'utf8')
    return res
if __name__=='__main__':
    import sys
    tag=sys.argv[1] if len(sys.argv)>1 else '_v2'
    analyze_all(output='audit'+tag+'.json',version=tag)
