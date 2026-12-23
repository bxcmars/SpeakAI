"""Human-label assessment at fixed inputs, including rejections. No fitting in this file."""
from run_release import OUT,hexdigest,deployment
from corpus import load_rows,DATA,old,eligible,summary
from validation import metrics,icc_stats
from collections import Counter
import sys,json,numpy as np
def ci_speaker(y,p,sp,prior,reps=6000):
    # Resample entire speakers. MAE/PCC are speaker equal. Under40 is by recording.
    a=[]
    for k in np.unique(sp):
        m=sp==k;t=m&np.isfinite(p);low=t&(y<40)
        rec=np.zeros(12,float)
        if t.any():
            x,z=y[t],p[t]
            rec[:8]=[1,abs(x-z).mean(),abs(x-prior).mean(),x.mean(),z.mean(),(x*z).mean(),(x*x).mean(),(z*z).mean()]
        rec[8:]=[sum(low),sum(m&(y<40)),np.maximum(p[low]-y[low],0).sum(),(p[low]-y[low]).sum()]
        a.append(rec)
    a=np.array(a)
    rng=np.random.default_rng(20261217)
    m=a[rng.integers(len(a),size=(reps,len(a)))].sum(1)
    def band(v):
        w=v[np.isfinite(v)]
        return np.percentile(w,[2.5,50,97.5]).tolist() if len(w) else None
    q=m[:,:8]/m[:,:1]
    r=(q[:,5]-q[:,3]*q[:,4])/np.sqrt((q[:,6]-q[:,3]**2)*(q[:,7]-q[:,4]**2))
    with np.errstate(divide='ignore',invalid='ignore'):
        return dict(reps=reps,MAE=band(q[:,1]),improvement=band(1-m[:,1]/m[:,2]),PCC=band(r),
            coverage40=band(m[:,8]/m[:,9]),positive_mean40=band(m[:,10]/m[:,8]),signed_mean40=band(m[:,11]/m[:,8]))
def distribution(x):
    return {str(k):float(np.percentile(x,k)) for k in [0,50,90,95,99,100]} if len(x) else None
def report(version,pack=None):
    pack=pack or 'runtime'+version
    base=OUT/pack
    release=deployment(base)
    cfg=json.loads((OUT/('cal'+version+'.json')).read_text('utf8'))
    assert json.loads((base/'assets/calibration.json').read_text('utf8'))==cfg
    records=[json.loads(l) for l in (OUT/f'release_{pack}_test_cuda.jsonl').read_text('utf8').splitlines()]
    rows=[r for r in load_rows() if r['part']=='test']
    prior=cfg['train_mean']
    book=np.load(OUT/('selected'+version+'.npz'))
    ids=[r['id'] for r in rows]
    assert ids==[r['id'] for r in records]==list(book['ids']) and len(rows)==2500
    assert all(z['deployment']==release and z['official_score'] is None and bool(z['reason'])==(z['research_score'] is None) and z['wave_sha256']==hexdigest(DATA/r['wav']) for r,z in zip(rows,records))
    ratings=np.stack([r['raters'][0] for r in rows])
    sp=np.array([r['speaker'] for r in rows])
    y=ratings.mean(1)
    oldb=old()
    prev=np.array([9.907456777974403+.9063334977086515*oldb[k]['predictions']['overall'] if eligible(oldb[k]) else np.nan for k in ids])
    raw=book['p'];g=np.array([r['acoustic_score'] for r in records],float)
    final=np.array([r['research_score'] for r in records],float)
    valid=np.isfinite(final);same=np.isfinite(prev)
    assert np.array_equal(final[valid],g[valid])
    timing=np.array([r['elapsed'] for r in records])
    ref=np.array([r['audio'].get('gain_db',0)>0 for r in records])
    levels=DATA/'speechocean762-release/speechocean762/test'
    age=dict(l.split() for l in (levels/'spk2age').read_text().splitlines())
    minors=np.array([int(age[q])<18 for q in sp])
    groups={}
    for name,x,mask in [('unfiltered',raw,y>=0),('acoustic',g,y>=0),('integrated',final,y>=0),
        ('previous',prev,same),('same_full',raw,same),('same_runtime',final,same&valid),('same_prior',prev,same&valid),
        ('minors',final,minors),('adult',final,~minors)]:
        data=metrics(y[mask],x[mask],sp[mask],prior)
        if name in ['unfiltered','integrated','acoustic']:data['speaker_CI']=ci_speaker(y[mask],x[mask],sp[mask],prior)
        err=x[mask]-y[mask];good=np.isfinite(err)
        data['errors_over_15']=int(sum(abs(err)>15))
        groups[name]=data
        print(name,summary({k:data[k] for k in ['n','MAE','PCC','worst','improvement']}),'low',data['under40']['n'],round(data['under40']['positive_mean'],3) if data['under40']['n'] else None,flush=True)
    diff=abs(raw-g)
    reasons={}
    for subset,m in [('all',y>=0),('under40',y<40),('under20',y<20),('20to40',(y>=20)&(y<40))]:
        reasons[subset]=Counter(str(z['reason']) for z,keep in zip(records,m) if keep)
    usable=[(z,row) for z,row in zip(records,rows) if z['research_score'] is not None]
    flagged=[];actual=[];interval_hit=[];support=[]
    for z,row in usable:
        span=z['source_range_seconds']
        wd=row['raw']['words']
        assert len(wd)==len(z['word_evidence'])
        flags=z['word_evidence']
        for rec,w in zip(flags,wd):
            l,h=rec['replay_seconds']
            assert 0<=span[0]<=l<h<=span[1]+.0002
            flagged.append(rec['suggest_replay']);actual.append(sum(x<6 for x in w['accuracy'])>=3)
        lo,hi=z['development_error_band_90'];real=row['y'][0]
        interval_hit.append(lo<=real<=hi)
        if real<40:support.append(lo<=real<=hi)
    tp=int(np.sum(np.logical_and(flagged,actual)))
    stats=dict(words=len(flagged),target=int(sum(actual)),flags=int(sum(flagged)),right=tp,precision=tp/sum(flagged) if sum(flagged) else None,
        recall=tp/sum(actual) if sum(actual) else None,band_coverage=float(np.mean(interval_hit)),band_coverage_low=float(np.mean(support)) if support else None)
    per_sp=Counter(sp[valid])
    audit=dict(deployment=release,version=records[0]['model'],metrics=groups,judges=icc_stats(ratings),reasons=reasons,
        timings_all=distribution(timing),timings_valid=distribution(timing[valid]),word_cues=stats,
        min_max_supported_per_speaker=[min(per_sp.values()),max(per_sp.values())],
        count_gain=int(ref.sum()),difference_if_unchanged=distribution(diff[~ref&np.isfinite(g)]),
        difference_if_gain=distribution(diff[ref&np.isfinite(g)]),formal_enabled=False)
    print(reasons['under40'],stats,flush=True)
    print('raw clustered 95',groups['unfiltered']['speaker_CI'],flush=True)
    (OUT/(pack+'_audit.json')).write_text(json.dumps(audit,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':report(*sys.argv[1:])

