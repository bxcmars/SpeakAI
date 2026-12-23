"""Whole-read regression primitives. Inputs must be genuine passage expert ratings.
No deployment, no transcribed-word match or confidence features, no concatenated sentence targets.
"""
import numpy as np
from validation import metrics
from passage_records import require_research
from whole37 import features
from collections import Counter
FIELDS=('local_p10','local_p50','local_p90','ctc_supported_share','ctc_unpaired_peak_share','longest_gap_share',
        'vowel_events_per_active_s','within_sentence_rate_iqr','pause_share','vowel_npvi','transition_p50_s',
        'transition_p90_s','pitch_span_st','pitch_reset_abs_p50_st','terminal_abs_p50_st',
        'speech_gap_share','speech_gaps_per_minute','longest_speech_gap')
def descriptors(r):
    if any(r.get(k) is not None for k in ('whole_score','official_score','research_score')):raise ValueError('whole_grade_on_input')
    if r.get('state')!='research_evidence':return None
    require_research(r)
    source=features(r)
    if not source or source!=r.get('article_features'):raise ValueError('unverified_measurement')
    if not any(g['research_score'] is not None for g in r['segments']):return None
    t=r['audio']['seconds'];breaks=r['speech_breaks']
    if not np.isfinite(t) or t<=0:raise ValueError('invalid_duration')
    lengths=[g['seconds'] for g in breaks]
    if any(v<=0 for v in lengths) or sum(lengths)>t+.001:raise ValueError('invalid_speech_breaks')
    d=source|dict(speech_gap_share=sum(lengths)/t,speech_gaps_per_minute=len(lengths)*60/t,
                  longest_speech_gap=max(lengths,default=0.))
    if set(d)!=set(FIELDS):raise ValueError('unsupported_schema')
    return {key:d[key] for key in FIELDS}
def split_audit(a,b):
    overlap={k:len({r[k] for r in a}&{r[k] for r in b}) for k in ('id','speaker','wave','pcm','text','origin')}
    return dict(overlap=overlap,blocked=any(overlap[k] for k in ('id','speaker','wave','pcm')))
def check_matrix(rows,minimum,maximum):
    if not rows or not np.isfinite([minimum,maximum]).all() or maximum<=minimum:raise ValueError('unknown_original_scale')
    labels=sorted(rows[0])
    if not labels or any(not isinstance(k,str) or not k.strip() for k in labels):raise ValueError('no_rater_ids')
    if any(set(r)!=set(labels) for r in rows):raise ValueError('non_crossed_panel')
    if any(isinstance(r[k],bool) or not isinstance(r[k],(float,int)) for r in rows for k in labels):raise ValueError('invalid_rating')
    m=np.array([[r[k] for k in labels] for r in rows],float)
    if not np.isfinite(m).all() or m.min()<minimum or m.max()>maximum:raise ValueError('rating_outside_source_range')
    return (m-minimum)*100./(maximum-minimum)
def fit_ridge(x,y,speakers):
    x=np.asarray(x,float);y=np.asarray(y,float);speakers=np.asarray(speakers)
    if x.ndim!=2 or len(x)<2 or len(x)!=len(y) or y.ndim!=1 or speakers.shape!=y.shape:raise ValueError('invalid_observation_shapes')
    if (np.isinf(x).any() or np.isnan(x).all(axis=1).any() or not np.isfinite(y).all() or np.min(y)<0 or np.max(y)>100):raise ValueError('invalid_observations')
    counts=Counter(speakers)
    # Each speaker contributes one unit of weight. Missing *descriptors* use train-only centres.
    w=np.array([1/counts[k] for k in speakers])
    observed=np.isfinite(x)
    denom=w@observed
    mu=(w@np.nan_to_num(x))/np.where(denom>0,denom,1)
    centered=np.where(observed,x-mu,0.)
    sd=np.sqrt((w@(centered**2))/np.where(denom>0,denom,1))
    sd[sd<1e-7]=1.
    z=centered/sd
    target=float(np.average(y,weights=w))
    zz=z.T@(w[:,None]*z)+np.eye(x.shape[1])
    beta=np.linalg.solve(zz,z.T@(w*(y-target)))
    return dict(center=mu.tolist(),scale=sd.tolist(),intercept=target,coef=beta.tolist(),penalty=1.,
            train_speakers=len(counts),train_items=len(y),missing_by_column=(~observed).sum(0).tolist())
def predict(m,x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=len(m['coef']) or np.isinf(x).any() or np.isnan(x).all(1).any():raise ValueError('invalid_prediction_input')
    z=np.where(np.isnan(x),0.,(x-m['center'])/m['scale'])
    return np.clip(m['intercept']+z@np.asarray(m['coef']),0,100)
def assess(y,p,sp,ages,train_mean):
    y,p,sp,ages=np.asarray(y,float),np.asarray(p,float),np.asarray(sp),np.asarray(ages)
    if not ages.shape==y.shape or not set(ages)<=set(('adult','minor','unknown')):raise ValueError('invalid_age_metadata')
    r=metrics(y,p,sp,train_mean)
    all_predictions=r if r['n']==r['all'] else None
    ages_table={}
    for level in ('minor','adult','unknown'):
        active=ages==level
        ages_table[level]=metrics(y[active],p[active],sp[active],train_mean) if active.any() else None
    return dict(all_predictions=all_predictions,available=r,age=ages_table,
        full_performance_pass=bool(all_predictions is not None and all_predictions.get('performance_pass',False)))
def repeat_stats(actual,predicted,speakers,pairs):
    y=np.asarray(actual,float);p=np.asarray(predicted,float);sp=np.asarray(speakers)
    if not pairs:return dict(all=0,returned=0,pass_stability=None,delta_MAE=None,pass_change=None)
    if len(set(tuple(pair) for pair in pairs))!=len(pairs):raise ValueError('duplicate_pairs')
    ix=np.asarray(pairs)
    if ix.ndim!=2 or ix.shape[1]!=2 or ix.dtype.kind not in 'iu' or ix.min()<0 or ix.max()>=len(y):raise ValueError('invalid_pair_indices')
    a,b=ix.T
    if (a==b).any() or (sp[a]!=sp[b]).any():raise ValueError('invalid_repeat_identity')
    truth=y[b]-y[a];guess=p[b]-p[a];ok=np.isfinite(guess);big=abs(truth)>=10;big_ok=big&ok
    n=int(ok.sum());people=len(np.unique(sp[a][ok]));eligible=int(big.sum());nlarge=int(big_ok.sum())
    med=float(np.median(abs(guess[ok]))) if n else None
    tail=float(np.percentile(abs(guess[ok]),95)) if n else None
    drift=float(guess[ok].mean()) if n else None
    mae=float(abs(guess[ok]-truth[ok]).mean()) if n else None
    agreement=float(np.mean(np.sign(guess[big_ok])==np.sign(truth[big_ok]))) if nlarge else None
    return dict(all=len(pairs),returned=n,coverage=n/len(pairs),speakers=people,all_speakers=len(np.unique(sp[a])),
        abs_median=med,abs_p95=tail,drift=drift,optimization_target=tail<=8 if n else None,
        pass_stability=bool(n>=24 and people>=12 and n/len(pairs)>=.9 and med<=3 and tail<=12 and abs(drift)<=2),
        delta_MAE=mae,direction_large=dict(all=eligible,returned=nlarge,agreement=agreement),
        pass_change=bool(mae<=5 and agreement>=.8) if nlarge else None)

