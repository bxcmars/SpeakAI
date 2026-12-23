"""Paired behavior, negative controls and device comparisons. No article human scores or release decisions."""
from capture44 import sources,read,STORE,HERE,D,digest,dump,np,ensure
from report44 import config,code,FROZEN
from article44 import estimate
from gap44 import budget
from collections import Counter,defaultdict
from pathlib import Path
def lookup(key,src,row,dev):
    idx=read(STORE/'index'/dev/(key+'.json'))
    ensure(idx['source']==digest(src) and idx['device']==row['device']==dev and idx['delta']<=.01001,'index_mismatch')
    values={k:read(STORE/'fragments'/dev/(h+'.json')) for k,h in idx['measurements'].items()}
    ensure(all(q['hash']==idx['measurements'][k] for k,q in values.items()),'inconsistent_local_inputs')
    return values,idx
def stats(a):
    x=np.asarray(list(a),float)
    if not len(x):return dict(n=0)
    ensure(np.isfinite(x).all(),'non_finite_summary')
    names=['min','p05','median','p95','max']
    return dict(n=len(x),mean=float(x.mean()),**dict(zip(names,np.percentile(x,[0,5,50,95,100]).tolist())))
def compact(z):
    return dict(estimate=z['experimental_estimate'],details=z['dimensions'],scope=z['scope'],warnings=z['warnings'],
        extra=z['time']['excess_s'],retry=z['time']['retried_s'],flow=z['time']['factor'],omissions=z['omissions'],
        events=len(z['time']['retries']),segments=len(z['segments']))
def negative(r,counts):
    groups=[[u['index']] for u in r['sentences']]+[[u['index'] for u in r['sentences'] if u['paragraph']==p['index']]
         for p in r['document']['paragraphs'] if p['sentence_count']>1]
    for ix in groups:
        v=budget(r,ix);n=v['frame_upper_bound']
        counts.update(total=1,anchors=int(n is not None),insufficient_frames=int(n is not None and n<v['expected_phones']),
           sparse_ratio=int(v['hits']*7<v['expected_phones']),flagged=int(v['supports_gap']))
def compare(tests):
    x=defaultdict(list);details={}
    for k,z in tests.items():
        sp,kind=k.split('_',1)
        if kind=='intact':continue
        a=tests[sp+'_intact'];delta=None if z['estimate'] is None or a['estimate'] is None else round(z['estimate']-a['estimate'],5)
        details[k]=dict(delta=delta,change_flow=z['flow']-a['flow'],change_completion=z['details']['completion']-a['details']['completion'])
        x[kind].append(details[k])
    by_kind={}
    for kind,v in x.items():
        delta=[w['delta'] for w in v if w['delta'] is not None]
        by_kind[kind]=dict(pairs=len(v),returned=len(delta),decreased=sum(f<0 for f in delta),increased=sum(f>0 for f in delta),
            equal=sum(f==0 for f in delta),magnitude=stats(delta),smaller_flow=sum(w['change_flow']<0 for w in v),
            smaller_completion=sum(w['change_completion']<0 for w in v))
    return dict(by_kind=by_kind,rows=details,paired=len(details),lower=sum(e['decreased'] for e in by_kind.values()))
def group_runs(group,dev,cfg):
    before={};after={};unresolved={};controls=Counter();measured=0;delta=[];all_hashes=set()
    for key,wav,src,row in sources(group,dev):
        ensure(row['wave_sha256']==digest(wav),'different_input')
        inp,idx=lookup(key,src,row,dev)
        measured+=len(inp);all_hashes.update(idx['measurements'].values());delta.append(idx['delta'])
        if group=='contrast':
            base=estimate(row,inp,cfg,time_check=False)
            before[key]=compact(base)
        z=estimate(row,inp,cfg)
        ensure(z['whole_score'] is z['official_score'] is None and not z['whole_score_enabled'],'promoted')
        after[key]=compact(z)
        m=z['scope']
        ensure(m['modeled']+m['unknown']+m['missing']==m['reference'],'missing_denominator')
        if group=='natural_all' or key.endswith('intact'):negative(row,controls)
        if any(e['temporal_support'] for e in z['omissions']):unresolved[key]=z['omissions']
    returned={k:v for k,v in after.items() if v['estimate'] is not None}
    result=dict(denominator=len(after),returned=len(returned),withheld={k:v['warnings'] for k,v in after.items() if v['estimate'] is None},
        negative_controls=dict(controls),fragments=measured,unique=len(all_hashes),max_short_delta=max(delta),additional_time_check=unresolved,
        estimate_distribution=stats(v['estimate'] for v in returned.values()),warnings=dict(Counter(e for v in after.values() for e in v['warnings'])),
        unmeasured_spread=stats(v['details']['unknown_scenarios'][1]-v['details']['unknown_scenarios'][0] for v in returned.values()),
        words={k:sum(v['scope'][k] for v in after.values()) for k in ['reference','modeled','localized','internal_alignment_gaps','unknown','missing']},
        fully_measured=sum(v['scope']['unknown']==0 for v in returned.values()),rows=after)
    if group=='contrast':
        result.update(before=compare(before),after=compare(after),initial=before)
        ensure(len(after)==96 and result['after']['paired']==84 and len(unresolved)==2,'control_denominators')
    return result
def run():
    cfg=config();out=dict(version='R003.44',config=FROZEN,code=code(),article_labels=0,independent=False,official_score=None,
        whole_score_enabled=False,scope='diagnostic_only_reused_controls',reference_texts_natural=1,repeated_and_edited_long_inputs=True)
    for name in ['dev','contrast','natural_all','long','long_cpu']:
        z=group_runs('long' if name=='long_cpu' else name,'cpu' if name=='long_cpu' else 'cuda',cfg)
        out[name]=z
        print(name,z['returned'],z['denominator'],z['fragments'],z['max_short_delta'],z['negative_controls'],flush=True)
    pairs={}
    a=out['long']['rows'];b=out['long_cpu']['rows']
    for name in a:
        l,r=a[name],b[name]
        ensure(l['scope']==r['scope'] and l['warnings']==r['warnings'],'device_scope')
        same=[e['counted'] for e in l['omissions']]==[e['counted'] for e in r['omissions']]
        ensure(same and l['estimate'] is not None and r['estimate'] is not None,'device_decisions')
        delta=abs(l['details']['estimate']-r['details']['estimate'])
        pairs[name]=dict(cuda=l['details']['estimate'],cpu=r['details']['estimate'],absolute_difference=round(delta,6),
              omission_decisions_agree=same,same_coverage=True)
    out['device_pairs']=pairs
    ensure(max(t['absolute_difference'] for t in pairs.values())<=.5,'device_drift')
    ensure(not any(out[name]['negative_controls']['flagged'] for name in ['dev','contrast','long']),'known_reading_penalized')
    ensure(out['natural_all']['denominator']==262 and out['contrast']['denominator']==96,'denominator')
    initial=STORE/'paired_audit.json'
    if initial.exists():
        original=read(initial)
        ensure({k:v for k,v in original.items() if k!='code'}=={k:v for k,v in out.items() if k!='code'},'preflight_numbers_changed')
        ensure({k for k in out['code'] if original['code'][k]!=out['code'][k]}<={'article44.py'},'different_preflight')
    dump(STORE/'paired_final.json',out)
    print(out['natural_all']['words'],out['natural_all']['warnings'],out['natural_all']['fully_measured'])
    print('paired',out['contrast']['before']['lower'],out['contrast']['after']['lower'])
    print(pairs)
if __name__=='__main__':run()
