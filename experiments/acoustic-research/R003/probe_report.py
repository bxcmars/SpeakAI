"""Aggregate paired recordings. No inference-time demographic features."""
from corpus import *
from collections import defaultdict
import sys
def age_map():
    out={}
    for part in ('train','test'):
        a={k:int(v) for k,v in (line.split() for line in (DATA/'speechocean762-release/speechocean762'/part/'spk2age').read_text('utf8').splitlines())}
        assert len(a)==125 and not set(a)&set(out)
        out.update(a)
    return out
def stats(x):
    a=np.asarray(x,dtype=float)
    if not len(a):return {'n':0}
    return dict(n=len(a),median=float(np.median(abs(a))),p95=float(np.quantile(abs(a),.95)),max=float(max(abs(a))),
           signed=float(a.mean()),mae=float(abs(a).mean()),gt8=int(sum(abs(a)>8)))
def lines(f):
    return list(map(json.loads,(OUT/f).read_text('utf8').splitlines()))
def report(runtime,group):
    rows=lines(f'probe_{runtime}_{group}.jsonl')
    assert len(rows)=={'dev':62,'edges':144,'test':48}[group]
    sub={r['id']:r for r in load_rows()}
    age=age_map()
    subset=defaultdict(list)
    cases=defaultdict(list)
    accepted=defaultdict(list)
    reasons=Counter()
    out={}
    events=[]
    effects={}
    if group=='edges':
        original={z['key']:z for z in lines(f'{runtime}_learners_cuda.jsonl')}
        paired=defaultdict(list)
    for item in rows:
        k=item['id'];v=item['variants'];s=item['sp']
        if v['original']['score'] is None:
            reasons[v['original']['reason']]+=1
            continue
        if group=='edges':
            a=original[k]
            if a['research_score'] is not None:
                assert abs(v['original']['score']-a['research_score'])<.0051
                paired[(s,a['statement'])].append(k)
        else:
            r=sub[k]
            minor=age[s]<18
            low=r['y'][0]<40
        for name,j in v.items():
            if name=='original':continue
            base='original' if group=='edges' or name=='neutral' else 'neutral'
            if j['reason']:reasons[j['reason']]+=1
            if j['score'] is None:continue
            delta=j['score']-v[base]['score']
            events.append((k,name,delta))
            cases[name].append(delta)
            if not j['reason'] and not v[base]['reason']:accepted[name].append(delta)
            if group=='edges':
                subset['all'].append(delta)
                subset[name[:-2]].append(delta)
                for t in ['in','out','40','80']:
                    if t in name:subset[t].append(delta)
                effects.setdefault(k,{})[name]=j['score']
            else:
                subset[name+('_minor' if minor else '_adult')].append(delta)
                if low:subset[name+'_low'].append(delta)
    out.update(speakers=len(set(x['sp'] for x in rows)),n=len(rows),reasons=dict(reasons),all={s:stats(v) for s,v in cases.items()},
        both_accepted={s:stats(v) for s,v in accepted.items()},by={s:stats(v) for s,v in subset.items()},
        worst=sorted(events,key=lambda z:-abs(z[2]))[:12])
    if group=='edges':
        diffs=[]
        sens=[]
        for p,keys in paired.items():
            if len(keys)!=2:continue
            u,v=keys
            x,y=original[u]['research_score'],original[v]['research_score']
            du,dv=effects[u],effects[v]
            diffs.append([x-y,np.median([x,*du.values()])-np.median([y,*dv.values()])])
            sens.append(max(max(abs(z-x) for z in du.values()),max(abs(z-y) for z in dv.values())))
        diffs=np.array(diffs)
        out['paired']=dict(n=len(diffs),initial=stats(diffs[:,0]),edge_median=stats(diffs[:,1]),
            peak_sensitivity=stats(sens),correlation_sensitivity_to_observed=float(np.corrcoef(sens,abs(diffs[:,0]))[0,1]))
    print(group,'reasons',reasons)
    for key,val in out['all'].items():print(key,val['n'],*[round(val[t],3) for t in ('median','p95','signed','max')])
    if group=='edges':print(out['paired'])
    dest=OUT/f'probe_{runtime}_{group}.json'
    dest.write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
    return out
if __name__=='__main__':
    for g in sys.argv[2:]:report(sys.argv[1],g)
