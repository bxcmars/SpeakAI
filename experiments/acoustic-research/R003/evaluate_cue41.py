"""One fixed experiment on previously reviewed article assemblies. Stop if predefined utility is absent."""
from tracks41 import D,HERE,A,TARGET,digest,read
from cue41 import features,candidates,select
from scope41 import ensure
from wordcheck41 import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import json,numpy as np
PLAN='8c14399675f9cfee372f0c951c318aff64dc234481f54f333b0b7157217e6a00'
def extract_articles():
    samples=[e for e in read(D/'edited.json') if e['kind']=='intact']
    result={}
    for e in samples:
        key=e['key']
        r=read((D/'final40' if e['group']=='holdout' else A/'development')/(key+'.json'))
        ensure(r['code']==read(D/'protocol40.json')['config']['versions'] and r['wave_sha256']==e['sha'],'changed_version')
        with np.load(TARGET/(key+'.npz')) as z:
            ensure(z['wave'].item()==e['sha'],'wave_mismatch')
            row=candidates(r,z['logits'])
        result[e['speaker']]=dict(candidates=row,group=e['group'],measured=r['overview']['acoustic_words'],sha=e['sha'])
    return result
def fit(x,y,sp):
    ensure(len(x)==len(y)==len(sp) and x.ndim==2 and np.isfinite(x).all(),'shape')
    weights=1./np.asarray([sum(sp==z) for z in sp])
    weights/=weights.mean()
    obj=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000,solver='lbfgs',random_state=41))
    obj.fit(x,y,logisticregression__sample_weight=weights)
    return obj
def matrix(samples,observations,group):
    labels={(w['speaker'],w['i']):int(w['sd']>0) for w in observations}
    entries=[];x=[];y=[]
    for sp,v in samples.items():
        if v['group']!=group:continue
        for item in v['candidates']:
            k=(sp,item['i'])
            entries.append(k);x.append(features(item));y.append(labels.get(k,-1))
    return entries,np.asarray(x,float),np.asarray(y,int),np.array([k[0] for k in entries])
def learn(samples,obs):
    entries,x,y,sp=matrix(samples,obs,'train')
    pred=np.full(len(y),np.nan)
    for speaker in sorted(set(sp)):
        m=(sp!=speaker)&(y>=0);te=sp==speaker
        clf=fit(x[m],y[m],sp[m])
        pred[te]=clf.predict_proba(x[te])[:,1]
    cut=float(np.percentile(pred,85));clf=fit(x[y>=0],y[y>=0],sp[y>=0])
    return clf,cut,dict(zip(entries,pred))
def report(samples,obs,probs,group,cut):
    decisions=set();kept=set();people={};clips={}
    for sp,case in samples.items():
        if case['group']!=group:continue
        c=case['candidates'];pr=[probs[sp,v['i']] for v in c]
        pick=select(c,pr,cut,case['measured'])
        kept.update((sp,v['i']) for v in c)
        for v in c:
            if v['i'] in pick:
                decisions.add((sp,v['i']))
                clips[sp,v['i']]=v
    rows=[w|dict(extra=(w['speaker'],w['i']) in decisions) for w in obs]
    ensure(not any(w['review'] and w['extra'] for w in rows),'double_hint')
    out={}
    for key,fn in [('original',lambda w:w['review']),('extra',lambda w:w['extra']),('combined',lambda w:w['extra'] or w['review'])]:
        r=stats(rows,fn);r['multi_recall']=r['multiple']/sum(w['sd']>=2 for w in rows)
        r['speakers']=len({w['speaker'] for w in rows if fn(w)})
        r['hit_clip_any']=sum(fn(w) and w['captured']>0 for w in rows)/r['marked'] if r['marked'] else None
        out[key]=r
    denom=sum(e['measured'] for e in samples.values() if e['group']==group)
    for sp in sorted({v['speaker'] for v in rows}):
        z=[w for w in rows if w['speaker']==sp];tr=[w for w in z if w['review'] or w['extra']]
        people[sp]=dict(n=len(z),all_marked=sum(v['sd']>0 for v in z),hints=len(tr),hits=sum(v['sd']>0 for v in tr))
    t=out['combined'];h=out['extra'];prec=t['frequency']
    out.update(people=people,total=len(rows),measured=denom,measurements=len(kept),extra_decisions=len(decisions),
       unavailable_ground_truth=len(decisions)-h['words'],minimum_utility=bool(t['recall']>=.2 and prec>=.7 and t['multi_recall']>=.35 and
            h['hit_clip_any'] is not None and h['hit_clip_any']>=.95 and not len(decisions)-h['words']))
    print(group,cut,[(k,v['words'],v['marked'],round(v['frequency'],4),round(v['recall'],4),round(v['multi_recall'],4),v['hit_clip_any']) for k,v in list(out.items())[:3]],out['minimum_utility'],flush=True)
    return out,[dict(speaker=k[0],i=k[1],anchor=x['anchor'],window=x['window'],phone=x['phone'],competing=x['acoustic_rival']) for k,x in clips.items()]
def main():
    ensure(digest(HERE/'整篇补漏方案-20261221.md')==PLAN,'missing_precommitment')
    samples=extract_articles()
    obs=read(A/'word_observations.json')
    sources=[{w['source'].split('_',1)[1] for w in v} for v in obs.values()]
    ensure(len(sources)==2 and not sources[0]&sources[1],'shared_prompt')
    ensure(not {w['speaker'] for w in obs['train']}&{w['speaker'] for w in obs['holdout']},'shared_speaker')
    mdl,cut,oof=learn(samples,obs['train'])
    dev,a=report(samples,obs['train'],oof,'train',cut)
    entries,x,y,sp=matrix(samples,[],'holdout')
    pred=mdl.predict_proba(x)[:,1]
    res,b=report(samples,obs['holdout'],dict(zip(entries,pred)),'holdout',cut)
    keep=bool(dev['minimum_utility'] and res['minimum_utility'])
    data=dict(analysis='article_phonetic_review_only',original_release_unmodified=True,official_grade=None,
        independent=False,plan=PLAN,training_digest=digest(A/'word_observations.json'),dev_oof=dev,holdout=res,continue_research=keep,
        cut=cut,source={k:digest(HERE/k) for k in ('cue41.py','evaluate_cue41.py','tracks41.py','wordcheck41.py')})
    if keep:
        data.update(artifact=dict(center=mdl[0].mean_.tolist(),scale=mdl[0].scale_.tolist(),
                coeff=mdl[1].coef_[0].tolist(),intercept=float(mdl[1].intercept_[0])),extra_replay=dict(oof=a,holdout=b))
    (A/'cue_results.json').write_text(json.dumps(data,indent=1,allow_nan=False),'utf8')
    print('keep investigating',keep,flush=True)
if __name__=='__main__':main()
