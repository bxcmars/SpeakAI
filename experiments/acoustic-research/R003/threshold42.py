"""Read only historical R003.9 receipts. No model runs, no deployment and no independent article acceptance."""
from frames import OUT,DATA,MAN,sha,np,json
from validation import metrics,icc_stats
from collections import Counter
from pathlib import Path
from scope41 import ensure
from decimal import Decimal
D=OUT/'passage34'
BASE=DATA/'speechocean762-release/speechocean762'
WEIGHTS='2210b0ca9bb533bd8782f5710c0da05fd8703ab52fea3a2d1776c7e5f0b2efbf'
def load(f):return json.loads(f.read_text('utf-8-sig'))
def mapping(path):
    d=[line.split() for line in path.read_text('utf8').splitlines() if line.strip()]
    ensure(len(d)==len(dict(d)),'duplicate_keys')
    return dict(d)
def get_data():
    detail=BASE/'resource/scores-detail.json'
    raw=load(detail);source=load(MAN)['recordings']
    samples={r['id']:r for r in source}
    ensure(set(raw)==set(samples) and len(source)==len(raw)==5000,'different_sources')
    results=OUT/'release_runtime9_test_cuda.jsonl';archive=load(OUT/'decision33.json')
    ensure(sha(results)==archive['actual_r9']['receipts'],'different_historical_predictions')
    actual=[json.loads(line) for line in results.read_text('utf-8-sig').splitlines() if line.strip()]
    p={e['id']:e for e in actual}
    ensure(len(actual)==len(p)==2500,'dropped_predictions')
    parts={}
    for name in ('train','test'):
        speakers=mapping(BASE/name/'utt2spk')
        ages=mapping(BASE/name/'spk2age')
        ensure(len(speakers)==2500 and len(set(speakers.values()))==125,'inconsistent_split')
        if name=='test':ensure(set(speakers)==set(p),'wrong_predictions')
        ids=sorted(speakers);ratings=[];sp=[];age=[];pred=[];why=[]
        reference=dict(line.split(None,1) for line in (BASE/name/'text').read_text('utf8').splitlines())
        ensure(set(reference)==set(ids),'source_text_ids')
        import re
        def words(text):return re.findall("[A-Z]+(?:'[A-Z]+)*|[0-9]+",text.upper().replace("’","'"))
        for k in ids:
            rec=samples[k];q=raw[k]
            ensure(rec['split']==('train' if name=='train' else 'holdout') and rec['speaker']==speakers[k] and rec['reference']==reference[k] and words(reference[k])==words(q['text']),'mismatch_in_manifest')
            row=[float(Decimal(str(v))*10) for v in q['total']]
            ensure(len(row)==5 and np.allclose(row,[v['overall'] for v in rec['ratings']],rtol=0,atol=1e-6),'source_grade_mismatch')
            ratings.append(row);sp.append(speakers[k]);age.append(int(ages[speakers[k]]))
            if name=='test':
                v=p[k]
                ensure(v['scope']=='single_sentence' and v['deployment']==WEIGHTS and v['model']=='speakai-en-R003.9'
                    and v['official_score'] is None,'version_or_scope')
                ensure(sha(DATA/rec['wav'])==v['wave_sha256'],'different_audio')
                ensure((v['state']=='withheld')==(v['research_score'] is None),'invalid_state')
                pred.append(v['research_score']);why.append(v['reason'])
        parts[name]=dict(ids=ids,sp=np.array(sp),ages=np.array(age),grades=np.asarray(ratings),
             means=np.round(np.mean(ratings,axis=1),8),prediction=np.array(pred,dtype=float),why=why)
    train=parts['train'];test=parts['test']
    ensure(not set(train['sp'])&set(test['sp']) and not set(train['ids'])&set(test['ids']),'speaker_leak')
    return train,test,archive,dict(source=sha(detail),manifest=sha(MAN),actual_receipts=sha(results),deployment=WEIGHTS)
def intervals(y,p,sp,prior):
    groups=[np.flatnonzero((sp==s)&np.isfinite(p)) for s in sorted(set(sp))]
    def stat(ix):
        a=y[ix];b=p[ix]
        return [abs(a-b).mean(),abs(a-prior).mean(),a.mean(),b.mean(),(a*b).mean(),(a*a).mean(),(b*b).mean(),
              np.maximum(b[a<40]-a[a<40],0.).sum(),(a<40).sum()]
    stats=np.array([stat(ix) for ix in groups])
    inds=np.random.default_rng(211242).integers(len(groups),size=(5000,len(groups)))
    a,b,x,z,xz,xx,zz,high,n=stats[inds].mean(1).T
    corr=(xz-x*z)/np.sqrt((xx-x*x)*(zz-z*z))
    return {name:np.percentile(v,[2.5,97.5]).tolist() for name,v in [('mae',a),('improvement',1-a/b),('pearson',corr),('under40_positive',high[n>0]/n[n>0])]}
def short_check():
    train,test,archive,digests=get_data()
    y=test['means'];sp=test['sp'];p=test['prediction'];prior=float(train['means'].mean())
    ensure(abs(prior-archive['fixed_train_mean'])<1e-7,'wrong_prior')
    low=y<40;aged=test['ages']<18;all_rows=np.ones(len(p),bool)
    groups={}
    for k,mask in [('all_rows',all_rows),('under18',aged),('adult_all',~aged)]:
        z=metrics(y[mask],p[mask],sp[mask],prior)
        for key in ('MAE','worst','PCC','improvement','n','all','coverage'):
            ensure(abs(z[key]-archive['actual_r9']['strata'][k][key])<1e-7,'changed_'+key)
        z['reasons']=dict(Counter(test['why'][i] for i in np.flatnonzero(mask&~np.isfinite(p))))
        z['low_reasons']=dict(Counter(test['why'][i] for i in np.flatnonzero(mask&low&~np.isfinite(p))))
        groups[k]=z
    original=archive['models']['e1_e2']
    rel=icc_stats(test['grades'],verified_design=False)
    prev=load(OUT/'rating_check.json')['test']
    ensure(abs(rel['ICC_Ak']-prev['ICC_Ak'])<1e-8 and min(rel['permutation_bounds'])>.8,'different_panel')
    stability=load(OUT/'runtime9_stability.json')
    batches={}
    for dev in ('cpu','cuda'):
        s=load(OUT/f'runtime9_mixed_{dev}.json')
        ensure(s['deployment']==WEIGHTS,'wrong_batch_model')
        batches[dev]=dict(max_difference=max(r['max'] for r in s['runs'].values()),passed=s['pass_all'],sizes=list(s['runs'].keys()))
    repeats={}
    for name in ('learners','fresh'):
        raw=load(OUT/f'challenge18_{name}_cuda.json')
        z={k:raw[k] for k in ('speakers_valid','valid_pairs','all_pairs','coverage','absolute_median','absolute_p95','absolute_p95_95CI','signed_mean')}
        z.update(point_thresholds_met=bool(z['speakers_valid']>=12 and z['valid_pairs']>=24 and z['coverage']>=.90 and z['absolute_median']<=3
                and z['absolute_p95']<=12 and abs(z['signed_mean'])<=2),goal8=bool(z['absolute_p95']<=8),scope='matching_phrase_in_different_recordings')
        repeats[name]=z
    return dict(release='R003.9',metrics_basis='historical_not_independent',source=digests,
        fixed_mean=prior,under40_train=int(sum(train['means']<40)),under40_training_minors=int(sum((train['means']<40)&(train['ages']<18))),
        actual=groups,interval_speaker_resampling=intervals(y,p,sp,prior),five_predictive_metrics_on_returned=groups['all_rows']['checks'],
        archived_before_refusal=original['archived'],low_disclosure=original['groups']['all'],conditional_ICC=rel,
        manual_approval=None,short_independent_result=None,confirmed_change_against_experts=None,stability=stability,batches=batches,repeat_context=repeats,
        operating_decision=dict(separate_whole_passage_acceptance='cancelled_by_user',switch_owner='user',
             auto_switch=False,whole_score_model_trained=False,whole_accuracy_measured=False,whole_total=None,
             formal_all_requirements_confirmed=False))
def main():
    data=short_check()
    s=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)
    dest=OUT/'上线指标-20261221.json'
    dest.write_text(s,'utf8')
    print('training low and minors',data['under40_train'],data['under40_training_minors'])
    print('scope',data['five_predictive_metrics_on_returned'],data['interval_speaker_resampling'])
    print('low non-returns',data['actual']['all_rows']['low_reasons'],'batches',data['batches'])
    print('ICC',data['conditional_ICC']['ICC_Ak'],'manual activation only, no app changes',sha(dest))
if __name__=='__main__':main()
