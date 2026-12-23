"""Fixed R003.9 grading path. Confidence intervals resample talkers and keep paired outcomes."""
from tail23 import metadata,B,OUT,np,json,sha,summarize,age_map
import sys
from validation import metrics
def report(y,s,p,fixed):
    err=abs(p-y)
    sp=np.unique(s)
    per=np.array([err[s==j].mean() for j in sp])
    m=metrics(y,p,s,fixed)
    return dict(speaker_mean_pearson=m['PCC'],speaker_mean_improvement=m['improvement'],speaker_mean_baseline=m['base_MAE'],
        n=len(p),speakers=len(sp),mae=float(err.mean()),speaker_mean_mae=float(per.mean()),
        worst=float(per.max()),pearson=float(np.corrcoef(y,p)[0,1]),mean_baseline=float(abs(fixed-y).mean()),
        improvement=float(1-err.mean()/abs(fixed-y).mean()))
def difference_ci(d,s):
    who=np.unique(s)
    vals=np.array([[d[s==j].sum(),(s==j).sum()] for j in who])
    idx=np.random.default_rng(33108).integers(len(who),size=(8000,len(who)))
    z=vals[idx].sum(1)
    return np.percentile(z[:,0]/z[:,1],[2.5,50,97.5]).tolist()
def oof(name):
    src=np.load(OUT/'targets_train.npz')
    y=src['raters'].mean(2)[:,0]
    source=np.load(B/'e1/oof.npz')
    other=np.load(B/'e2/oof.npz')
    for q in [source,other]:assert np.array_equal(q['ids'],src['ids'])
    p=.5*(source['pred'][:,0]+other['pred'][:,0]) if name in ('e1_e2','w32_origin') else np.load(B/name/'oof.npz')['pred'][:,0]
    if name not in ('e1_e2','w32_origin'):
        z=np.load(B/name/'oof.npz')
        assert np.array_equal(z['ids'],src['ids']) and np.array_equal(z['fold'],source['fold'])
    return dict(n=len(p),mae=float(abs(p-y).mean()),pearson=float(np.corrcoef(p,y)[0,1]),low_count=int(sum(y<40)),low_positive=float((p-y)[y<40].clip(0).mean()))
def run(names):
    book,groups,local=metadata()
    y=book['y'];s=book['sp'];all_rows=np.ones(len(y),bool)
    profiles=age_map()
    minor=np.array([profiles[v]<18 for v in s])
    groups.update(all_rows=all_rows,under18=minor,adult_all=~minor)
    records=[json.loads(r) for r in (OUT/'release_runtime9_test_cuda.jsonl').read_text('utf8').splitlines()]
    assert list(book['ids'])==[r['id'] for r in records]
    ret=np.array([r['research_score'] is not None for r in records])
    assert np.array_equal(ret&(y<40),local)
    reader=np.array([r['research_score'] if r['research_score'] is not None else np.nan for r in records])
    ref=book['p']
    mu=json.loads((OUT/'cal9.json').read_text('utf8'))['train_mean']
    scores={}
    for name in names:
        path=B/(name+'_pred.npz')
        z=np.load(path)
        assert np.array_equal(z['ids'],book['ids']) and np.array_equal(y,z['y'])
        a=z['fixed_before'];p=z['fixed']
        assert np.isfinite(p).all()
        for_return=np.where(ret,p,np.nan)
        item=dict(archived=report(y,s,p,mu),train_oof_raw=oof(name),
            fixed_r9_mask=report(y[ret],s[ret],p[ret],mu),
            paired_mae_delta_95=difference_ci(abs(p-y)-abs(ref-y),s),
            changed_by_speech_guard=int((abs(p-a)>1.e-6).sum()),sha256=sha(path))
        item['groups']={k:dict(pre_guard=summarize(y,a,s,m),post_guard=summarize(y,p,s,m),
            fixed_r9_mask=summarize(y,for_return,s,m),positive_delta_95=difference_ci(((p-y).clip(0)-(ref-y).clip(0))[m],s[m])) for k,m in groups.items()}
        item['fixed_repeat']=json.loads((B/(name+'_audit.json')).read_text('utf8'))['fixed']['learner']
        u=item['archived']
        lo=item['groups']['all']['post_guard']['positive_mean']
        tw=item['groups']['two']['post_guard']['positive_mean']
        p95=item['fixed_repeat']['absolute_p95']
        item['replacement_checks']={'mae':u['mae']<=4.85,'pearson':u['pearson']>=.90,'low':lo<=4.5,'two':tw<=7,'repeat':p95<=8}
        item['at_least_one_hit']=any(item['replacement_checks'].values())
        print(name,'OOF',round(item['train_oof_raw']['mae'],4),'archive MAE/PCC/low/two/repeat',*[round(a,4) for a in [u['mae'],u['pearson'],lo,tw,p95]],'paired delta MAE',np.round(item['paired_mae_delta_95'],4).tolist(),'any',item['at_least_one_hit'])
        scores[name]=item
    report_out=dict(status='Historical development only. Selection cutoffs concern research effort. Fixed R9 and learner masks do not establish candidate return rates.',fixed_train_mean=mu,models=scores,
        actual_r9=dict(summary=report(y[ret],s[ret],reader[ret],mu),groups={k:summarize(y,reader,s,m) for k,m in groups.items()},
            strata={g:metrics(y[m],reader[m],s[m],mu) for g,m in groups.items() if g in ('under18','adult_all','all_rows')},receipts=sha(OUT/'release_runtime9_test_cuda.jsonl')))
    (OUT/'decision33.json').write_text(json.dumps(report_out,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run(['e1_e2','w32_origin','w32_lora','w32_thaw']+sys.argv[1:])
