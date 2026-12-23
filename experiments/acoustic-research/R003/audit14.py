"""Historically exposed data. All low scores stay in the denominator. Only V8 eligibility is replayed here."""
from fit9 import *
from fit14 import combine
from fusion14 import apply
from occupancy import predict
from scipy.special import expit
from probe_report import age_map
from corpus import load_rows
from validation import summarize
from release_report import ci_speaker
from repeat_real import analyze
def evidence(part):
    with np.load(B/(part+'.npz')) as z:
        ids=z['ids']
        original=z['margins'][:,:42]
        n=z['nw']
        if part=='learn':x=z['audio']
        elif part=='test':
            a=np.load(OUT/'presence8_test.npz')
            assert np.array_equal(ids,a['ids'])
            x=a['levelled']
        else:raise ValueError(part)
    with np.load(B/f'optional_{part}.npz') as u:
        assert np.array_equal(u['ids'],ids)
        more=np.c_[original,u['x']]
    baseline=dict(np.load(OUT/'occupancy_frozen.npz'))
    change=dict(np.load(B/'optional_detector.npz'))
    old=predict(baseline,original,n)
    if part=='test':assert np.max(abs(old-np.load(OUT/'occupancy_test.npz')['coverage']))<.0001
    real=expit(((original-baseline['mean'])/baseline['scale']).clip(-10,10)@baseline['coef']+baseline['b'])
    gap=expit(((more-change['means'])/change['sigmas']).clip(-10,10)@change['w']+change['bias'])
    risk=np.maximum(real,(gap-.6)/.4)
    new=100-100*np.add.reduceat(risk,n.cumsum()-n)/n
    cfg=json.loads((OUT/'guard8.json').read_text('utf8'))
    cap=sparse_guard(x,cfg)
    return old,new,cap,x[:,10]
def groups(y,sp,t,baseline,c,corrected,cap,vad,prior):
    minor=age_map()
    m=np.array([minor[k]<18 for k in sp])
    low=y<40
    pos=np.flatnonzero(low)
    records=[json.loads(row) for row in (OUT/'release_runtime8_low_cuda.jsonl').read_text('utf8').splitlines()]
    assert list(t[low])==[r['id'] for r in records]
    ret=np.zeros(len(y),bool)
    ret[low]=[r['research_score']!=None for r in records]
    result={}
    for key,q in [('before',baseline),('after',corrected)]:
        entry={}
        for subset,mk in [('all',np.ones(len(y),bool)),('adult',~m),('minor',m)]:
            u=metrics(y[mk],q[mk],sp[mk],prior)
            u['matched_v8_under40']=summarize(y,np.where(ret,q,np.nan),sp,mk&low)
            entry[subset]=u
        for g,mask in [('ordinary_low',low&(vad>=.24)),('full_low',low&(c>=80)),('low_without_guard',low&(cap>=99.999)),('20to40',low&(y>=20)),('lt20',y<20)]:
            entry[g]=summarize(y,q,sp,mask)
        result[key]=entry
    result['after']['all']['ci']=ci_speaker(y,corrected,sp,prior,reps=3000)
    return result
def learner(data,cover,cap,cfg):
    predictions=adjust(apply(data,cover,cfg),cover,cap)
    lookup=dict(zip(data['ids'],predictions))
    records=[json.loads(u) for u in (OUT/'runtime8_learners_cpu.jsonl').read_text('utf8').splitlines()]
    for r in records:
        if r['research_score'] is not None:r['research_score']=float(lookup[r['key']])
    study=analyze(records)
    assert study['valid_pairs']==68
    return study,predictions
def run(names):
    rows=[r for r in load_rows() if r['part']=='test']
    y,c=np.stack([r['y'] for r in rows])[:,[0,4]].T
    ids=np.array([r['id'] for r in rows])
    sp=np.array([r['speaker'] for r in rows])
    cov,new,cap,vad=evidence('test')
    cov_l,new_l,cap_l,_=evidence('learn')
    for name in names:
        cfg=json.loads((B/(name+'_cal.json')).read_text('utf8'))
        assert cfg['code']==sha(OUT/'fusion14.py')
        for key,v in cfg['source'].items():assert sha(B/key/'oof.npz')==v
        a=combine(cfg['models'],'test');b=combine(cfg['models'],'learn')
        assert np.array_equal(a['ids'],ids)
        d=stats('test',a)
        show(name,d)
        report={'word':d,'status':'development only. Natural repeated phrase evaluation uses a fixed V8 inclusion set. No fresh gate inference.'}
        pred={}
        for key,u,v in [('fixed',cov,cov_l),('optional',new,new_l)]:
            before=apply(a,u,cfg['params']);p=adjust(before,u,cap)
            info=groups(y,sp,ids,before,c,p,cap,vad,cfg['mean'])
            test,learner_pred=learner(b,v,cap_l,cfg['params'])
            report[key]=dict(**info,learner=test)
            pred.update({key:p,key+'_before':before,key+'_learn':learner_pred})
            z=info['after'];q=z['all']
            print(name,key,'MAE, PCC, worst, rel, raw low, low, normal low, V8 returns, mid signed, repeat50,95',*[round(r,4) for r in
                [q['MAE'],q['PCC'],q['worst'],q['improvement'],info['before']['all']['under40']['positive_mean'],q['under40']['positive_mean'],
                 z['ordinary_low']['positive_mean'],q['matched_v8_under40']['positive_mean'],q['bins']['40']['signed_mean'],test['absolute_median'],test['absolute_p95']]],flush=True)
        np.savez(B/f'{name}_pred.npz',**pred,y=y,sp=sp,ids=ids,cap=cap,learner_ids=b['ids'])
        (B/f'{name}_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run(sys.argv[1:])
