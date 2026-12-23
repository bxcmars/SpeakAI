"""Report both reconstructions and failures. These short utterances have already been used for development decisions."""
from fit44 import *
from validation import metrics
from threshold42 import get_data
from bridge44 import protected,aggregate
def verify_batch(x,cfg,limited):
    word=phone=0
    error=[]
    for i,(a,b) in enumerate(zip(x['nw'],x['n'])):
        q=dict(word=x['word'][word:word+a],ordinal=x['ordinal'][word:word+a],wi=x['wi'][phone:phone+b],
          phones=x['phones'][phone:phone+b],pred=x['pred'][i],short=x['short'][i],completion=x['completion'][i],cap=x['cap'][i])
        if 3<=a<=10:
            pred=aggregate([protected(q,cfg)],0,0,1)['estimate']
            error.append(abs(pred-limited[i]))
        word+=a;phone+=b
    ensure(max(error)<.000006,'batch_scalar_inconsistent')
    return len(error),float(max(error))
def check():
    cfg=read(CONFIG)
    ensure(digest(CONFIG)=='f32803ad74dfa2eea6d97b640c8388a75947e33cd1287a8e112abe96c9a6841c','changed_bridge')
    train,test,archive,info=get_data()
    x=load_inputs('test');_,v=predict(x,cfg)
    y=test['means'];sp=test['sp'];prior=cfg['train']['prior']
    ensure(np.array_equal(test['ids'],x['ids']) and np.allclose(y,x['target'][:,0],rtol=0,atol=1.e-6) and
           np.allclose(train['means'].mean(),prior,rtol=0,atol=1.e-6),'mixed_recordings')
    present=np.isfinite(test['prediction']);all_=np.ones(len(y),bool)
    low=y<40
    correct=np.minimum(x['short'],v['estimate'])
    out=(x['nw']<3)|(x['nw']>10)
    ensure(sum(out)==10 and not present[out].any(),'outside_short_reference')
    n_scalar,check_delta=verify_batch(x,cfg,correct)
    pred=np.load(HERE/'selected9.npz',allow_pickle=False)
    bad=np.add.reduceat(((x['wf']<4).sum(1)>=3).astype(int),x['nw'].cumsum()-x['nw'])
    ensure(sum((bad==2)&low)==21 and sum((pred['vad']>=.24)&low)==68 and sum(present&low)==53,'wrong_groups')
    group={'all':all_,'under18':test['ages']<18,'normal_voice':pred['vad']>=.24,'two_serious':bad==2,'at_least_three':bad>=3}
    results={}
    for label,p in [('original_short',x['short']),('unlimited',v['estimate']),('limited',correct)]:
        results[label]={}
        for label2,mask in [('all',all_),('original_return_mask',present)]:
            result={}
            for name,h in group.items():
                f=np.where(mask,p,np.nan)
                result[name]=metrics(y[h],f[h],sp[h],prior)
            results[label][label2]=result
            t=result['all']
            print(label,label2,*(round(float(a),5) for a in [t['MAE'],t['worst'],t['PCC'],t['improvement'],t['under40']['positive_mean'],t['bins']['40']['MAE']]))
    raw=np.vstack([np.load(HERE/('targets_'+name+'.npz'))['raters'] for name in ('train','test')])
    total,acc,f,p,c=raw.transpose(1,0,2)
    diff=abs(total-physical(acc,c,f,p))
    ensure(diff.max()<.040001 and diff.size==25000,'rule_mismatch')
    z=dict(version='R003.44',scope='reused_single_short_segment_transfer_check_only',whole_expert_ratings=0,independent=False,
        note='Reused historical return mask only. No change to the short predictions that users would receive.',
        bridge_sha=digest(CONFIG),source=info,holdout_inputs=x['hashes'],reproduced_total_count=diff.size,rounding_max=float(diff.max()),
        rounding_mean=float(diff.mean()),limit_reduces=int(sum(v['estimate']>x['short'])),max_batch_scalar_delta=check_delta,scalar_count=n_scalar,original_short_out_of_range=int(sum(out)),
        original_release_mask=int(sum(present)),results=results,whole_score_enabled=False,official_score=None)
    dump(STORE/'short_transfer_audit.json',z)
    return z
if __name__=='__main__':check()
