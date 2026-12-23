"""Review held-out folds from the official training set, without any test rows."""
from select3 import *
from diag_tail import tail
from validation import metrics
def pack_branch(name,train=True,idx=None):
    prefix='oof' if train else 'test'
    folder=OUT/({'robust':'alt_cv_robust','large':'alt_cv_large','tail':'tailfolds','base':'grainfolds'}.get(name,name))
    z=np.load(OUT/('targets_train.npz' if train else 'targets_test.npz'))
    outputs={}
    for j in idx if idx is not None else range(6 if name=='tail' else 4):
        f=folder/f'{prefix}{j}.npz'
        if not f.exists():continue
        row=dict(np.load(f))
        assert np.array_equal(z['ids'],row['ids'])
        if train:assert np.array_equal(np.load(OUT/'cleanfolds/oof0.npz')['fold'],row['fold'])
        outputs[j]=row
    return outputs
def audit(q,idx,w,h,known):
    z=np.load(OUT/'targets_train.npz')
    n=z['nw']
    ok=np.arange(20)[None,:]<n[:,None]
    o=[q[j] for j in idx]
    ph=np.arange(o[0]['phones'].shape[1])[None,:]<z['n'][:,None]
    d={k:np.stack([g[k][ph if k=='phones' else ok] for g in o]) for k in ['word','ordinal','phones']}
    return word_audit(list(range(len(o))),d,w,h,known)
def execute():
    o,g,w,n,h,known=stacks()
    ref=np.load(OUT/'oof3.npz')
    coverage,y,sp=ref['coverage'],ref['y'],ref['sp']
    curr=np.concatenate([o[[0,2]],g['pred'][[0,2]]]).mean(0)
    entries=[]
    def assess(name,p,other):
        a=compose(p,coverage)
        objective,slope,intercept,result=pick(y,sp,a)
        b=np.clip(a*slope+intercept,0,100)
        measure=tail(y,b,sp)
        before=tail(y,a,sp)
        if name=='V4':assert np.allclose(b,ref['p'],atol=.01)
        entries.append(dict(name=name,objective=objective,slope=slope,intercept=intercept,**result,**measure,raw=before,**other))
        print(name,*(round(x,3) for x in [objective,result['MAE'],result['PCC'],result['worst'],measure['over40'],before['over40']]),other.get('wordAP',''),flush=True)
    print('candidate   obj MAE r worst positive40 raw40 wordAP')
    assess('V4',curr,word_audit([0,2],g,w,h,known))
    for key in ['robust','large','tail']:
        branch=pack_branch(key)
        blocks=[(str(j),[j]) for j in branch]
        blocks+=[('dual',[0,1]),('zip',[2,3]),('conv',[0,2]),('all',[0,1,2,3])]
        if key=='tail':blocks+=[('strong',[1,3]),('att',[4,5])]
        for label,idx in blocks:
            if not all(i in branch for i in idx):continue
            val=np.stack([branch[i]['pred'] for i in idx]).mean(0)
            other=audit(branch,idx,w,h,known)
            assess(key+'_'+label,val,other)
            if len(idx)>1:assess(key+'_'+label+'_V4',.5*curr+.5*val,other)
    (OUT/'alt_selection.json').write_text(json.dumps(entries,indent=2,allow_nan=False,default=float),'utf8')
if __name__=='__main__':execute()
