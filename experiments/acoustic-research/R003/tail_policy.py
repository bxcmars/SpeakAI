"""Training-fold development only. No access to carried test outcomes."""
from alternative_select import pack_branch
from select3 import *
from validation import metrics
def read_oof():
    ref=dict(np.load(OUT/'oof3.npz'))
    f=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    y,sp,cov=ref['y'],ref['sp'],ref['coverage']
    v={}
    v['base']=np.stack([np.load(OUT/f'cleanfolds/oof{i}.npz')['pred'] for i in range(4)])
    for k in ['grain','large','robust','tail']:
        vv=pack_branch('base' if k=='grain' else k)
        v[k]=np.stack([g['pred'] for g in vv.values()])
    return v,y,sp,cov,f
def preview(v):
    choices={}
    v4=np.mean([v[k][[0,2]].mean(0) for k in ['base','grain']],0)
    lg=v['large'].mean(0)
    choices['v4']=v4
    choices['L']=lg
    choices['LV']=(v4+lg)/2
    choices['light']=np.mean([v[k][:2].mean(0) for k in ['base','grain','large']],0)
    choices['dual']=np.mean([v[k][:2].mean(0) for k in ['base','grain']],0)
    choices['LVconv']=np.mean([v[k][[0,2]].mean(0) for k in ['base','grain','large']],0)
    choices['LR']=np.mean([v[k].mean(0) for k in ['large','robust']],0)
    choices['LRV']=np.mean([v[k].mean(0) for k in ['large','robust','grain','base']],0)
    if len(v['tail'])>=4:
        choices['tail']=v['tail'][[1,3]].mean(0)
        choices['LT']=(choices['tail']+lg)/2
        choices['LVT']=(choices['tail']+v4+lg)/3
    return choices
def bend(p,discount,start=46.,end=70.):
    return (p-discount*np.clip((end-p)/(end-start),0,1)).clip(0,100)
def rule(x,c):
    return np.clip(x*c['slope']+c['intercept'],0,100)
def demo():
    v,y,sp,cov,f=read_oof()
    for name,m in preview(v).items():
        raw=compose(m,cov)
        raw=(raw+(y.mean()-raw.mean()))
        print(name,'discount  MAE   PCC  worst  top5  positive40  bias40  mae40-60  bias40-60')
        for s in [0,7,10,12,14,16]:
            r=metrics(y,bend(raw,s),sp,y.mean())
            print(s,*np.round([r[k] for k in ['MAE','PCC','worst','top5']]+[r['under40'][k] for k in ['positive_mean','signed_mean']]+[r['bins']['40'][k] for k in ['MAE','signed_mean']],3))
if __name__=='__main__':demo()

