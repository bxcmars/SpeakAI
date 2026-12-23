from measure9 import *
from types15 import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from arctic_ph15 import targets,report
def fit(x,y,tr):
    known=(y>=0)&tr
    center=x[known].mean(0)
    scale=x[known].std(0).clip(.0001)
    u=((x-center)/scale).clip(-6,6)
    offsets=[];weights=[]
    for k in [1,2]:
        ok=known&(y!=2) if k==1 else known
        model=LogisticRegression(C=.012,max_iter=750,tol=1.e-7)
        model.fit(u[ok],(y[ok]==k).astype(int))
        offsets.append(model.intercept_[0]);weights.append(model.coef_[0])
    return dict(center=center,scale=scale,weights=np.stack(weights,1),offset=np.array(offsets))
def check(y,q,name):
    d=dict(phone=report(y,q[:,:,1]+q[:,:,2]),sub=report(np.where(y==2,-1,y),q[:,:,1]),
        delC=report(np.where(y==1,-1,y),q[:,:,2]),delAll=report(np.where(y==1,0,y),q[:,:,2]))
    print(name,*[(k,round(v['ap'],3),v['hits'],v['count']) for k,v in d.items()],flush=True)
    return d
def run():
    z=np.load(B/'epa.npz')
    x=make_inputs(z);n=z['n'];labels=z['labels']
    report_out={}
    for key,group in [('speaker',z['speaker']),('prompt',np.array([v.split('_')[-1] for v in z['ids']]))]:
        sp=np.repeat(group,n)
        q=np.full((len(x),3),np.nan)
        for tr,te in GroupKFold(5).split(x,labels,sp):
            assert not set(sp[te])&set(sp[tr])
            spec=fit(x,labels,np.isin(np.arange(len(x)),tr))
            q[te]=predict(x[te],spec)
        assert np.isfinite(q).all() and np.allclose(q.sum(1),1.)
        report_out[key]=check(labels[None,:],q[None,:,:],key)
        np.savez(B/f'word_type_oof_{key}.npz',p=q,y=labels)
    spec=fit(x,labels,labels>=0)
    np.savez(B/'phone_types15.npz',**spec)
    print('locked',sha(B/'phone_types15.npz'),flush=True)
    a=np.load(B/'arc.npz')
    z=predict(make_inputs(a),spec)
    _,_,gold=targets()
    valid=np.arange(gold.shape[1])[None,:]<a['n'][:,None]
    u=np.zeros((*valid.shape,3));u[valid]=z
    report_out['arc']=check(gold,u,'arc')
    np.savez(B/'phone_types15_arc.npz',p=u,ids=a['ids'])
    (B/'phone_types15.json').write_text(json.dumps(report_out,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run()
