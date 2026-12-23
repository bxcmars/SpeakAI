from measure9 import B,OUT,scores_of,np,json,time,sha
from phone_margin import ipa_sets
from sklearn.ensemble import HistGradientBoostingClassifier
def read_evidence():
    with np.load(B/'train.npz') as f:
        ids=f['ids'];nw=f['nw'];n=f['n'];wix=f['wi']+np.repeat(nw.cumsum()-nw,n);tar=f['tar'];a=f['num'];m=f['margins'];z=f['zip'][:,:127].astype('float32')
    s=np.load(B/'evidence22_train.npz')
    assert np.array_equal(s['ids'],ids) and np.array_equal(s['tar'],tar) and s['source']==sha(OUT/'gop22.py')
    assert not m[:,4].any()
    prior=np.zeros((40,127),np.float32)
    for j,t in enumerate(ipa_sets()):prior[j,list(t)]=1.
    ze=(z*prior[tar]).sum(1);zr=(z*(1-prior[tar])).max(1)
    x=np.c_[np.eye(39,dtype='float32')[tar],a[:,:14],ze,zr,ze-zr,m[wix,:16],m[wix,42:53]]
    label=np.load(OUT/'restored_train.npz')
    assert np.array_equal(ids,label['ids'])
    ph=label['ph']
    q=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    models=[]
    for name in ['e1','e2']:
        h=np.load(B/name/'oof.npz')
        assert np.array_equal(ids,h['ids']) and np.array_equal(q,h['fold'])
        word=h['ordinal'][np.arange(20)[None,:]<nw[:,None]][wix]
        raw=h['phones'];phone=raw[np.arange(raw.shape[1])[None,:]<n[:,None]]
        models.append(np.c_[phone[:,:2],word[:,1:3]])
    return x,s['x'],np.mean(models,axis=0),np.repeat(q,n),ph
def run():
    x,h,v,group,ph=read_evidence();m=(ph>=0).all(1)
    truth=(ph==0).sum(1)>=3
    budget=round(.06*m.sum())
    info={};results={}
    def record(key,x):
        a=scores_of(truth[m],x[m],budget)
        a['by_fold']=[scores_of(truth[m&(group==k)],x[m&(group==k)],round(.06*sum(m&(group==k)))) for k in range(5)]
        print(key,round(a['ap'],5),a['hits'],round(a['brier'],6),*[round(q['ap'],3) for q in a['by_fold']],flush=True)
        info[key]=a
        results[key]=x
    record('e1_e2',v[:,0])
    for label,values in [('acoustic',x),('paths',np.c_[x,h]),('meta',np.c_[x,v]),('meta_paths',np.c_[x,v,h])]:
        p=np.full(len(m),np.nan)
        for k in range(5):
            tr=m&(group!=k);ev=group==k
            reg=HistGradientBoostingClassifier(max_iter=94,max_leaf_nodes=12,max_bins=63,min_samples_leaf=60,
                  l2_regularization=3.,learning_rate=.085,random_state=1214,early_stopping=False)
            reg.fit(values[tr],truth[tr]);p[ev]=reg.predict_proba(values[ev])[:,1]
        record(label,p)
    dest=B/'diagnosis22.json'
    dest.write_text(json.dumps(info,indent=2,allow_nan=False),'utf8')
    np.savez(B/'diagnosis22.npz',**results)
if __name__=='__main__':run()
