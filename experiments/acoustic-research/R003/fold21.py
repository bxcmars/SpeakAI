"""Common speaker-disjoint training diagnostics. Does not read official test data."""
from fit9 import B,OUT,combine,json,np,sys
from measure9 import scores_of
from contrast10 import comparisons,score
def audit(name):
    o=np.load(B/(name+'_dev.npz'))
    s=o['sp'];p=o['p'];y=o['y'];fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    u=combine(name.split('_'))
    assert np.array_equal(o['ids'],u['ids'])
    w,sent,z=comparisons()
    n=z['n'];nw=z['nw']
    assert np.array_equal(o['ids'],z['ids'])
    wf=z['wf'];bad=(wf<4).sum(1)>=3
    pw=u['ordinal'][np.arange(20)[None,:]<nw[:,None]][:,1]
    word=u['word'][np.arange(20)[None,:]<nw[:,None]]
    fw=np.repeat(fold,nw)
    panel=np.load(OUT/'restored_train.npz')['ph']
    trusted=(panel>=0).all(1)
    phone_bad=(panel==0).sum(1)>=3
    pred=u['phones'][np.arange(u['phones'].shape[1])[None,:]<n[:,None]][:,0]
    fp=np.repeat(fold,n)
    detail={}
    for k in [0,1,2,3,4,'all']:
        use=(fold==k) if k!='all' else np.ones(len(fold),bool)
        wm=(fw==k) if k!='all' else np.ones(len(fw),bool)
        pm=trusted&((fp==k) if k!='all' else True)
        low=use&(y<40)
        err=p-y;ls=np.clip(err[low],0,None)
        wi=w[wm[w].all(1)];si=sent[use[sent].all(1)]
        assert wm[w].all(1).sum()==wm[w].any(1).sum()
        detail[str(k)]=dict(n=int(use.sum()),speakers=int(len(set(s[use]))),low=int(low.sum()),low_speakers=len(set(s[low])),
              MAE=float(abs(err[use]).mean()),over=float(ls.mean()),worst=max(float(abs(err[s==j]).mean()) for j in set(s[use])),
              severe=scores_of(bad[wm],pw[wm],round(wm.sum()*.06)),phones=scores_of(phone_bad[pm],pred[pm],round(pm.sum()*.06)),
              within_speaker=score(y,p,si,2.000001,9.999999),within_word=score(wf.mean(1)*10,word,wi,2.000001,9.999999))
    return detail
def run(names):
    result={}
    for n in names:
        result[n]=audit(n)
        v=result[n]['all'];d=v['within_speaker'];w=v['within_word']
        print(n,'fold_over',*[round(result[n][str(k)]['over'],2) for k in range(5)],'total',*[round(v[k],4) for k in ('MAE','over','worst')],
            'word/phone',v['severe']['hits'],v['phones']['hits'],'diffMAE/largeMAE/direction, sentence+word',*[round(u[k],4) for u in (d,w) for k in ('delta_mae','large_delta_mae','large_direction')],flush=True)
    tag='-'.join(names)
    (B/f'fold21_{tag}.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run(sys.argv[1:])
