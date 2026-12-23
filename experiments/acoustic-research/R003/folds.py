from unitnet import *
CV=OUT/'folds'
# Predeclare fit recipes before computing test scores.
recipes=[(0,'conv',0.0,23,14),(0,'attention',0.75,42,14),(1,'conv',0.,23,14),(1,'attention',.75,42,14)]
def split(sp):
    group=np.unique(sp)
    assert len(group)==125
    perm=np.random.default_rng(20261216).permutation(group)
    f={s:i%5 for i,s in enumerate(perm)}
    return np.array([f[s] for s in sp])
def run(j,rows,fold):
    zipmode,kind,weight,seed,epochs=recipes[j]
    d=pack(rows,getextra('phone_train'),'zu_train.npz' if zipmode else None)
    pred=np.zeros_like(d['y'])
    for k in range(5):
        tr=np.where(fold!=k)[0];te=np.where(fold==k)[0]
        assert not set(d['sp'][tr])&set(d['sp'][te])
        dest=CV/f'net{j}_{k}.pt'
        if not (dest.exists() and dest.with_suffix('.dev.npy').exists()):
            fit_units(d,tr,te,dest,seed+100*k,weight,epochs,kind,select=False)
        pred[te]=np.load(dest.with_suffix('.dev.npy'))
    np.savez(CV/f'oof{j}.npz',pred=pred,ids=d['ids'],fold=fold)
    print('OOF',j,summary(scores(d['y'][:,0],pred[:,0],d['sp'])),flush=True)
if __name__=='__main__':
    import sys
    CV.mkdir(exist_ok=True)
    rows=[r for r in load_rows() if r['part']!='test']
    fold=split([r['speaker'] for r in rows])
    for j in [int(x) for x in sys.argv[1:]] or range(len(recipes)):
        run(j,rows,fold)

