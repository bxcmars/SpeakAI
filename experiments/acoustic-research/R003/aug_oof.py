"""Exactly reproduce word-level out-of-fold predictions, and use those same estimators for paired views."""
from critical_fit import load,fit,encode_forest,forest
from occupancy_fit import original,ref_data,detector,predict
from frames import *
def prepare():
    a,w=load('train')
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    fword=np.repeat(fold,a['n'])
    derived=[np.load(OUT/'paired_evidence'/(k+'.npy')) for k in a['ids']]
    assert np.array_equal([len(x) for x in derived],a['n'])
    z=np.concatenate(derived)
    assert z.shape==a['x'].shape and not z[:,4].any()
    m=original('train');n=ref_data()
    assert np.array_equal(m['ids'],a['ids'])
    real=np.empty(len(fold));altered=np.empty(len(fold))
    for g in range(5):
        par=detector(m,n,fold!=g)
        par['t']=float(np.load(OUT/'occupancy_frozen.npz')['t'])
        real[fold==g]=predict(par,m['x'][fword==g],a['n'][fold==g])
        altered[fold==g]=predict(par,z[fword==g,:42],a['n'][fold==g])
    assert np.max(abs(real-np.load(OUT/'occupancy_oof.npz')['coverage']))<1e-8
    np.savez(OUT/'occupancy_aug.npz',coverage=altered)
    print('support',np.percentile(abs(real-altered),[50,95,99]),flush=True)
    for lim,small in [(4,True),(6,False)]:
        y=(w<lim).sum(1)>=3
        baseline=np.load(OUT/f'crit{lim}_oof.npz')['p']
        der=np.zeros(len(y))
        for g in range(5):
            tr=fword!=g
            table=encode_forest(fit(a['x'][tr],y[tr],small=small),True)
            assert np.max(abs(forest(table,a['x'][~tr])-baseline[~tr]))<1.e-7
            der[~tr]=forest(table,z[~tr])
            print(lim,g,round(float(abs(der[~tr]-baseline[~tr]).mean()),5),flush=True)
        np.savez(OUT/f'crit{lim}_aug.npz',p=der,n=a['n'])
if __name__=='__main__':prepare()
