"""Fit missing-word incidence to real expert annotations, no mismatched targets used for scoring."""
from baseline import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
def data(part):
    rows=[q for q in load_rows() if (q['part']=='test')==(part=='test')]
    zz={}
    for name in (['test'] if part=='test' else ['fit','dev']):
        a=np.load(OUT/f'pairs_{name}.npz')
        p=0
        for i,k in enumerate(a['ids']):
            end=p+a['lengths'][i]
            zz[k]=(a['w'][p:end],a['rates'][p:end])
            p=end
    w,rates=zip(*[zz[q['id']] for q in rows])
    return dict(x=np.concatenate(w),rates=np.concatenate(rates),lengths=np.array([len(x) for x in w]),
        gold=np.array([q['y'][4] for q in rows]),speaker=np.array([q['speaker'] for q in rows]))
def fit(a,mask,reg=.05):
    m=np.repeat(mask,a['lengths'])
    x=a['x'][m];r=a['rates'][m]
    norm=StandardScaler().fit(x)
    h=norm.transform(x).clip(-10,10)
    clf=LogisticRegression(C=reg,max_iter=1000,tol=1e-8)
    clf.fit(np.vstack([h,h]),np.repeat([1,0],len(h)),sample_weight=np.r_[r,1-r])
    return dict(mean=norm.mean_,scale=norm.scale_,coef=clf.coef_[0],b=clf.intercept_[0])
def apply(par,x,lengths):
    y=expit(((x-par['mean'])/par['scale']).clip(-10,10)@par['coef']+par['b'])
    return 100-100*np.add.reduceat(y,np.cumsum(lengths)-lengths)/lengths
def oof(a,reg):
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    y=np.empty(len(fold),float)
    for k in range(5):
        m=fold!=k
        par=fit(a,m,reg)
        y[~m]=apply(par,a['x'][np.repeat(~m,a['lengths'])],a['lengths'][~m])
    return y
if __name__=='__main__':
    train=data('train')
    test=data('test')
    # Select the regularization on out-of-fold Brier proxy for expert completeness only.
    choices=[]
    for reg in [.001,.01,.05,.1,1.]:
        c=oof(train,reg)
        mse=np.mean((c-train['gold'])**2)
        print('Oof',reg,'MSE',mse,'MAE',abs(c-train['gold']).mean(),'min',c.min())
        choices.append((mse,reg,c))
    _,reg,ct=min(choices)
    p=fit(train,np.ones(len(ct),bool),reg)
    cv=apply(p,test['x'],test['lengths'])
    np.savez(OUT/'completeness.npz',**p,reg=reg,train=ct,test=cv)
    for part,c in [('train',ct),('test',cv)]:
        y,s,same,ok=mask_info(part)
        avg=preds(sets=part)[:2].mean(0)
        print('part',part,'min',c.min())
        for name,m in [('direct',avg[:,0]),('factor',.8*avg[:,1]*c/100+.1*(avg[:,2]+avg[:,3])),
                       ('delta',avg[:,0]+.8*avg[:,1]*(c-avg[:,4])/100)]:
            print(name,summary(scores(y,m,s)))
    print('test severe coverage true, predicted, original',np.c_[test['gold'],cv,avg[:,4]][test['gold']<80].round(2))

