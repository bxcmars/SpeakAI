"""Evaluate word support on held-out training speakers, explicitly separating actual grades and synthetic spans."""
import sys,json
from frames import *
from completeness import fit as real_fit
from occupancy import absence,predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def original(part):
    target=dict(np.load(OUT/f'targets_{part}.npz'))
    lookup={}
    for name in (['test'] if part=='test' else ['fit','dev']):
        g=dict(np.load(OUT/f'pairs_{name}.npz'))
        lo=0
        for i,k in enumerate(g['ids']):
            n=g['lengths'][i]
            lookup[k]=(g['w'][lo:lo+n],g['rates'][lo:lo+n],g['coverage'][i])
            lo+=n
        assert lo==len(g['w'])
    w,rates,truth=zip(*[lookup[k] for k in target['ids']])
    assert np.array_equal((target['wf']<2).mean(1),np.concatenate(rates))
    x=np.concatenate(w)
    x[:,4]=0.
    return dict(x=x,rates=np.concatenate(rates),lengths=target['nw'],gold=np.array(truth),ids=target['ids'])
def ref_data():
    p=OUT/'occupancy_train.npz'
    assert sha(p)=='f31d76edb7683ec39a50e11aba8f327f81044a46908acdb8b8d7544b47497027'
    d=dict(np.load(p))
    d['x'][:,4]=0.
    return dict(x=d['x'],rates=d['missing'],lengths=d['n'],gold=100-100*np.add.reduceat(d['missing'],np.cumsum(d['n'])-d['n'])/d['n'],ids=d['ids'])
def detector(a,b,m):
    real=real_fit(a,m,.1)
    u=np.repeat(m,a['lengths'])
    v=np.repeat(np.repeat(m,2),b['lengths'])
    x=np.concatenate([a['x'][u],b['x'][v]])
    y=np.concatenate([np.zeros(u.sum()),b['rates'][v]])
    # No need to infer grades here. The classifier asks if a word is artificial in the prompt.
    norm=StandardScaler().fit(x)
    clf=LogisticRegression(C=.075,max_iter=600,tol=1e-7)
    clf.fit(norm.transform(x).clip(-10,10),y)
    spec=dict(**real,am=norm.mean_,asig=norm.scale_,ac=clf.coef_[0],ab=clf.intercept_[0],t=.7)
    assert real['coef'][4]==spec['ac'][4]==0.
    return spec
def measure(a,p,t):
    g=a['gold']
    c=100-100*np.add.reduceat(p,np.cumsum(a['lengths'])-a['lengths'])/a['lengths']
    d=c-g
    return dict(n=len(g),mse=float((d**2).mean()),mae=float(abs(d).mean()),bias=float(d.mean()),severe=int((g<80).sum()),severe_mae=float(abs(d[g<80]).mean()),
        brier=float(((p-a['rates'])**2).mean()),false_gap=int(sum((c<80)&(g>=95))),full_deficit=float((100-c[g>=99.9]).mean()) if sum(g>=99.9) else None)
def run():
    a=original('train');b=ref_data()
    assert np.array_equal(np.repeat(a['ids'],2),b['ids'])
    f=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    predictions=[]
    for z,fold in [(a,f),(b,np.repeat(f,2))]:
        predictions.append(np.zeros((2,len(z['x']))))
    for k in range(5):
        par=detector(a,b,f!=k)
        for v,z,fold in zip(predictions,[a,b],[f,np.repeat(f,2)]):
            u=np.repeat(fold==k,z['lengths'])
            x=z['x'][u]
            from scipy.special import expit
            v[0,u]=expit(((x-par['mean'])/par['scale']).clip(-10,10)@par['coef']+par['b'])
            v[1,u]=expit(((x-par['am'])/par['asig']).clip(-10,10)@par['ac']+par['ab'])
    lines=[]
    def exposure(v,t):
        return np.maximum(v[0],(v[1]-t)/(1.-t))
    for t in [.999999,.96,.9,.85,.8,.75,.7,.6,.5,.4,.3,.2,.1,0.]:
        actual,control=[measure(z,exposure(v,t),t) for z,v in zip([a,b],predictions)]
        print(t,*[round(actual[k],5) for k in ['mae','mse','severe_mae','brier','false_gap','full_deficit']],round(control['mae'],2),flush=True)
        lines.append(dict(t=t,actual=actual,control=control))
    (OUT/'occupancy_study.json').write_text(json.dumps(lines,indent=2),'utf8')
    np.savez(OUT/'occupancy_dev.npz',pred=predictions[0],aug=predictions[1])
def fix(t):
    p=OUT/'occupancy_frozen.npz'
    if p.exists():raise ValueError('locked')
    a=original('train');b=ref_data()
    spec=detector(a,b,np.ones(len(a['ids']),bool))
    spec['t']=t
    np.savez(p,**spec)
    v=np.load(OUT/'occupancy_dev.npz')['pred']
    pred=np.maximum(v[0],(v[1]-t)/(1.-t))
    c=100-100*np.add.reduceat(pred,np.cumsum(a['lengths'])-a['lengths'])/a['lengths']
    np.savez(OUT/'occupancy_oof.npz',coverage=c)
    print(t,sha(p))
def verify():
    a=original('test')
    spec=dict(np.load(OUT/'occupancy_frozen.npz'))
    cur=absence(spec,a['x'])
    y=predict(spec,a['x'],a['lengths'])
    print(measure(a,cur,float(spec['t'])))
    print('old vs new when true below 80',np.round(np.c_[a['gold'],np.load(OUT/'selected5.npz')['completion'],y][a['gold']<80],1))
    np.savez(OUT/'occupancy_test.npz',coverage=y)
if __name__=='__main__':
    if sys.argv[1]=='run':run()
    elif sys.argv[1]=='fix':fix(float(sys.argv[2]))
    elif sys.argv[1]=='test':verify()
