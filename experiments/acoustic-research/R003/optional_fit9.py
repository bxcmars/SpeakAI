"""One predeclared change to the occupancy experiment. Keep threshold, source and folds fixed."""
from occupancy_fit import original,ref_data,detector,measure
from frames import *
from scipy.special import expit
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from measure9 import B
def inputs():
    real,neg=original('train'),ref_data()
    z=np.load(B/'optional_train.npz')
    assert np.array_equal(real['ids'],z['ids']) and np.array_equal(neg['ids'],np.repeat(z['ids'],2))
    for d,x in [(real,z['x']),(neg,z['aug'])]:
        d['x']=np.c_[d['x'],x].astype(float)
        assert not d['x'][:,4].any()
    return real,neg
def fit(real,neg,tr):
    a=np.repeat(tr,real['lengths'])
    b=np.repeat(np.repeat(tr,2),neg['lengths'])
    x=np.concatenate([real['x'][a],neg['x'][b]])
    y=np.r_[np.zeros(a.sum()),neg['rates'][b]]
    scaler=StandardScaler().fit(x)
    net=LogisticRegression(C=.075,max_iter=700,tol=1.e-7)
    net.fit(scaler.transform(x).clip(-10,10),y)
    assert net.coef_[0,4]==0
    return dict(means=scaler.mean_,sigmas=scaler.scale_,w=net.coef_[0],bias=net.intercept_[0])
def getp(par,x):
    return expit(((x-par['means'])/par['sigmas']).clip(-10,10)@par['w']+par['bias'])
def score(name,d,v):
    q=np.maximum(v[0],(v[1]-.6)/.4)
    stats=measure(d,q,.6)
    missing=d['rates']>.5
    stats.update(precision_area=float(average_precision_score(missing,q)),n_missed=int(missing.sum()),hits=int(((q>.5)&missing).sum()),false=int(((q>.5)&~missing).sum()))
    print(name,'MAE',round(stats['mae'],4),'severe MAE',round(stats['severe_mae'],4),'false utterance',stats['false_gap'],'word AP',round(stats['precision_area'],4),'count',stats['n_missed'],'hits',stats['hits'],'FP',stats['false'],flush=True)
    return stats
def train():
    real,neg=inputs()
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    v=np.load(OUT/'occupancy_dev.npz')
    p=[v['pred'].copy(),v['aug'].copy()]
    for k in range(5):
        par=fit(real,neg,fold!=k)
        for d,a,s in ((real,p[0],fold),(neg,p[1],np.repeat(fold,2))):
            ix=np.repeat(s==k,d['lengths'])
            a[1,ix]=getp(par,d['x'][ix])
        print('fold',k,flush=True)
    results={}
    for key,d,old,new in [('train',real,v['pred'],p[0]),('artificial',neg,v['aug'],p[1])]:
        results[key]=[score('old '+key,d,old),score('new '+key,d,new)]
    keep=results['train'][1]['mae']<=results['train'][0]['mae']+.01 and results['train'][1]['false_gap']<=results['train'][0]['false_gap'] and results['artificial'][1]['mae']<results['artificial'][0]['mae']
    print('advance',keep,flush=True)
    results['advance']=keep
    par=fit(real,neg,fold>=0)
    np.savez(B/'optional_detector.npz',**par)
    np.savez(B/'optional_oof.npz',real=p[0],aug=p[1])
    (B/'optional_train_stats.json').write_text(json.dumps(results,indent=2),'utf8')
def audit():
    assert json.loads((B/'optional_train_stats.json').read_text('utf8'))['advance']
    par=np.load(B/'optional_detector.npz')
    d=original('test')
    real=np.load(OUT/'occupancy_frozen.npz')
    low=expit(((d['x']-real['mean'])/real['scale']).clip(-10,10)@real['coef']+real['b'])
    old=expit(((d['x']-real['am'])/real['asig']).clip(-10,10)@real['ac']+real['ab'])
    raw=np.load(B/'optional_test.npz')
    assert np.array_equal(d['ids'],raw['ids'])
    new=getp(par,np.c_[d['x'],raw['x']])
    results=[score('old test',d,[low,old]),score('new test',d,[low,new])]
    (B/'optional_test_stats.json').write_text(json.dumps(results,indent=2),'utf8')
    np.savez(B/'optional_score_test.npz',p=new,old=old,low=low)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':train()
    else:audit()
