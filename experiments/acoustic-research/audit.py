from pathlib import Path
import sys,json
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
import numpy as np
from experiments.pronunciation import pronunciada_score_validation as v
out=Path(__file__).parent
p=root/'local/data/pronunciation/speechocean762-manifest.json'
base=root/'local/reports/pronunciada'
a='overall'
data=v._partition(json.loads(p.read_text(encoding='utf-8-sig'))['recordings'],*[v._cache(base/(name+'-fp16.jsonl'),s,v._hash(p))[0] for name,s in [('train','train'),('final','test')]])
sets=[]
for k,raw in data.items():
    rows,exc=v._eligible(raw,a)
    if k=='fit':
        methods,(lo,hi)=v._fit(rows,a)
        m=methods['monotone_affine']
        print(m,lo,hi,rows[0]['audio_quality'],ascii(rows[0]['phones'])[:320])
    r=[z for z in rows if lo<=z['predictions'][a]<=hi]
    sets.append(r)
    print(k,len(r),exc,len(rows)-len(r),v._label_gate(r,a,1,1))
    print('excluded mean',np.mean([z['labels'][a] for z in raw if z['id'] not in {q['id'] for q in r}]))
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from collections import Counter
def features(z):
    n=z['word_count'];d=z['duration_seconds']
    return [z['raw_predictions'].get(i,np.nan) for i in [a,'pronunciation_accuracy','fluency','prosody','completeness']]+[n,d,n/d]
def arrays(r):
    s=np.array([z['speaker'] for z in r])
    c=Counter(s)
    w=np.array([len(s)/len(c)/c[i] for i in s])
    x=np.array(list(map(features,r)))
    return x,np.array([z['labels'][a] for z in r]),s,w
def metrics(r,p,detail=False):
    x,y,s,w=arrays(r)
    e=p-y
    g=sorted([(abs(e[s==i]).mean(),str(i)) for i in set(s)],reverse=True)
    corr=np.cov(y,p,aweights=w)
    if detail:
        print('human mean',y.mean(),'over18',sum(t>18 for t,i in g))
        for t,i in g[:4]:
            mask=s==i
            print(i,mask.sum(),'mae,bias,human,pred,overpredicted',np.round([t,e[mask].mean(),y[mask].mean(),p[mask].mean(),sum(e[mask]>0)],2))
        for l,h in [(0,60),(60,80),(80,101)]:
            mask=(y>=l)&(y<h)
            print(l,h,mask.sum(),np.round([e[mask].mean(),abs(e[mask]).mean()],2))
    return [np.average(abs(e),weights=w),corr[0,1]/np.sqrt(corr[0,0]*corr[1,1]),g[0][0],np.mean([t for t,i in g[:5]])]
x,y,s,w=arrays(sets[0])
med=np.nanmedian(x,axis=0)
def fill(x):return np.where(np.isnan(x),med,x)
sc=StandardScaler().fit(fill(x))
models={'affine':lambda u:u[:,0]*m['slope']+m['intercept']}
for alpha in [10,200]:
    model=Ridge(alpha=alpha).fit(sc.transform(fill(x)),y,sample_weight=w)
    models['ridge'+str(alpha)]=lambda u,b=model:b.predict(sc.transform(fill(u)))
for leaf in [8,32]:
    model=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=leaf,random_state=42).fit(fill(x),y,sample_weight=w)
    models['trees'+str(leaf)]=lambda u,b=model:b.predict(fill(u))
def evaluate(r,key,detail=False):
    u=arrays(r)[0]
    result=metrics(r,models[key](u).clip(0,100),detail)
    print(key,np.round(result,4))
    return result
print('development MAE PCC worst top5')
dev={k:evaluate(sets[1],k) for k in models}
best=min(dev,key=lambda k:dev[k][0]+.25*dev[k][3])
print('chosen',best,'test')
evaluate(sets[2],'affine',True)
evaluate(sets[2],best,True)
ages=dict(line.split() for line in (p.parent/'speechocean762-release/speechocean762/test/spk2age').read_text().splitlines())
r=sets[2]
u,t,sp,wt=arrays(r)
err=models['affine'](u)-t
gaps=np.array([np.ptp(z['ratings'][a]) for z in r])
young=np.array([int(ages[i])<18 for i in sp])
axes=[a,'pronunciation_accuracy','fluency','prosody','completeness']
h=np.array([[z['labels'][k] for k in axes] for z in r])
for name,mask in [('worst',sp=='1404'),('low others',(sp!='1404')&(t<60)),('under18',young),('adult',~young),('all',t>=0)]:
    print(name,len(set(sp[mask])),mask.sum(),'gap MAE bias raw-human by axis',np.round([gaps[mask].mean(),abs(err[mask]).mean(),err[mask].mean(),*np.nanmean(u[mask,:5]-h[mask],axis=0)],2))
print('gap>15',sum(gaps>15))
rng=np.random.default_rng(123)
delta=abs(models[best](u).clip(0,100)-t)-abs(err)
ds=np.array([delta[sp==i].mean() for i in sorted(set(sp))])
print('paired MAE diff CI',np.percentile(rng.choice(ds,(5000,len(ds))).mean(axis=1),[2.5,97.5]))
print('worst rater means',np.mean([z['ratings'][a] for z in r if z['speaker']=='1404'],axis=0))
print('raw timing exclusion',Counter(z['audio_quality'] for z in data['same_set_test'] if not z['timings_valid']))
from scipy.io import wavfile
paths={z['id']:p.parent/z['wav'] for z in json.loads(p.read_text(encoding='utf-8-sig'))['recordings']}
def acoustic(z):
    sr,signal=wavfile.read(paths[z['id']]); signal=signal.astype('float32')/32768
    assert signal.ndim==1 and sr==16000
    frames=signal[:len(signal)//320*320].reshape(-1,320)
    db=10*np.log10(1e-10+np.mean(frames**2,axis=1))
    active=np.where(db>=np.percentile(db,95)-25)[0]
    l,r=active[0],active[-1]+1
    gaps=np.diff(active)-1
    return [(r-l)*.02/z['word_count'],len(active)/(r-l),gaps.max(initial=0)*.02,
            gaps[gaps>=10].sum()/(r-l),np.std(db[active]),np.mean(abs(np.diff(db[l:r])))]
cache=out/'energy.json'
if not cache.exists():
    cache.write_text(json.dumps({z['id']:acoustic(z) for rows in sets for z in rows},default=float))
energy=json.loads(cache.read_text())
def aug(rows):
    return np.column_stack([fill(arrays(rows)[0]),[energy[z['id']] for z in rows]])
print('energy experiment')
xx=aug(sets[0])
scale=StandardScaler().fit(xx)
for model in [Ridge(alpha=10),ExtraTreesRegressor(n_estimators=200,min_samples_leaf=8,random_state=42)]:
    model.fit(scale.transform(xx),y,sample_weight=w)
    for rows in sets[1:]:
        pred=model.predict(scale.transform(aug(rows))).clip(0,100)
        print(type(model).__name__,len(rows),np.round(metrics(rows,pred),4))
ee=aug(r)[:,-6:]
for mask in [sp=='1404',(sp!='1404')&(t<60),t>=0]:
    print('energy means',np.round(ee[mask].mean(axis=0),3))
print('raw test')
print(metrics(r,u[:,0]))
from sklearn.ensemble import HistGradientBoostingRegressor
print('monotonic exploratory')
for depth in [2,4]:
    model=HistGradientBoostingRegressor(max_depth=depth,max_iter=80,learning_rate=.06,l2_regularization=10,random_state=42,monotonic_cst=[1,1,1,1,1,0,0,0,-1,1,-1,-1,0,0])
    model.fit(xx,y,sample_weight=w)
    for rows in sets[1:]:
        pred=model.predict(aug(rows)).clip(0,100)
        print(depth,len(rows),np.round(metrics(rows,pred),4))
